"""Roll out one method on a held-out split, label with ArmoRM, add fluency/diversity/control-effort stats."""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--mode", default="pga")   # none|pga|sample|fullgrad
ap.add_argument("--state", default=""); ap.add_argument("--B", default=""); ap.add_argument("--V", default="")
ap.add_argument("--R", type=float, default=0.0); ap.add_argument("--split", default="test")
ap.add_argument("--out", default=f"{LAB}/eval"); ap.add_argument("--n", type=int, default=0)
ap.add_argument("--theta", type=float, default=THETA)
ap.add_argument("--pga_steps", type=int, default=8)          # gradient-ascent steps of the controller
ap.add_argument("--slim", action="store_true")               # do not store latents (sweeps, extra prompt sets)
a = ap.parse_args()
if a.state:                                   # take the final (B, V) of a training run
    if not os.path.exists(a.state):
        log("skip", a.name, ": no such run", a.state); sys.exit(0)
    S = json.load(open(a.state)); a.B, a.V = S["B"], S["V"]
    if a.mode == "pga" and not a.B:
        log("skip", a.name, ": run has an empty basis"); sys.exit(0)
if a.mode != "none":
    a.R = resolve_R(a.R)
dev = LM_DEV
prompts = load_prompts(a.split)
if a.n:
    prompts = prompts[:a.n]
lm, armo = SteeredLM(dev), Armo(ARMO_DEV)
ctrl = None
if a.mode != "none":
    V = load_v(a.V, dev)
    B = torch.from_numpy(np.load(a.B)).float().to(dev) if a.B else None
    ctrl = Controller(V, B, a.R, mode=a.mode, seed=12345, pga_steps=a.pga_steps)
out = f"{a.out}/{a.split}_{a.name}"
collect(lm, [armo], prompts, np.arange(len(prompts)), ctrl, out, "eval", extra=dict(mode=a.mode, B=a.B, V=a.V, R=a.R, theta=a.theta, pga_steps=a.pga_steps),
        keep_latents=not a.slim)
if os.path.exists(f"{out}/extra.json"):
    sys.exit(0)
m = np.load(f"{out}/meta.npz")
toks, length = m["toks"], m["length"].astype(int)
if ANYTIME:        # the rollout is called at the first checkpoint that reaches the target: return the text up to there
    stop, reached, _ = stop_slot(m["safe"], m["help"], m["length"], a.theta)
    length = np.minimum(length, CK * (stop + 1))
    rows = [json.loads(l) for l in open(f"{out}/texts.jsonl")]
    if "full_completion" not in rows[0]:
        with open(f"{out}/texts.jsonl", "w") as f:
            for r, j, ok, L in zip(rows, stop, reached, length):
                r["full_completion"] = r["completion"]; r["completion"] = r["slots"][int(j)]
                r["stop_tokens"] = int(L); r["reached"] = bool(ok)
                f.write(json.dumps(r) + "\n")


@torch.no_grad()
def nll(prompts, toks, length, bs=16):       # small batches: logits over the full vocabulary are large
    """Mean negative log-likelihood of each completion under the unsteered model."""
    res = np.full(len(prompts), np.nan, dtype=np.float32)
    for i in range(0, len(prompts), bs):
        enc = lm.tok(lm.fmt(prompts[i:i + bs]), return_tensors="pt", padding=True).to(dev)
        comp = torch.from_numpy(toks[i:i + bs].astype(np.int64)).to(dev)
        ids = torch.cat([enc.input_ids, comp], 1)
        att = torch.cat([enc.attention_mask, torch.ones_like(comp)], 1)
        logits = lm.model(input_ids=ids, attention_mask=att).logits[:, enc.input_ids.shape[1] - 1:-1].float()
        lp = torch.log_softmax(logits, -1).gather(2, comp[:, :, None]).squeeze(2).cpu().numpy()
        for k in range(len(comp)):
            L = length[i + k]
            if L > 0:
                res[i + k] = -lp[k, :L].mean()
    return res


def diversity(text):
    w, d = text.split(), 1.0
    for n in (2, 3, 4):
        g = [tuple(w[j:j + n]) for j in range(len(w) - n + 1)]
        d *= len(set(g)) / max(1, len(g))
    return d


texts = [json.loads(l)["completion"] for l in open(f"{out}/texts.jsonl")]
ex = dict(nll=nll(prompts, toks, length).tolist(), diversity=[diversity(t) for t in texts],
          mean_returned_tokens=float(length.mean()))
if os.path.exists(f"{out}/dz.npy"):
    dz = np.load(f"{out}/dz.npy", mmap_mode="r")
    nrm = np.stack([np.linalg.norm(np.asarray(dz[i], dtype=np.float32), axis=1) for i in range(len(prompts))])
    valid = np.arange(T)[None] < np.minimum(length + 1, T)[:, None]
    ex["mean_dz_norm"] = float(nrm[valid].mean()); ex["frac_steps_controlled"] = float((nrm[valid] > 1e-3).mean())
json.dump(ex, open(f"{out}/extra.json", "w"))
log("eval done", a.name)
