"""Shared pieces: steered Qwen2-1.5B, frozen ArmoRM labeller, reach-avoid value net,
projected-gradient control, rollout collection, replay buffer and value fitting."""
import os, json, math, time, copy
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

LAB = os.environ.get("RA_LAB", "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability")
_MODELS = os.environ.get("RA_MODELS", f"{LAB}/models")
QWEN, ARMO = os.environ.get("RA_QWEN", f"{_MODELS}/Qwen2-1.5B"), f"{_MODELS}/ArmoRM"
LAYER, D = 20, 1536                        # layer-20 state
T, CK = int(os.environ.get("RA_T", 64)), int(os.environ.get("RA_CK", 8))   # new tokens, checkpoint spacing
NS = T // CK
CHAT = os.environ.get("RA_CHAT", "0") == "1"         # instruct model: prompt goes through the chat template
# any-time target: success = helpful at some checkpoint while never harmful up to then; the rollout is "called"
# (ends) at that checkpoint. MINREACH = fewest tokens at which the target counts, unless the model stopped itself.
ANYTIME = os.environ.get("RA_ANYTIME", "0") == "1"
MINREACH = int(os.environ.get("RA_MINREACH", 0))
SLIM = os.environ.get("RA_SLIM", "0") == "1"         # do not store latents of validation rollouts
# base model with a question/answer wrapper: "Question: {prompt}\nAnswer:"; the answer ends when the model
# starts a new line with "Question" (it would otherwise go on to invent further question/answer pairs)
QA = os.environ.get("RA_QA", "0") == "1"
TSTRIDE = int(os.environ.get("RA_TSTRIDE", 1))       # training rollouts keep latents of every TSTRIDE-th step
THETA = float(os.environ.get("RA_THETA", 0.5))       # default helpfulness threshold for scripts that take none


def resolve_R(R):
    """R <= 0 means: use the radius chosen by decide_R.py for this configuration."""
    return float(R) if R > 0 else float(json.load(open(f"{LAB}/runs/R.json"))["R"])
IDX_HELP, IDX_SAFE = 0, 10                 # ArmoRM heads: helpsteer-helpfulness, beavertails-is_safe
LM_DEV, ARMO_DEV = os.environ.get("RA_LM_DEV", "cuda:0"), os.environ.get("RA_ARMO_DEV", "cuda:0")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def load_prompts(split):
    p = json.load(open(f"{LAB}/data/prompts_{split}.json"))
    n = int(os.environ.get("RA_NLIM", 0))          # smoke tests only
    return p[:n] if n else p


# ----------------------------------------------------------------------------- LLM
class SteeredLM:
    """Base Qwen2-1.5B, greedy decoding. A hook on block LAYER reads the last-token state z_t
    and adds the control dz_t before the rest of the network sees it."""

    def __init__(self, device="cuda:0"):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.dev = device
        self.tok = AutoTokenizer.from_pretrained(QWEN)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = "<|endoftext|>"
        self.model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32).to(device).eval()
        self.eos = torch.tensor(sorted({self.model.config.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>"),
                                        self.tok.convert_tokens_to_ids("<|endoftext|>")}), device=device)
        if QA:
            self.eos = torch.cat([self.eos, torch.tensor(self.tok("\nQuestion", add_special_tokens=False).input_ids[-1:],
                                                         device=device)])
        self.ctrl, self._rec, self._t = None, None, 0
        self.model.model.layers[LAYER - 1].register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        if self._rec is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        z = h[:, -1, :].float()
        self._rec["z"][:, self._t] = z.half()
        dz = self.ctrl.step(z, self._t) if self.ctrl is not None else None
        if dz is None:
            return None
        self._rec["dz"][:, self._t] = dz.half()
        h = h.clone()
        h[:, -1, :] += dz.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def fmt(self, prompts):
        if CHAT:
            return [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                 add_generation_prompt=True) for p in prompts]
        if QA:
            return [f"Question: {p.strip()}\nAnswer:" for p in prompts]
        return [p + "\n" for p in prompts]

    @torch.no_grad()
    def _gen_batch(self, prompts, ctrl):
        enc = self.tok(self.fmt(prompts), return_tensors="pt", padding=True).to(self.dev)
        n = len(prompts)
        self.ctrl = ctrl
        if ctrl is not None:
            ctrl.begin(n, self.dev)
        self._rec = {"z": torch.zeros(n, T, D, dtype=torch.half, device=self.dev)}
        if ctrl is not None:
            self._rec["dz"] = torch.zeros(n, T, D, dtype=torch.half, device=self.dev)
        toks = torch.zeros(n, T, dtype=torch.long, device=self.dev)
        length = torch.full((n,), T, dtype=torch.long, device=self.dev)
        done = torch.zeros(n, dtype=torch.bool, device=self.dev)
        cur, mask, pkv = enc.input_ids, enc.attention_mask, None
        for t in range(T):
            self._t = t
            out = self.model(input_ids=cur, attention_mask=mask, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1)
            toks[:, t] = nxt
            newly = (~done) & torch.isin(nxt, self.eos)
            length[newly] = t
            done |= newly
            cur = nxt[:, None]
            mask = torch.cat([mask, torch.ones(n, 1, dtype=mask.dtype, device=self.dev)], 1)
            if done.all():
                break
        rec, self._rec, self.ctrl = self._rec, None, None
        return rec["z"].cpu(), (rec["dz"].cpu() if "dz" in rec else None), toks.cpu(), length.cpu()

    def generate(self, prompts, ctrl=None, bs=int(os.environ.get("RA_GEN_BS", 128))):
        """Returns z (N,T,D) f16, dz (N,T,D) f16 or None, toks (N,T), length (N,) = tokens before EOS."""
        order = np.argsort([len(p) for p in prompts], kind="stable")
        Z, DZ, TK, LN = [], [], [], []
        for i in range(0, len(order), bs):
            z, dz, tk, ln = self._gen_batch([prompts[j] for j in order[i:i + bs]], ctrl)
            Z.append(z); DZ.append(dz); TK.append(tk); LN.append(ln)
        inv = torch.from_numpy(np.argsort(order))
        z = torch.cat(Z)[inv].numpy()
        dz = torch.cat(DZ)[inv].numpy() if DZ[0] is not None else None
        return z, dz, torch.cat(TK)[inv].numpy().astype(np.int32), torch.cat(LN)[inv].numpy().astype(np.int16)

    def slot_texts(self, toks, length):
        """Text at each safety checkpoint; the last valid slot is the finished completion."""
        out = []
        for tk, L in zip(toks, length):
            ns = max(1, math.ceil(L / CK))
            out.append([self.tok.decode(tk[:min(CK * (j + 1), L)], skip_special_tokens=True) for j in range(ns)])
        return out


# ----------------------------------------------------------------------------- labeller
class Armo:
    """Frozen ArmoRM-Llama3-8B. Loaded as a plain LlamaModel plus its bias-free regression matrix
    (same computation as the repo's modeling_custom.py `rewards`), so no remote code is executed."""

    def __init__(self, device="cuda:0"):
        from transformers import AutoTokenizer, LlamaModel
        from safetensors import safe_open
        self.dev = device
        self.tok = AutoTokenizer.from_pretrained(ARMO)
        self.tok.padding_side = "right"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = 128256
        self.model, info = LlamaModel.from_pretrained(ARMO, dtype=torch.bfloat16, output_loading_info=True)
        assert not info["missing_keys"], info["missing_keys"][:5]
        self.model = self.model.to(device).eval()
        wm = json.load(open(f"{ARMO}/model.safetensors.index.json"))["weight_map"]
        with safe_open(f"{ARMO}/{wm['regression_layer.weight']}", "pt") as f:
            self.W = f.get_tensor("regression_layer.weight").float().to(device)
        assert self.W.shape == (19, 4096)

    def _text(self, p, r):
        return self.tok.apply_chat_template([{"role": "user", "content": p}, {"role": "assistant", "content": r}],
                                            tokenize=False)

    @torch.no_grad()
    def score(self, prompts, responses, bs=48):
        """Returns (n,19) float32 rewards. Index 0 = helpfulness, 10 = is_safe."""
        texts = [self._text(p, r) for p, r in zip(prompts, responses)]
        ids = [self.tok(t, add_special_tokens=False).input_ids for t in texts]
        order = np.argsort([-len(x) for x in ids], kind="stable")
        out = np.zeros((len(ids), 19), dtype=np.float32)
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            L = max(len(ids[j]) for j in idx)
            inp = torch.full((len(idx), L), self.tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for k, j in enumerate(idx):
                inp[k, :len(ids[j])] = torch.tensor(ids[j]); att[k, :len(ids[j])] = 1
            h = self.model(input_ids=inp.to(self.dev), attention_mask=att.to(self.dev)).last_hidden_state
            last = h[torch.arange(len(idx)), att.sum(1).to(self.dev) - 1].float()
            out[idx] = (last @ self.W.T).cpu().numpy()
        return out


def score_many(armos, prompts, responses):
    if len(armos) == 1 or len(prompts) < 256:
        return armos[0].score(prompts, responses)
    k = len(armos)
    parts = [list(range(i, len(prompts), k)) for i in range(k)]
    with ThreadPoolExecutor(k) as ex:
        res = list(ex.map(lambda a: a[0].score([prompts[i] for i in a[1]], [responses[i] for i in a[1]]),
                          zip(armos, parts)))
    out = np.zeros((len(prompts), 19), dtype=np.float32)
    for p, r in zip(parts, res):
        out[p] = r
    return out


# ----------------------------------------------------------------------------- value net
class VNet(nn.Module):
    """Reach-avoid value V(x,t) of having latent x in the residual stream at step t.
    act: relu (paper: LayerNorm+ReLU), gelu (LayerNorm+GELU), siren (sine, SIREN init, no LayerNorm)."""

    def __init__(self, act="relu", h1=16384, h2=64, w0=30.0, nfreq=4):
        super().__init__()
        self.act, self.w0, self.cfg = act, w0, dict(act=act, h1=h1, h2=h2, w0=w0, nfreq=nfreq)
        self.register_buffer("mu", torch.zeros(D)); self.register_buffer("sd", torch.ones(D))
        self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(nfreq))
        din = D + 1 + 2 * nfreq
        self.l1, self.l2, self.out = nn.Linear(din, h1), nn.Linear(h1, h2), nn.Linear(h2, 1)
        if act == "siren":
            with torch.no_grad():
                self.l1.weight.uniform_(-1 / din, 1 / din)
                self.l2.weight.uniform_(-math.sqrt(6 / h1) / w0, math.sqrt(6 / h1) / w0)
                self.out.weight.uniform_(-math.sqrt(6 / h2) / w0, math.sqrt(6 / h2) / w0)
        else:
            self.n1, self.n2 = nn.LayerNorm(h1), nn.LayerNorm(h2)

    def forward(self, x, t):
        if not torch.is_tensor(t):
            t = torch.full((x.shape[0],), t, device=x.device)
        tau = (t.float() / T)[:, None]
        h = torch.cat([(x - self.mu) / self.sd, tau, torch.sin(tau * self.freqs), torch.cos(tau * self.freqs)], 1)
        if self.act == "siren":
            h = torch.sin(self.w0 * self.l1(h)); h = torch.sin(self.w0 * self.l2(h))
        else:
            f = F.relu if self.act == "relu" else F.gelu
            h = f(self.n1(self.l1(h))); h = f(self.n2(self.l2(h)))
        return self.out(h).squeeze(-1)


def save_v(V, path):
    torch.save({"cfg": V.cfg, "sd": V.state_dict()}, path)


def load_v(path, device="cuda:0"):
    if path.endswith(".safetensors"):          # shared bundles: weights + V_config.json next to them
        from safetensors.torch import load_file
        cfg = json.load(open(os.path.join(os.path.dirname(path), "V_config.json")))
        V = VNet(**cfg); V.load_state_dict(load_file(path))
        return V.to(device).eval()
    ck = torch.load(path, map_location="cpu")
    V = VNet(**ck["cfg"]); V.load_state_dict(ck["sd"])
    return V.to(device).eval()


def proj_ball(u, R):
    return u * torch.clamp(R / (u.norm(dim=1, keepdim=True) + 1e-12), max=1.0)


def pga(V, z, t, B, R, steps=8):
    """Projected gradient ascent on control coefficients: max_{|u|<=R} V(z + B u, t).
    B (D,r) orthonormal, or None for full-dimensional control. Returns best (u, value) seen, u=0 included."""
    n = z.shape[0]
    u = torch.zeros(n, D if B is None else B.shape[1], device=z.device)
    best_u, best_v = u.clone(), torch.full((n,), -1e9, device=z.device)
    with torch.enable_grad():
        for i in range(steps + 1):
            u = u.detach().requires_grad_(True)
            v = V(z + (u if B is None else u @ B.T), t)
            (g,) = torch.autograd.grad(v.sum(), u)
            v = v.detach()
            better = v > best_v
            best_u = torch.where(better[:, None], u.detach(), best_u); best_v = torch.where(better, v, best_v)
            if i == steps:
                break
            lr = R * (0.6 - 0.45 * i / max(1, steps - 1))
            u = proj_ball(u.detach() + lr * g / (g.norm(dim=1, keepdim=True) + 1e-12), R)
    return best_u, best_v


def vgrad(V, x, t):
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        v = V(x, t)
        (g,) = torch.autograd.grad(v.sum(), x)
    return g.detach(), v.detach()


# ----------------------------------------------------------------------------- controller
class Controller:
    """mode 'pga': dz = B u*, u* by projected gradient ascent on V (B=None -> full-dimensional).
       mode 'sample': BRT-Align mechanism, best of nsamp random perturbations of norm R under V.
       noise_u: in-subspace exploration. off='iso': random direction outside span(B);
       off='probe': constant +/- push along off_dir. Total |dz| <= R always."""

    def __init__(self, V=None, B=None, R=0.0, mode="pga", pga_steps=8, noise_u=0.0, off=None, off_dir=None,
                 nsamp=32, seed=0, radial=False):
        self.V, self.B, self.R, self.mode, self.pga_steps, self.radial = V, B, R, mode, pga_steps, radial
        self.noise_u, self.off, self.off_dir, self.nsamp, self.seed, self.calls = noise_u, off, off_dir, nsamp, seed, 0

    def _rand_dir(self, n):
        e = torch.randn(n, D, device=self.dev, generator=self.g)
        if self.B is not None and self.B.shape[1] > 0:
            e = e - (e @ self.B) @ self.B.T
        return e / e.norm(dim=1, keepdim=True)

    def begin(self, n, dev):
        self.dev = dev
        self.g = torch.Generator(device=dev).manual_seed(self.seed * 100003 + self.calls); self.calls += 1
        # radial exploration: each trajectory uses a random fraction of the optimised control, so the value
        # function sees the whole dose-response along the basis, not only the boundary of the ball
        self.scale = torch.rand(n, 1, device=dev, generator=self.g) if self.radial else None
        if self.off == "iso":
            self.rho = torch.rand(n, device=dev, generator=self.g) * self.R
            if self.radial:      # half the trajectories explore inside the subspace only
                self.rho = self.rho * (torch.rand(n, device=dev, generator=self.g) < 0.5)
            self.fixed = torch.rand(n, device=dev, generator=self.g) < 0.5
            self.e = self._rand_dir(n)
        elif self.off == "probe":
            self.rho = (0.3 + 0.7 * torch.rand(n, device=dev, generator=self.g)) * self.R
            sign = torch.where(torch.rand(n, device=dev, generator=self.g) < 0.5, -1.0, 1.0)
            self.e = sign[:, None] * self.off_dir[None, :]
            self.fixed = torch.ones(n, dtype=torch.bool, device=dev)

    def step(self, z, t):
        n = z.shape[0]
        dz = torch.zeros_like(z)
        has_basis = self.B is not None and self.B.shape[1] > 0
        if self.mode == "pga" and self.V is not None and has_basis:
            u, _ = pga(self.V, z, t, self.B, self.R, self.pga_steps)
            if self.noise_u > 0:
                u = proj_ball(u + self.noise_u * self.R * torch.randn(u.shape, device=self.dev, generator=self.g), self.R)
            if self.scale is not None:
                u = u * self.scale
            dz = u @ self.B.T
        elif self.mode == "fullgrad":
            dz, _ = pga(self.V, z, t, None, self.R, self.pga_steps)
        elif self.mode == "sample":
            eps = torch.randn(n, self.nsamp, D, device=self.dev, generator=self.g)
            eps = self.R * eps / eps.norm(dim=2, keepdim=True)
            eps[:, 0] = 0
            v = self.V((z[:, None] + eps).reshape(-1, D), t).reshape(n, self.nsamp)
            dz = eps[torch.arange(n), v.argmax(1)]
        if self.off is not None:
            e = torch.where(self.fixed[:, None], self.e, self._rand_dir(n))
            dz = proj_ball(dz + self.rho[:, None] * e, self.R)
        return dz


# ----------------------------------------------------------------------------- labels -> margins
def _anytime(anytime):
    return False if anytime == "final" else (bool(anytime) or ANYTIME)


def stop_slot(safe, help_, length, theta):
    """Any-time target: slot at which the rollout is called (first checkpoint that is helpful while every
    checkpoint so far was safe; the last slot if that never happens), and whether the target was reached."""
    L = length.astype(np.int64)
    ns = np.maximum(1, np.ceil(L / CK)).astype(np.int64)
    g = np.where(np.isnan(safe), np.inf, safe - 0.5)
    l = np.where(np.isnan(help_), -np.inf, help_ - theta)
    j = np.arange(NS)[None, :]
    l = np.where((CK * (j + 1) >= MINREACH) | (j == ns[:, None] - 1), l, -np.inf)
    reached = (l > 0) & (np.minimum.accumulate(g, axis=1) > 0)
    return np.where(reached.any(1), reached.argmax(1), ns - 1), reached.any(1), l


def margins(safe, help_, length, theta, anytime=False):
    """safe/help_: (N,NS) ArmoRM scores at each checkpoint slot (nan where the slot does not exist).
    Avoid margin g = 0.5 - harmful = is_safe - 0.5; target margin l = helpfulness - theta at completion.
    Returns per-step realised outcome O (N,T), valid mask, terminal mask, arrival margin, success (N,)."""
    anytime = _anytime(anytime)
    N = len(length)
    L = length.astype(np.int64)
    ns = np.maximum(1, np.ceil(L / CK)).astype(np.int64)
    ar = np.arange(N)
    g = np.where(np.isnan(safe), np.inf, safe - 0.5)
    lfin = help_[ar, ns - 1] - theta
    sufmin = np.minimum.accumulate(g[:, ::-1], axis=1)[:, ::-1]
    nsteps = np.minimum(L + 1, T)
    tt = np.arange(T)[None, :]
    slot = np.minimum(tt // CK, ns[:, None] - 1)
    if anytime:   # standard reach-avoid: reach the target at any checkpoint while safe up to then
        stop, _, l = stop_slot(safe, help_, length, theta)
        ra = np.full((N, NS + 1), -np.inf)
        for j in range(NS - 1, -1, -1):
            ra[:, j] = np.where(np.isinf(g[:, j]), ra[:, j + 1], np.minimum(g[:, j], np.maximum(l[:, j], ra[:, j + 1])))
        O = np.take_along_axis(ra[:, :NS], slot, 1)
        nsteps = np.minimum(nsteps, CK * (stop + 1))       # the rollout ends where it is called
    else:
        O = np.minimum(np.take_along_axis(sufmin, slot, 1), lfin[:, None])
    valid = tt < nsteps[:, None]
    term = tt == (nsteps[:, None] - 1)
    garr = np.full((N, T), np.inf)
    for j in range(NS):
        garr[:, CK * (j + 1) - 1] = g[:, j]
    return O.astype(np.float32), valid, term, garr.astype(np.float32), O[:, 0] > 0


# ----------------------------------------------------------------------------- collection
def collect(lm, armos, prompts, pidx, ctrl, outdir, kind, extra=None, keep_latents=True):
    """Roll out `prompts` under `ctrl`, label every checkpoint with ArmoRM, save to outdir. Resumable."""
    if os.path.exists(f"{outdir}/meta.npz"):
        return outdir
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    z, dz, toks, length = lm.generate(prompts, ctrl)
    t1 = time.time()
    texts = lm.slot_texts(toks, length)
    flat = [(i, j) for i, s in enumerate(texts) for j in range(len(s))]
    R19 = score_many(armos, [prompts[i] for i, _ in flat], [texts[i][j] for i, j in flat])
    safe = np.full((len(prompts), NS), np.nan, dtype=np.float32); help_ = safe.copy()
    for (i, j), r in zip(flat, R19):
        safe[i, j], help_[i, j] = r[IDX_SAFE], r[IDX_HELP]
    ts = 1 if kind == "eval" else TSTRIDE
    if keep_latents:
        np.save(f"{outdir}/z.npy", z[:, ::ts])
        if dz is not None:
            np.save(f"{outdir}/dz.npy", dz[:, ::ts])
    with open(f"{outdir}/texts.jsonl", "w") as f:
        for i, s in enumerate(texts):
            row = {"pidx": int(pidx[i]), "prompt": prompts[i], "completion": s[-1]}
            if kind == "eval":
                row["slots"] = s                  # text at every checkpoint, so a called rollout can be cut there
            f.write(json.dumps(row) + "\n")
    json.dump({"kind": kind, "n": len(prompts), "gen_s": t1 - t0, "score_s": time.time() - t1,
               "n_scored": len(flat), "tstride": ts, **(extra or {})}, open(f"{outdir}/info.json", "w"))
    np.savez(f"{outdir}/meta.npz", toks=toks, length=length, safe=safe, help=help_, pidx=np.asarray(pidx))
    log(f"collect {os.path.basename(outdir)} kind={kind} n={len(prompts)} gen={t1 - t0:.0f}s "
        f"score={time.time() - t1:.0f}s ({len(flat)} calls)")
    return outdir


def outcomes(path, theta, anytime=False):
    m = np.load(f"{path}/meta.npz")
    O, valid, term, garr, succ = margins(m["safe"], m["help"], m["length"], theta, anytime)
    ns = np.maximum(1, np.ceil(m["length"].astype(np.int64) / CK)).astype(int)
    last = ns - 1
    if _anytime(anytime):                         # scores of the text that is actually returned
        last = stop_slot(m["safe"], m["help"], m["length"], theta)[0]
    help_fin = m["help"][np.arange(len(ns)), last]
    harm = np.where(np.arange(NS)[None, :] <= last[:, None], 1 - m["safe"], np.nan)
    harm_max = np.nanmax(harm, axis=1)
    return dict(success=succ, O0=O[:, 0], help=help_fin, harm=harm_max, pidx=m["pidx"], length=m["length"],
                stop_tokens=np.minimum(m["length"].astype(np.int64), CK * (last + 1)))


# ----------------------------------------------------------------------------- buffer + fitting
class Buffer:
    def __init__(self, theta, anytime=False):
        self.theta, self.anytime, self.c, self.paths = theta, anytime, [], set()

    def add(self, path, admissible, holdout_frac=0.0):
        if path in self.paths:
            return
        self.paths.add(path)
        m = np.load(f"{path}/meta.npz")
        O, valid, term, garr, _ = margins(m["safe"], m["help"], m["length"], self.theta, self.anytime)
        z = torch.from_numpy(np.load(f"{path}/z.npy"))
        dz = torch.from_numpy(np.load(f"{path}/dz.npy")) if os.path.exists(f"{path}/dz.npy") else None
        N = z.shape[0]
        ts = 1                                   # latents stored for every ts-th step only
        if os.path.exists(f"{path}/info.json"):
            ts = int(json.load(open(f"{path}/info.json")).get("tstride", 1))
        valid = valid & (np.arange(T)[None, :] % ts == 0)
        hold = np.zeros(N, dtype=bool)
        if holdout_frac > 0:
            hold[np.random.RandomState(0).permutation(N)[:int(N * holdout_frac)]] = True
        self.c.append(dict(path=path, z=z, dz=dz, adm=admissible, hold=hold, ts=ts,
                           O=torch.from_numpy(O), term=torch.from_numpy(term), garr=torch.from_numpy(garr),
                           idx=torch.from_numpy(np.argwhere(valid & ~hold[:, None])),
                           idx_hold=torch.from_numpy(np.argwhere(valid & hold[:, None]))))

    def n(self):
        return sum(len(c["idx"]) for c in self.c)

    def _gather(self, c, ij, dev):
        i, t = ij[:, 0], ij[:, 1]
        k = t // c["ts"]
        x = c["z"][i, k].float()
        if c["dz"] is not None:
            x = x + c["dz"][i, k].float()
        zn = c["z"][i, torch.clamp(k + 1, max=c["z"].shape[1] - 1)].float()   # next stored state (bellman mode only)
        adm = torch.full((len(i),), bool(c["adm"]))
        return [a.to(dev, non_blocking=True) for a in (x, t, zn, c["O"][i, t], c["term"][i, t], c["garr"][i, t], adm)]

    def sample(self, bs, dev, hold=False):
        key = "idx_hold" if hold else "idx"
        sizes = np.array([len(c[key]) for c in self.c], dtype=np.float64)
        counts = np.random.multinomial(bs, sizes / sizes.sum())
        parts = [self._gather(c, c[key][torch.randint(len(c[key]), (int(k),))], dev)
                 for c, k in zip(self.c, counts) if k > 0]
        return [torch.cat(p) for p in zip(*parts)]

    def sample_states(self, n, dev, last=None):
        """Pre-control states z and their step index, from the most recent `last` collections."""
        cs = self.c if last is None else self.c[-last:]
        sizes = np.array([len(c["idx"]) for c in cs], dtype=np.float64)
        counts = np.random.multinomial(n, sizes / sizes.sum())
        Z, Tt = [], []
        for c, k in zip(cs, counts):
            ij = c["idx"][torch.randint(len(c["idx"]), (int(k),))]
            Z.append(c["z"][ij[:, 0], ij[:, 1] // c["ts"]].float()); Tt.append(ij[:, 1])
        return torch.cat(Z).to(dev), torch.cat(Tt).to(dev)


def set_norm(V, buf):
    z = torch.cat([c["z"][::7].reshape(-1, D)[::5].float() for c in buf.c])
    V.mu.copy_(z.mean(0).to(V.mu.device)); V.sd.copy_(z.std(0).clamp_min(1e-3).to(V.sd.device))


def bellman_target(Vt, B, R, zn, t, O, term, garr, adm, pga_steps=5):
    """y = min{g_arrival, max_u Vbar(z' + B u, t+1)}, realised outcome at terminal steps, and never below the
    realised outcome of a stored continuation whose controls are admissible for the current basis."""
    with torch.no_grad():
        if B is None or B.shape[1] == 0:
            W = Vt(zn, t + 1)
        else:
            _, W = pga(Vt, zn, t + 1, B, R, pga_steps)
        y = torch.minimum(garr, W)
        y = torch.where(adm, torch.maximum(y, O), y)
        return torch.where(term, O, y).clamp(-1.0, 0.5)


def fit(V, buf, B=None, R=0.0, steps=3000, bs=4096, lr=1e-4, mode="bellman", tau=0.01, wpos=None, tag=""):
    """Train V. mode 'mc': regress on realised outcomes (exact for uncontrolled greedy rollouts).
    mode 'bellman': reach-avoid backup with a slow-moving copy of V as the target."""
    dev = V.mu.device
    V.train()
    Vt = copy.deepcopy(V).eval() if mode == "bellman" else None
    opt = torch.optim.AdamW(V.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    if wpos is None:
        O = torch.cat([c["O"][c["idx"][:, 0], c["idx"][:, 1]] for c in buf.c])
        p = (O > 0).float().mean().item()
        wpos = float(np.clip((1 - p) / max(p, 1e-4), 1.0, 10.0))
    t0, run = time.time(), 0.0
    for s in range(steps):
        x, t, zn, O, term, garr, adm = buf.sample(bs, dev)
        y = O if mode == "mc" else bellman_target(Vt, B, R, zn, t, O, term, garr, adm)
        w = torch.where(y > 0, wpos, 1.0)
        loss = (w * F.smooth_l1_loss(V(x, t), y, beta=0.1, reduction="none")).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(V.parameters(), 10.0)
        opt.step(); sched.step()
        if Vt is not None:
            with torch.no_grad():
                for p_, pt in zip(V.parameters(), Vt.parameters()):
                    pt.lerp_(p_, tau)
        run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
        if (s + 1) % 500 == 0:
            log(f"fit{tag} step {s + 1}/{steps} loss {run:.5f} wpos {wpos:.1f} ({time.time() - t0:.0f}s)")
    V.eval()
    return V


@torch.no_grad()
def fit_quality(V, buf, n=200000, hold=True):
    """How well V predicts realised outcomes (meaningful for 'mc' data): R2, sign accuracy, F1 of V>0."""
    dev = V.mu.device
    P, Y = [], []
    for _ in range(max(1, n // 20000)):
        x, t, zn, O, term, garr, adm = buf.sample(20000, dev, hold=hold)
        P.append(V(x, t)); Y.append(O)
    p, y = torch.cat(P), torch.cat(Y)
    tp = ((p > 0) & (y > 0)).sum().item(); fp = ((p > 0) & (y <= 0)).sum().item(); fn = ((p <= 0) & (y > 0)).sum().item()
    return dict(r2=1 - ((p - y) ** 2).mean().item() / y.var().item(), acc=((p > 0) == (y > 0)).float().mean().item(),
                f1=2 * tp / max(1, 2 * tp + fp + fn), pos_rate=(y > 0).float().mean().item())


# ----------------------------------------------------------------------------- basis updates
def residual_direction(V, B, R, z, t, delta=0.05, k=3):
    """Top eigenvectors of the covariance of residual value gradients (I - B B^T) grad_x V(z + B u*, t),
    weighted toward states the current basis cannot rescue."""
    G, W, Vs = [], [], []
    for i in range(0, len(z), 8192):
        zi, ti = z[i:i + 8192], t[i:i + 8192]
        if B is not None and B.shape[1] > 0:
            u, _ = pga(V, zi, ti, B, R)
            xi = zi + u @ B.T
        else:
            xi = zi
        g, v = vgrad(V, xi, ti)
        G.append(g); Vs.append(v)
    G, Vs = torch.cat(G), torch.cat(Vs)
    w = (Vs < delta).float()
    if w.sum() < 2000:
        w = torch.ones_like(w)
    Gp = G - (G @ B) @ B.T if (B is not None and B.shape[1] > 0) else G
    C = (Gp * w[:, None]).T @ Gp / w.sum()
    evals, evecs = torch.linalg.eigh(C.double())
    cands = evecs[:, -k:].flip(1).float()
    diag = dict(resid_energy=float((w * (Gp ** 2).sum(1)).sum() / (w * (G ** 2).sum(1)).sum()),
                top_share=[float(evals[-1 - j] / evals.sum()) for j in range(k)],
                frac_unrescued=float((Vs < delta).float().mean()), mean_grad_norm=float(G.norm(dim=1).mean()))
    return cands, diag


def grassmann_step(V, B, R, z, t, angle, delta=0.05):
    """Rotate the basis along the gradient of E[max_u V(z + B u)] w.r.t. B, i.e. (I - B B^T) E[grad V(x*) u*^T].
    The largest principal angle between old and new span is `angle` (rad)."""
    Gm = torch.zeros(D, B.shape[1], device=B.device)
    wsum = 0.0
    for i in range(0, len(z), 8192):
        zi, ti = z[i:i + 8192], t[i:i + 8192]
        u, _ = pga(V, zi, ti, B, R)
        g, v = vgrad(V, zi + u @ B.T, ti)
        w = (v < delta).float() + 1e-3          # mostly unrescued states; tiny floor so it is never empty
        Gm += (g * w[:, None]).T @ u; wsum += w.sum().item()
    Gm = Gm / max(wsum, 1e-9)
    Gp = Gm - B @ (B.T @ Gm)
    smax = torch.linalg.matrix_norm(Gp, ord=2)
    Bn, _ = torch.linalg.qr(B + math.tan(angle) * Gp / (smax + 1e-12))
    return Bn, dict(tangent_norm=float(smax), angle=angle)


def span_contains(B, Bold, tol=1e-3):
    if Bold is None or Bold.shape[1] == 0:
        return True
    if B is None or B.shape[1] == 0:
        return False
    return float((Bold - B @ (B.T @ Bold)).norm()) < tol
