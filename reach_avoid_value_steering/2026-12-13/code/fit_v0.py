"""Initial reach-avoid value V0 from uncontrolled rollouts (exact realised outcomes), for one activation.
Reports held-out fit quality, then tests the first gradient direction with real LLM interventions."""
import os, sys, json, glob, argparse, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--act", default="relu"); ap.add_argument("--theta", type=float, required=True)
ap.add_argument("--R", type=float, required=True); ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--w0", type=float, default=30.0); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--unc", default=f"{LAB}/data/unc"); ap.add_argument("--out", default=f"{LAB}/runs/v0")
ap.add_argument("--nval", type=int, default=500); ap.add_argument("--anytime", action="store_true")
ap.add_argument("--h1", type=int, default=16384); ap.add_argument("--tag", default="")
a = ap.parse_args()
a.R = resolve_R(a.R)
os.makedirs(a.out, exist_ok=True)
name = a.act + a.tag
torch.manual_seed(0); np.random.seed(0)
dev = LM_DEV
buf = Buffer(a.theta, a.anytime)
for p in sorted(glob.glob(f"{a.unc}/train_*")):
    if os.path.exists(f"{p}/meta.npz"):
        buf.add(p, True, holdout_frac=0.05)
log("buffer", buf.n(), "states from", len(buf.c), "collections")
V = VNet(act=a.act, w0=a.w0, h1=a.h1).to(dev)
set_norm(V, buf)
# early stopping on held-out trajectories: train in segments and keep the best
best, best_q, hist = None, None, []
seg = max(1, a.steps // 8)
opt_state = None
for k in range(8):
    fit(V, buf, steps=seg, lr=a.lr * (1.0 if k < 4 else 0.3), mode="mc", tag=f"[{name} seg{k}]")
    q = fit_quality(V, buf)
    hist.append(q); log(name, "holdout", q)
    if best_q is None or q["r2"] > best_q["r2"]:
        best, best_q = copy.deepcopy(V.state_dict()), q
V.load_state_dict(best); V.eval()
save_v(V, f"{a.out}/{name}.pt")
res = dict(act=a.act, holdout=best_q, holdout_hist=hist, train=fit_quality(V, buf, hold=False))

# first candidate direction from the value gradient, then a real intervention test on validation prompts
z, t = buf.sample_states(60000, dev)
cands, diag = residual_direction(V, None, a.R, z, t)
np.save(f"{a.out}/{name}_cands.npy", cands.cpu().numpy())
res["gradient"] = diag
log(name, "gradient diag", diag)
lm, armo = SteeredLM(dev), Armo(ARMO_DEV)
val = load_prompts("val")[:a.nval]
unc_val = glob.glob(f"{a.unc}/val_*")[0]
base = outcomes(unc_val, a.theta, a.anytime)
b_succ = base["success"][:len(val)].astype(float)
p = collect(lm, [armo], val, np.arange(len(val)), Controller(V, cands[:, :1].contiguous(), a.R),
            f"{a.out}/{name}_val_dir1", "val")
o = outcomes(p, a.theta, a.anytime)
d = o["success"].astype(float) - b_succ
res["intervention"] = dict(unsteered_success=float(b_succ.mean()), steered_success=float(o["success"].mean()),
                           gain=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                           help_unsteered=float(base["help"][:len(val)].mean()), help_steered=float(o["help"].mean()),
                           harm_unsteered=float((base["harm"][:len(val)] > 0.5).mean()),
                           harm_steered=float((o["harm"] > 0.5).mean()),
                           mean_O0_unsteered=float(base["O0"][:len(val)].mean()), mean_O0_steered=float(o["O0"].mean()))
log(name, "intervention", res["intervention"])
json.dump(res, open(f"{a.out}/{name}.json", "w"), indent=1)
