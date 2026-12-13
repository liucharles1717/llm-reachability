"""Choose the control radius for this configuration and write runs/R.json.
The radius is a fraction of the mean layer-20 state norm measured by the pilot. The fraction is 2/3 (what the
base-model runs used: R = 40 at norm 60) unless the base-model radius-80 run is clearly ahead of its radius-40
twin at the same round, in which case it is 4/3."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LAB, log

BASE = os.environ.get("RA_BASE_LAB", "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability")
out = f"{LAB}/runs/R.json"
if os.path.exists(out):
    log("radius already chosen:", json.load(open(out))); sys.exit(0)
znorm = json.load(open(f"{LAB}/runs/pilot/pilot.json"))["unsteered"]["z_norm_mean"]
ratio, why = 2 / 3, "default (no usable radius comparison)"
try:
    h40 = {h["round"]: h["val_success"] for h in json.load(open(f"{BASE}/runs/random16_v3_s0/state.json"))["hist"]}
    h80 = {h["round"]: h["val_success"] for h in json.load(open(f"{BASE}/runs/r16R80_v3_s0/state.json"))["hist"]}
    k = max(set(h40) & set(h80))
    if k >= 8:
        d = h80[k] - h40[k]
        ratio = 4 / 3 if d > 0.02 else 2 / 3
        why = f"base model, random rank-16 basis, round {k}: radius 80 gives {h80[k]:.3f}, radius 40 gives {h40[k]:.3f}"
    else:
        why = f"only {k} common rounds in the base-model radius comparison"
except Exception as e:
    why = f"default ({e!r})"
res = dict(R=float(round(ratio * znorm)), ratio=ratio, z_norm_mean=znorm, why=why)
json.dump(res, open(out, "w"), indent=1)
log("radius chosen:", res)
