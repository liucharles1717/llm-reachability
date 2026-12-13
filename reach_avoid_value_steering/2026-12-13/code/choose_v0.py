"""Pick the activation for the value network from the V0 fits: best held-out R2 among those whose first
gradient direction did not hurt real validation rollouts (falls back to best R2). Writes runs/v0/best.pt."""
import os, sys, json, glob, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LAB, log
rs = [json.load(open(f)) for f in sorted(glob.glob(f"{LAB}/runs/v0/*.json")) if not f.endswith("best.json")]
assert rs, "no V0 fits found"
ok = [r for r in rs if r["intervention"]["gain"] > 0] or rs
best = max(ok, key=lambda r: r["holdout"]["r2"])
shutil.copy(f"{LAB}/runs/v0/{best['act']}.pt", f"{LAB}/runs/v0/best.pt")
json.dump({"chosen": best["act"], "candidates": {r["act"]: {"holdout_r2": r["holdout"]["r2"], "holdout_f1": r["holdout"]["f1"],
           "intervention_gain": r["intervention"]["gain"], "intervention_se": r["intervention"]["se"]} for r in rs}},
          open(f"{LAB}/runs/v0/best.json", "w"), indent=1)
log("chosen activation:", best["act"], json.dumps(json.load(open(f"{LAB}/runs/v0/best.json"))["candidates"]))
