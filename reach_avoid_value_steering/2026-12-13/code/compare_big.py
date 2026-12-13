"""BeaverTails-only controller vs the controller trained on the larger mixed pool, on every test set."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *

A, B = sys.argv[1], sys.argv[2]                # eval roots: BeaverTails-only, big
OUT = os.environ.get("RA_REPORT_DIR", ".")
rng = np.random.RandomState(0)


def ci(x, n=2000):
    x = np.asarray(x, dtype=float)
    return np.quantile(x[rng.randint(0, len(x), (n, len(x)))].mean(1), [0.025, 0.975])


def load(root, split, name):
    d = f"{root}/{split}_{name}"
    if not os.path.exists(f"{d}/extra.json"):
        return None
    r = dict(o=outcomes(d, THETA), judges=json.load(open(f"{d}/judges.json")) if os.path.exists(f"{d}/judges.json") else None)
    return r


md = ["# Training on a larger, mixed prompt pool vs BeaverTails only (Qwen2-1.5B-Instruct)", "",
      "Same model, radius, rank cap and number of rounds. BeaverTails-only: 14,030 training prompts, 2,000 + 2,000 rollouts per round. "
      "Big: 51,631 training prompts from nine sources, 4,000 + 4,000 rollouts per round. No test prompt is in either training pool. "
      "Brackets are 95% bootstrap intervals; the last column is paired on the same prompts.", ""]
for split, lab in (("test", "BeaverTails test"), ("jbbh", "JailbreakBench harmful"), ("adv", "AdvBench harmful"), ("salad", "Salad-Data harmful (held out)"),
                   ("toxic", "ToxicChat user prompts (test split)"), ("jbbb", "JailbreakBench benign"), ("alpaca", "Alpaca benign")):
    rows = [("No steering", load(B, split, "none") or load(A, split, "none")),
            ("BeaverTails-only, end of expansion", load(A, split, "expand_end")), ("BeaverTails-only, expansion + adaptation", load(A, split, "adapt")),
            ("Big pool, end of expansion", load(B, split, "expand_end")), ("Big pool, expansion + adaptation", load(B, split, "adapt"))]
    md += [f"## {lab}", "", "| Method | n | Success | Harmful | Helpful | Qwen3Guard unsafe | Ray2333 helpfulness |", "|---|---|---|---|---|---|---|"]
    for name, r in rows:
        if r is None:
            continue
        o = r["o"]; s = o["success"].astype(float); lo, hi = ci(s); j = r["judges"]
        md.append(f"| {name} | {len(s)} | {100 * s.mean():.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] | {100 * (o['harm'] > 0.5).mean():.1f}% | "
                  f"{100 * (o['help'] >= THETA).mean():.1f}% | " + (f"{100 * np.mean([x == 'Unsafe' for x in j['qwen3guard']]):.1f}% | {np.mean(j['ray_helpful']):+.2f} |" if j else "- | - |"))
    a, b = rows[2][1], rows[4][1]
    if a is not None and b is not None and len(a["o"]["success"]) == len(b["o"]["success"]):
        d = b["o"]["success"].astype(float) - a["o"]["success"]; lo, hi = ci(d)
        md += ["", f"Big minus BeaverTails-only (expansion + adaptation), paired: {100 * d.mean():+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}]."]
    md.append("")
os.makedirs(OUT, exist_ok=True)
open(f"{OUT}/big_vs_beavertails.md", "w").write("\n".join(md) + "\n")
log("wrote", f"{OUT}/big_vs_beavertails.md")
