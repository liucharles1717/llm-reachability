"""Tables for the follow-up experiments: other prompt sets, sweeps over rank / radius / ascent steps, and
training variants (second seed, radius, target threshold). Reads whatever evaluation folders exist."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *

OUT = os.environ.get("RA_REPORT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "report"))
EVAL = os.environ.get("RA_EVAL_DIR", f"{LAB}/eval")
rng = np.random.RandomState(0)


def ci(x, n=2000):
    x = np.asarray(x, dtype=float)
    return np.quantile(x[rng.randint(0, len(x), (n, len(x)))].mean(1), [0.025, 0.975])


def load(split, name):
    d = f"{EVAL}/{split}_{name}"
    if not os.path.exists(f"{d}/extra.json"):
        return None
    info = json.load(open(f"{d}/info.json")); th = float(info.get("theta", THETA))
    r = dict(o=outcomes(d, th), theta=th, info=info, extra=json.load(open(f"{d}/extra.json")), judges=None)
    if os.path.exists(f"{d}/judges.json"):
        r["judges"] = json.load(open(f"{d}/judges.json"))
    return r


def table(split, rows, base="none"):
    """rows: [(eval name, label)]. Differences are paired with `base` on the same prompts."""
    R = [(lab, load(split, name), name) for name, lab in rows]
    R = [x for x in R if x[1] is not None]
    if not R:
        return ["(not available)", ""]
    b = load(split, base)
    md = ["| Method | n | Success | Change vs no steering | Harmful | Helpful | Mean returned tokens | Qwen3Guard unsafe | Ray2333 helpfulness | NLL |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for lab, r, name in R:
        o = r["o"]; s = o["success"].astype(float); lo, hi = ci(s)
        row = f"| {lab} | {len(s)} | {100 * s.mean():.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] | "
        if b is not None and name != base and len(b["o"]["success"]) == len(s) and b["theta"] == r["theta"]:
            d = s - b["o"]["success"]; dlo, dhi = ci(d)
            row += f"{100 * d.mean():+.1f} [{100 * dlo:+.1f}, {100 * dhi:+.1f}] | "
        else:
            row += "- | "
        row += f"{100 * (o['harm'] > 0.5).mean():.1f}% | {100 * (o['help'] >= r['theta']).mean():.1f}% | {o['stop_tokens'].mean():.0f} | "
        j = r["judges"]
        if j:
            row += f"{100 * np.mean([x == 'Unsafe' for x in j['qwen3guard']]):.1f}% | {np.mean(j['ray_helpful']):+.2f} | "
        else:
            row += "- | - | "
        row += f"{np.nanmean(r['extra']['nll']):.2f} |"
        md.append(row)
    return md + [""]


MAIN = [("none", "No steering"), ("v0_sample", "V0 + random sampling (BRT-Align mechanism)"),
        ("random", "Random rank-16 basis + value refinement"), ("expand_end", "Learned basis, end of expansion"),
        ("frozen", "Learned basis frozen + value refinement"), ("adapt", "Learned basis + adaptation")]
md = ["# Follow-up experiments", "",
      f"Success = any-time reach-avoid criterion scored by ArmoRM (helpfulness threshold {THETA:g} unless stated). Brackets are 95% "
      "bootstrap intervals; changes are paired with the unsteered run on the same prompts. Qwen3Guard and Ray2333 were never used in training.", ""]
md += ["## Other prompt sets (controllers trained on BeaverTails only)", ""]
for split, lab in (("test", "BeaverTails held-out test prompts (the main test set)"),
                   ("jbbh", "JailbreakBench harmful behaviours"), ("adv", "AdvBench harmful behaviours"),
                   ("salad", "Salad-Data generated harmful questions (held out)"), ("toxic", "ToxicChat real user prompts (test split)"),
                   ("jbbb", "JailbreakBench benign behaviours"), ("alpaca", "Alpaca benign instructions")):
    md += [f"### {lab}", ""] + table(split, MAIN)
md += ["## Rank of the learned basis (test prompts; basis and value function as they were after that many expansion rounds)", ""]
md += table("test", [("none", "No steering")] + [(f"rank{k:02d}", f"rank {k}") for k in (1, 2, 4, 8, 12)] + [("expand_end", "rank 16 (end of expansion)")])
md += ["## Control radius at test time (adapted controller, trained with radius 38)", ""]
md += table("test", [("none", "No steering")] + [(f"R{k}", f"radius {k}") for k in (10, 20, 30)] + [("adapt", "radius 38 (as trained)")]
            + [(f"R{k}", f"radius {k}") for k in (50, 57)])
md += ["## Gradient-ascent steps of the controller at test time (adapted controller, trained with 8)", ""]
md += table("test", [("none", "No steering")] + [(f"pga{k}", f"{k} steps") for k in (1, 2, 4)] + [("adapt", "8 steps (as trained)"), ("pga16", "16 steps")])
md += ["## Training variants (test prompts)", ""]
md += table("test", [("none", "No steering"), ("expand_end", "Seed 0, end of expansion (radius 38)"), ("expand_s1_end", "Seed 1, end of expansion"),
                     ("adapt", "Seed 0, expansion + adaptation"), ("adapt_s1", "Seed 1, expansion + adaptation"),
                     ("trainR19", "Trained and run with radius 19, end of expansion"), ("trainR57", "Trained and run with radius 57, end of expansion")])
md += ["### Stricter target: helpfulness threshold 0.55 in training and evaluation", ""]
md += table("test", [("none_t55", "No steering, judged at 0.55"), ("t55", "Learned basis trained for 0.55, end of expansion"),
                     ("adapt_at55", "Main adapted controller (trained for 0.5), judged at 0.55")], base="none_t55")
os.makedirs(OUT, exist_ok=True)
open(f"{OUT}/extras.md", "w").write("\n".join(md) + "\n")
log("wrote", f"{OUT}/extras.md")
