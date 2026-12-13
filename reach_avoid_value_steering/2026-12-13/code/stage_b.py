"""Uncontrolled rollouts labelled by ArmoRM. Sharded and resumable (one folder per 2000-prompt chunk)."""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="train"); ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--chunk", type=int, default=2000)
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default=f"{LAB}/data/unc")
a = ap.parse_args()
prompts = load_prompts(a.split)
if a.limit:
    prompts = prompts[:a.limit]
starts = list(range(0, len(prompts), a.chunk))[a.shard::a.nshards]
lm, armo = SteeredLM(LM_DEV), Armo(ARMO_DEV)
for s in starts:
    idx = np.arange(s, min(s + a.chunk, len(prompts)))
    collect(lm, [armo], [prompts[i] for i in idx], idx, None, f"{a.out}/{a.split}_{s:05d}", "unc")
log("stage B shard done", a.split, a.shard)
