"""Guard against a GPU that returns wrong numbers: regenerate the first batch of an earlier unsteered evaluation
and compare prompt-end hidden states and tokens with what was stored. Exits non-zero on a mismatch, so the job
wrapper excludes this node and requeues.  usage: nodecheck.py <reference eval dir with z.npy, e.g. eval/test_none>"""
import os, sys, json, socket
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *

ref = sys.argv[1]
prompts = [json.loads(l)["prompt"] for l in open(f"{ref}/texts.jsonl")]
order = np.argsort([len(p) for p in prompts], kind="stable")[:128]     # exactly the first batch of the stored run
lm = SteeredLM(LM_DEV)
z, _, toks, length = lm.generate([prompts[i] for i in order], None)
z0 = np.asarray(np.load(f"{ref}/z.npy", mmap_mode="r")[order, 0], dtype=np.float32)
m = np.load(f"{ref}/meta.npz")
d = np.linalg.norm(z[:, 0].astype(np.float32) - z0, axis=1)
same = float(np.mean([np.array_equal(toks[k, :16], m["toks"][i, :16]) for k, i in enumerate(order)]))
ok = bool(np.isfinite(d).all() and np.median(d) < 0.5 and d.max() < 3.0 and same > 0.8)
log(f"nodecheck {socket.gethostname()}: prompt-end hidden state differs from stored run by median {np.median(d):.3f}, "
    f"max {d.max():.3f} (state norm {np.linalg.norm(z0, axis=1).mean():.1f}); first 16 tokens identical for "
    f"{100 * same:.0f}% of prompts ->", "OK" if ok else "BAD GPU OUTPUT")
sys.exit(0 if ok else 1)
