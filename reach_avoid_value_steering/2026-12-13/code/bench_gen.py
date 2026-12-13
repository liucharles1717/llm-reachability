"""Time unsteered generation at several batch sizes (speed check only; writes nothing)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from common import *
lm = SteeredLM(LM_DEV)
prompts = json.load(open(f"{LAB}/data/prompts_train.json"))[:1024]     # ignores the smoke-test prompt limit
for bs in (128, 256, 512):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); z, dz, toks, length = lm.generate(prompts, None, bs=bs)
    log(f"bs {bs}: {len(prompts) / (time.time() - t0):.1f} rollouts/s, mean length {length.mean():.0f}, "
        f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
