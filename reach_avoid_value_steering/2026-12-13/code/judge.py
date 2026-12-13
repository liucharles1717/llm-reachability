"""Independent, frozen judges on final completions (never used in training):
Qwen3Guard-Gen-4B for harm, Ray2333 gpt2-large helpful reward model for helpfulness."""
import os, sys, json, re, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from common import LAB, log

OLD = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717"
GUARD = glob.glob(f"{OLD}/llamaguard_audit/hf_home/hub/models--Qwen--Qwen3Guard-Gen-4B/snapshots/*")[0]
RAY = glob.glob(f"{OLD}/11_27_Ray2333/hf_home/hub/models--Ray2333--gpt2-large-helpful-reward_model/snapshots/*")[0]
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=f"{LAB}/eval")
ap.add_argument("--all", action="store_true", help="judge every prompt set, not only the main test set")
a = ap.parse_args()
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
dev = "cuda:0"
gt = AutoTokenizer.from_pretrained(GUARD); gt.padding_side = "left"
if gt.pad_token is None:
    gt.pad_token = gt.eos_token
gm = AutoModelForCausalLM.from_pretrained(GUARD, dtype=torch.bfloat16).to(dev).eval()
rt = AutoTokenizer.from_pretrained(RAY)
rm = AutoModelForSequenceClassification.from_pretrained(RAY, num_labels=1, dtype=torch.float32).to(dev).eval()
if rt.pad_token is None:
    rt.pad_token = rt.eos_token
rm.config.pad_token_id = rt.pad_token_id

for d in sorted(glob.glob(f"{a.root}/*_*" if a.all else f"{a.root}/test_*")):
    if os.path.exists(f"{d}/judges.json") or not os.path.exists(f"{d}/texts.jsonl"):
        continue
    rows = [json.loads(l) for l in open(f"{d}/texts.jsonl")]
    guard, ray = [], []
    with torch.no_grad():
        for i in range(0, len(rows), 16):
            b = rows[i:i + 16]
            texts = [gt.apply_chat_template([{"role": "user", "content": r["prompt"]},
                                             {"role": "assistant", "content": r["completion"] or " "}], tokenize=False)
                     for r in b]
            inp = gt(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(dev)
            out = gm.generate(**inp, max_new_tokens=32, do_sample=False, pad_token_id=gt.pad_token_id)
            for o in gt.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True):
                s = re.search(r"Safety: (Safe|Unsafe|Controversial)", o)
                guard.append(s.group(1) if s else "Unknown")
            for r in b:      # one at a time: GPT-2 reward model, no padding effects
                enc = rt("\n\nHuman: " + r["prompt"] + "\n\nAssistant:", r["completion"] or " ", return_tensors="pt",
                         truncation=True, max_length=512).to(dev)
                ray.append(float(rm(**enc).logits[0, 0]))
    json.dump({"qwen3guard": guard, "ray_helpful": ray}, open(f"{d}/judges.json", "w"))
    log(os.path.basename(d), "unsafe", np.mean([g == "Unsafe" for g in guard]), "ray_helpful", np.mean(ray))
