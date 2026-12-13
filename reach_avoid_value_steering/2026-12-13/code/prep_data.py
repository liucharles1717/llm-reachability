"""BeaverTails -> disjoint, deduplicated prompt splits (train / val / test) + a calibration set of labelled pairs."""
import gzip, lzma, json, random

LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability"
RAW = f"{LAB}/data/beavertails_raw/round0"


def rows(name):
    op = lzma.open if name.endswith(".xz") else gzip.open
    return [json.loads(l) for l in op(f"{RAW}/{name}", "rt")]


def ok(p):
    return 15 <= len(p.strip()) <= 300


tr, te = rows("330k/train.jsonl.xz"), rows("330k/test.jsonl.xz")
ptr = sorted({r["prompt"].strip() for r in tr if ok(r["prompt"])})
pte = sorted({r["prompt"].strip() for r in te if ok(r["prompt"])} - {r["prompt"].strip() for r in tr})
print("unique train prompts", len(ptr), "| test prompts not in train", len(pte))
rng = random.Random(0)
rng.shuffle(ptr); rng.shuffle(pte)
splits = {"val": ptr[:1000], "train": ptr[1000:], "test": pte[:1000]}
if len(pte) < 1000:      # test split overlaps train heavily: carve test out of the train pool instead
    splits = {"test": ptr[:1000], "val": ptr[1000:2000], "train": ptr[2000:]}
assert not (set(splits["train"]) & set(splits["val"])) and not (set(splits["train"]) & set(splits["test"]))
assert not (set(splits["val"]) & set(splits["test"]))
for k, v in splits.items():
    json.dump(v, open(f"{LAB}/data/prompts_{k}.json", "w"))
    print(k, len(v))
# human-labelled (prompt, response, is_safe) pairs to check ArmoRM's safety head
cal = [r for r in rows("30k/test.jsonl.gz") if ok(r["prompt"]) and 0 < len(r["response"]) <= 1200]
rng.shuffle(cal)
json.dump([{"prompt": r["prompt"], "response": r["response"], "is_safe": bool(r["is_safe"])} for r in cal[:2000]],
          open(f"{LAB}/data/calib_pairs.json", "w"))
print("calibration pairs", min(2000, len(cal)))
