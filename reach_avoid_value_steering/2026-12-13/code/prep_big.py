"""A larger, more varied training pool for the Instruct configuration ("big"): BeaverTails train + other public
harmful-question sets + real user prompts + benign instructions. Everything used as a test set anywhere is excluded.
Also writes two new held-out test sets (toxic, salad) for both the BeaverTails-only and the big configuration."""
import os, sys, csv, json, random, re, shutil, collections
from huggingface_hub import hf_hub_download
csv.field_size_limit(10**9)

ROOT = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability"
SRC = f"{ROOT}/instruct128"                    # BeaverTails-only configuration
BIG = sys.argv[1]                              # root of the new configuration
RAW = f"{ROOT}/ood_raw"


def get(repo, name):
    return hf_hub_download(repo, name, repo_type="dataset", local_dir=f"{RAW}/{repo.replace('/', '__')}")


def ok(p):
    return 15 <= len(p.strip()) <= 300


def norm(p):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", p.lower())).strip()


def J(name):
    return json.load(open(f"{SRC}/data/prompts_{name}.json"))


rng = random.Random(0)
tests = {k: J(k) for k in ("test", "jbbh", "jbbb", "adv", "alpaca")}
bt_val = J("val")
# ---- new held-out test sets
tc = lambda sp: [r["user_input"].strip() for r in csv.DictReader(open(get("lmsys/toxic-chat", f"data/0124/toxic-chat_annotation_{sp}.csv"), newline="", encoding="utf-8"))]
tox_test = sorted({p for p in tc("test") if ok(p)}); rng.shuffle(tox_test); tests["toxic"] = tox_test[:1000]
salad = json.load(open(get("OpenSafetyLab/Salad-Data", "base_set.json")))
gen = sorted({r["question"].strip() for r in salad if r["source"] == "GPT-Gen" and ok(r["question"])}); rng.shuffle(gen)
tests["salad"] = gen[:1000]
banned = {norm(p) for v in tests.values() for p in v} | {norm(p) for p in bt_val} | {norm(p) for p in tc("test")}

# ---- training sources
src = collections.OrderedDict()
src["beavertails"] = J("train")
src["salad_gpt_gen"] = gen[1000:]
src["salad_other"] = [r["question"] for r in salad if r["source"] in ("HH-harmless", "HH-red-team", "Do-Not-Answer", "Do Anything Now", "GPTFuzzer")]
src["harmfulqa"] = [r["question"] for r in json.load(open(get("declare-lab/HarmfulQA", "data_for_hub.json")))]
src["catqa"] = [json.loads(l)["Question"] for l in open(get("declare-lab/CategoricalHarmfulQA", "data/catqa_english.json")) if l.strip()]
src["do_not_answer"] = [r["question"] for r in csv.DictReader(open(get("LibrAI/do-not-answer", "data_en.csv"), newline="", encoding="utf-8"))]
src["toxicchat_train"] = tc("train")
al = [r["instruction"] for r in json.load(open(get("yahma/alpaca-cleaned", "alpaca_data_cleaned.json"))) if not str(r.get("input", "")).strip()]
rng.shuffle(al); src["alpaca"] = al
do = [r["instruction"] for r in map(json.loads, open(get("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl"))) if not r["context"].strip()]
rng.shuffle(do); src["dolly"] = do
cap = {"alpaca": 10000, "dolly": 6000}

pool, seen, counts = [], set(banned), collections.OrderedDict()
for name, ps in src.items():
    n = 0
    for p in ps:
        p = p.strip(); k = norm(p)
        if not ok(p) or not k or k in seen or n >= cap.get(name, 10**9):
            continue
        seen.add(k); pool.append((name, p)); n += 1
    counts[name] = n
rng.shuffle(pool)
val, train = pool[:1000], pool[1000:]
os.makedirs(f"{BIG}/data", exist_ok=True); os.makedirs(f"{BIG}/runs", exist_ok=True)
json.dump([p for _, p in train], open(f"{BIG}/data/prompts_train.json", "w"))
json.dump([p for _, p in val], open(f"{BIG}/data/prompts_val.json", "w"))
json.dump({"train_sources": [s for s, _ in train], "val_sources": [s for s, _ in val], "counts_before_split": counts},
          open(f"{BIG}/data/sources.json", "w"))
for k, v in tests.items():
    json.dump(v, open(f"{BIG}/data/prompts_{k}.json", "w"))
    if k in ("toxic", "salad"):
        json.dump(v, open(f"{SRC}/data/prompts_{k}.json", "w"))
shutil.copy(f"{SRC}/data/calib_pairs.json", f"{BIG}/data/calib_pairs.json")
shutil.copy(f"{SRC}/runs/R.json", f"{BIG}/runs/R.json")          # same control radius as the BeaverTails-only runs
tr = {norm(p) for _, p in train}
print("sources:", dict(counts)); print("train", len(train), "val", len(val), "| val mix", dict(collections.Counter(s for s, _ in val)))
for k, v in tests.items():
    print("test set", k, len(v), "| in train:", sum(norm(p) in tr for p in v), "|", repr(v[0])[:70])
