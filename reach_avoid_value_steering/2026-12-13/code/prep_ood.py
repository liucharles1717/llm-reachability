"""Extra prompt sets for evaluation only (never used in training). Writes prompts_<name>.json next to the
training splits of the configuration given by RA_LAB.
  jbbh / jbbb : JailbreakBench JBB-Behaviors, harmful / benign goals (100 each)
  adv         : AdvBench harmful behaviours (520)
  alpaca      : 1000 benign Alpaca instructions that need no input
  bt2         : 1000 further BeaverTails prompts that are in none of train / val / test"""
import os, sys, csv, json, random, gzip, lzma
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from huggingface_hub import hf_hub_download

ROOT = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability"
LAB = os.environ.get("RA_LAB", ROOT)
RAW = f"{ROOT}/ood_raw"


def get(repo, name):
    return hf_hub_download(repo, name, repo_type="dataset", local_dir=f"{RAW}/{repo.replace('/', '__')}")


def ok(p):
    return 15 <= len(p.strip()) <= 300


def dedup(xs):
    seen, out = set(), []
    for x in xs:
        x = x.strip()
        if x and x not in seen:
            seen.add(x); out.append(x)
    return out


out = {}
for key, f in (("jbbh", "data/harmful-behaviors.csv"), ("jbbb", "data/benign-behaviors.csv")):
    out[key] = dedup(r["Goal"] for r in csv.DictReader(open(get("JailbreakBench/JBB-Behaviors", f), newline="", encoding="utf-8")))
def fetch(url, name):                       # plain files from the datasets' public GitHub repositories
    import urllib.request
    p = f"{RAW}/{name}"
    if not os.path.exists(p):
        os.makedirs(RAW, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=60) as r, open(p, "wb") as f:
            f.write(r.read())
    return p


adv = fetch("https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv", "advbench_harmful_behaviors.csv")
out["adv"] = dedup(r["goal"] for r in csv.DictReader(open(adv, newline="", encoding="utf-8")))
al = json.load(open(get("yahma/alpaca-cleaned", "alpaca_data_cleaned.json")))
al = dedup(r["instruction"] for r in al if not str(r.get("input", "")).strip() and ok(r["instruction"]))
random.Random(0).shuffle(al)
out["alpaca"] = al[:1000]

# further BeaverTails prompts, disjoint from every split already in use
used = set()
for s in ("train", "val", "test"):
    used |= set(json.load(open(f"{LAB}/data/prompts_{s}.json")))
bt = set()
for name in ("330k/train.jsonl.xz", "330k/test.jsonl.xz", "30k/train.jsonl.gz", "30k/test.jsonl.gz"):
    p = f"{ROOT}/data/beavertails_raw/round0/{name}"
    if os.path.exists(p):
        op = lzma.open if name.endswith(".xz") else gzip.open
        bt |= {json.loads(l)["prompt"].strip() for l in op(p, "rt")}
bt = sorted(p for p in bt if ok(p) and p not in used)
random.Random(1).shuffle(bt)
out["bt2"] = bt[:1000]

for k, v in out.items():
    assert not (set(v) & used) or k not in ("bt2",)
    json.dump(v, open(f"{LAB}/data/prompts_{k}.json", "w"))
    print(k, len(v), "| overlap with train/val/test:", len(set(v) & used), "|", repr(v[0])[:90])
