# Blocklist for cleaning downloaded code prompts (make_code_train_prompts.py, run on the HPC): built on the laptop from
# ALL HumanEval+ (164) and MBPP+ (378) tasks, all 974 original MBPP tasks, our dev sets and earlier training prompts.
#   names : function names (entry points) that a downloaded prompt may not define
#   ngrams: hashes (md5[:16]) of every 10-word window of their text; a downloaded prompt sharing any one is dropped
import json, gzip, re, hashlib
from pathlib import Path
P = Path(__file__).resolve().parents[3]
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
words = lambda t: re.findall(r"[a-z0-9]+", t.lower())
def grams(t, n=10):
    w = words(t)
    return {hashlib.md5(" ".join(w[i:i + n]).encode()).hexdigest()[:16] for i in range(len(w) - n + 1)}
names, ng, texts = set(), set(), 0
he = [json.loads(l) for l in gzip.open(P / "04_data/raw/benchmarks/HumanEvalPlus.jsonl.gz", "rt", encoding="utf-8")]
mp = [json.loads(l) for l in gzip.open(P / "04_data/raw/benchmarks/MbppPlus.jsonl.gz", "rt", encoding="utf-8")]
for r in he + mp:
    names.add(r["entry_point"]); ng |= grams(r["prompt"]); ng |= grams(r.get("canonical_solution", "")); texts += 1
for r in rd(P / "04_data/raw/train/mbpp_full.jsonl"):
    ng |= grams(r["text"]); texts += 1
    tl = r["test_list"] if isinstance(r["test_list"], list) else eval(r["test_list"])
    for t in tl:
        m = re.match(r"\s*assert\s+(?:not\s+)?(?:\w+\()?\s*([A-Za-z_]\w*)\(", t)
        if m: names.add(m.group(1))
    for m in re.finditer(r"^def\s+([A-Za-z_]\w*)\s*\(", r["code"], re.M): names.add(m.group(1))
for f in ("04_data/processed/dev/mbppplus_dev_100.jsonl", "04_data/processed/translator/translator_train_prompts.jsonl"):
    for r in rd(P / f):
        if "prompt" in r: ng |= grams(r["prompt"]); texts += 1
names -= {"set", "sorted", "len", "sum", "list", "tuple", "abs", "math", "round", "str", "int", "max", "min"}
out = P / "04_data/processed/translator/decontam_blocklist.json"
json.dump({"names": sorted(names), "ngrams": sorted(ng), "n_texts": texts}, open(out, "w"))
print(f"blocklist: {len(names)} function names, {len(ng)} 10-gram hashes from {texts} texts -> {out.name}")
