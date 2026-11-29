# Builds DEV sets for tuning translator/exit-rule choices (Run 015+) so the 4 test subsets are only touched at the end.
# All three are disjoint from (a) the test subsets in 04_data/processed/subsets and (b) every translator training prompt
# used so far (translator_train_prompts.jsonl = 2000 GSM8K-train + 596 MBPP non-plus; translator_train_math.jsonl = 800 MATH-train).
#  gsm8k_dev_200.jsonl   : GSM8K TRAIN split, the LAST 200 of the same seed-0 shuffle whose first 2000 are training prompts.
#  math_dev_100.jsonl    : MATH train split (PRM800K, ids train/...), same pool + seed-0 shuffle as make_math_train_prompts.py,
#                          the LAST 20 per level (training took the first 160 per level). Same fields as math500_100.jsonl.
#  mbppplus_dev_100.jsonl: 100 MBPP+ tasks NOT in mbppplus_150.jsonl (seed 0). Graded with EvalPlus plus tests like the test set.
#                          (Caveat: these are part of full MBPP+; if we ever report full-378 MBPP+, report it without these 100.)
# Future training data must exclude all ids listed here (load them as a blocklist). HumanEval has no dev set (only 164 tasks).
import json, random, collections, gzip
from pathlib import Path
P = Path(__file__).resolve().parents[3]
D = P / "04_data/processed/dev"
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
train_ids = {r["id"] for r in rd(P / "04_data/processed/translator/translator_train_prompts.jsonl")} | \
            {r["id"] for r in rd(P / "04_data/processed/translator/translator_train_math.jsonl")}
norm = lambda t: " ".join(t.split()).lower()

# GSM8K
gsm = rd(P / "04_data/raw/train/gsm8k_train.jsonl")
idx = list(range(len(gsm))); random.Random(0).shuffle(idx)
test_q = {norm(r["question"]) for r in rd(P / "04_data/processed/subsets/gsm8k_300.jsonl")}
g = [{"id": f"gsm8k_train/{i}", "question": gsm[i]["question"], "gold": gsm[i]["answer"].split("####")[-1].strip().replace(",", "")}
     for i in idx[-200:]]
assert not ({r["id"] for r in g} & train_ids) and not ({norm(r["question"]) for r in g} & test_q)

# MATH (replicates make_math_train_prompts.py pool exactly)
raw = rd(P / "04_data/raw/train/math_prm800k_train.jsonl"); test = rd(P / "04_data/raw/train/math500_prm800k_test.jsonl")
sub = rd(P / "04_data/processed/subsets/math500_100.jsonl")
bad_ids = {r["unique_id"] for r in test} | {r["id"] for r in sub}
bad_txt = {norm(r["problem"]) for r in test} | {norm(r["question"]) for r in sub}
pool = [r for r in raw if r["unique_id"].startswith("train/") and r["unique_id"] not in bad_ids
        and norm(r["problem"]) not in bad_txt and len(r["problem"]) <= 1200]
rng = random.Random(0); rng.shuffle(pool)
by_lvl = collections.defaultdict(list)
for r in pool: by_lvl[r["level"]].append(r)
m = [{"id": "math_train/" + r["unique_id"], "question": r["problem"], "gold": r["answer"], "level": r["level"], "subject": r["subject"]}
     for lv in sorted(by_lvl) for r in by_lvl[lv][-20:]]
assert len(m) == 100 and not ({r["id"] for r in m} & train_ids)

# MBPP+
plus = [json.loads(l) for l in gzip.open(P / "04_data/raw/benchmarks/MbppPlus.jsonl.gz", "rt", encoding="utf-8")]
test_mb = {r["id"] for r in rd(P / "04_data/processed/subsets/mbppplus_150.jsonl")}
rest = [r for r in plus if r["task_id"] not in test_mb]; random.Random(0).shuffle(rest)
mb = [{"id": r["task_id"], "prompt": r["prompt"], "entry_point": r["entry_point"]} for r in rest[:100]]
mbpp_train_nums = {i.split("/")[1] for i in train_ids if i.startswith("mbpp_train/")}
assert not ({r["id"].split("/")[1] for r in mb} & mbpp_train_nums) and not ({r["id"] for r in mb} & test_mb)

for name, rows in [("gsm8k_dev_200", g), ("math_dev_100", m), ("mbppplus_dev_100", mb)]:
    with open(D / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(name, len(rows))
print("MATH dev levels", dict(collections.Counter(r["level"] for r in m)), "| MBPP+ not-in-test pool", len(rest),
      "| GSM8K/MATH unused train left for new training data:", len(idx) - 2200, sum(max(0, len(v) - 180) for v in by_lvl.values()))
