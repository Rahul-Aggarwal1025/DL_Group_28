# Run 015 prompt files (no downloads; all from the train splits already in 04_data/raw/train):
#  translator_train_gsm8k_extra.jsonl : 600 GSM8K-train questions = positions 2000-2599 of the seed-0 shuffle (first 2000 = Run 010
#                                       training prompts, last 200 = gsm8k dev set)
#  translator_train_math_extra.jsonl  : 800 MATH-train problems = per level positions 160-319 of the v4 pool (0-159 = v4 training,
#                                       last 20 = math dev set)
#  translator_onpolicy_prompts.jsonl  : prompts for ON-POLICY texts (written by the early-exit system itself, v4 + strict rule):
#                                       200 GSM8K (positions 2600-2799) + 200 MATH (per level 320-359). Code on-policy prompts come
#                                       from make_code_train_prompts.py (translator_onpolicy_code.jsonl).
# Asserts: no overlap with any earlier training prompt, the dev sets, or the test subsets.
import json, random, collections
from pathlib import Path
P = Path(__file__).resolve().parents[3]
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
norm = lambda t: " ".join(t.split()).lower()
T = P / "04_data/processed/translator"
used = {r["id"] for r in rd(T / "translator_train_prompts.jsonl")} | {r["id"] for r in rd(T / "translator_train_math.jsonl")}
dev = set()
for f in ("gsm8k_dev_200", "math_dev_100", "mbppplus_dev_100"):
    dev |= {r["id"] for r in rd(P / f"04_data/processed/dev/{f}.jsonl")}
test_txt = {norm(r["question"]) for f in ("gsm8k_300", "math500_100") for r in rd(P / f"04_data/processed/subsets/{f}.jsonl")}

gsm = rd(P / "04_data/raw/train/gsm8k_train.jsonl")
idx = list(range(len(gsm))); random.Random(0).shuffle(idx)
G = lambda ii: [{"id": f"gsm8k_train/{i}", "bench": "gsm8k", "question": gsm[i]["question"]} for i in ii]
g_extra, g_op = G(idx[2000:2600]), G(idx[2600:2800])

raw = rd(P / "04_data/raw/train/math_prm800k_train.jsonl"); test = rd(P / "04_data/raw/train/math500_prm800k_test.jsonl")
sub = rd(P / "04_data/processed/subsets/math500_100.jsonl")
bad_ids = {r["unique_id"] for r in test} | {r["id"] for r in sub}
bad_txt = {norm(r["problem"]) for r in test} | {norm(r["question"]) for r in sub}
pool = [r for r in raw if r["unique_id"].startswith("train/") and r["unique_id"] not in bad_ids
        and norm(r["problem"]) not in bad_txt and len(r["problem"]) <= 1200]
rng = random.Random(0); rng.shuffle(pool)                       # identical to make_math_train_prompts.py / make_dev_sets.py
by_lvl = collections.defaultdict(list)
for r in pool: by_lvl[r["level"]].append(r)
assert all(len(v) >= 380 for v in by_lvl.values()), {k: len(v) for k, v in by_lvl.items()}
M = lambda rr: [{"id": "math_train/" + r["unique_id"], "bench": "math500", "question": r["problem"], "level": r["level"],
                 "subject": r["subject"]} for r in rr]
m_extra = M([r for lv in sorted(by_lvl) for r in by_lvl[lv][160:320]])
m_op = M([r for lv in sorted(by_lvl) for r in by_lvl[lv][320:360]])

allrows = g_extra + g_op + m_extra + m_op
ids = [r["id"] for r in allrows]
assert len(ids) == len(set(ids)) and not (set(ids) & used) and not (set(ids) & dev)
assert not ({norm(r["question"]) for r in allrows} & test_txt)
for name, rows in [("translator_train_gsm8k_extra", g_extra), ("translator_train_math_extra", m_extra),
                   ("translator_onpolicy_prompts", g_op + m_op)]:
    with open(T / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(name, len(rows), dict(collections.Counter(r["bench"] for r in rows)))
print("MATH pool per level", {k: len(v) for k, v in sorted(by_lvl.items())})
