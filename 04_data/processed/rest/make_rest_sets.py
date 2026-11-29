# Run 023 (23 Nov): the REST of each full test benchmark = full set minus the test subset (and minus the MBPP+ dev set).
# Full benchmark result = test-subset files (Runs 008-020, deterministic) + these rest files.
#  gsm8k_rest_1019.jsonl   : GSM8K test (1319) minus gsm8k_300 (ids gsm8k/<index in test file>, gold after ####, commas removed)
#  math500_rest_400.jsonl  : MATH-500 (500) minus math500_100 (id = unique_id; same fields as math500_100)
#  mbppplus_rest_128.jsonl : MBPP+ (378) minus mbppplus_150 minus mbppplus_dev_100 (dev was used for tuning -> full MBPP+ = 278)
# HumanEval+ needs nothing: humanevalplus_164 already is the full set.
import json, gzip
from pathlib import Path
P = Path(__file__).resolve().parents[3]
D = P / "04_data/processed/rest"
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def wr(name, rows):
    with open(D / name, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(name, len(rows))
sub = lambda f: {r["id"] for r in rd(P / "04_data/processed/subsets" / f)}

g = rd(P / "04_data/raw/benchmarks/gsm8k_test.jsonl"); s = sub("gsm8k_300.jsonl")
G = [{"id": f"gsm8k/{i}", "question": r["question"], "gold": r["answer"].split("####")[-1].strip().replace(",", "")}
     for i, r in enumerate(g) if f"gsm8k/{i}" not in s]
assert len(G) == 1019; wr("gsm8k_rest_1019.jsonl", G)

m = rd(P / "04_data/raw/benchmarks/math500_test.jsonl"); s = sub("math500_100.jsonl")
M = [{"id": r["unique_id"], "question": r["problem"], "gold": r["answer"], "level": r["level"], "subject": r["subject"]}
     for r in m if r["unique_id"] not in s]
assert len(M) == 400; wr("math500_rest_400.jsonl", M)

mb = [json.loads(l) for l in gzip.open(P / "04_data/raw/benchmarks/MbppPlus.jsonl.gz", "rt", encoding="utf-8")]
s = sub("mbppplus_150.jsonl") | {r["id"] for r in rd(P / "04_data/processed/dev/mbppplus_dev_100.jsonl")}
B = [{"id": r["task_id"], "prompt": r["prompt"], "entry_point": r["entry_point"]} for r in mb if r["task_id"] not in s]
assert len(B) == 128; wr("mbppplus_rest_128.jsonl", B)
