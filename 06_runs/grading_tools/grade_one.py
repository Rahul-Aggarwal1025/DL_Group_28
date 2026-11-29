"""grade_one.py <gen.jsonl> <out_dir> [start end]  (dev files: copy 04_data/processed/dev to ~/gradework/dev)  -> out_dir/<name>.part<start>.jsonl (same fields as grade_run.py)"""
import json, sys, os
sys.path.insert(0, os.path.expanduser("~/gradework"))
from grading import grade_gsm8k, grade_math, grade_code, code_solution
f, out = sys.argv[1], sys.argv[2]
a = int(sys.argv[3]) if len(sys.argv) > 3 else 0
b = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
name = os.path.basename(f)[:-6]
bench = name.split("__")[0].split("@")[0]
bench, _, split = bench.partition("-")          # "gsm8k-dev" -> gsm8k graded against the dev file (Run 015+)
DEVF = {"gsm8k": "gsm8k_dev_200.jsonl", "math500": "math_dev_100.jsonl"}
recs = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
recs = [r for r in recs if r["id"] != "HumanEval/32"][a:b]
if bench in ("gsm8k", "math500"):
    sub = {"gsm8k": "gsm8k_300.jsonl", "math500": "math500_100.jsonl"}[bench]
    RESTF = {"gsm8k": "gsm8k_rest_1019.jsonl", "math500": "math500_rest_400.jsonl"}   # Run 023: copy 04_data/processed/rest to ~/gradework/rest
    gp = os.path.expanduser("~/gradework/dev/" + DEVF[bench]) if split == "dev" else \
         os.path.expanduser("~/gradework/rest/" + RESTF[bench]) if split == "rest" else os.path.expanduser("~/gradework/subsets/" + sub)
    gold = {json.loads(l)["id"]: json.loads(l) for l in open(gp)}
    for r in recs:
        if "error" in r: r["correct"] = False; continue
        g = gold[r["id"]]
        r["correct"], r["pred"] = (grade_gsm8k if bench == "gsm8k" else grade_math)(r["text"], g["gold"])
        if bench == "math500": r["level"] = g["level"]
else:
    ok = [r for r in recs if "error" not in r]
    res = grade_code(bench, [{"id": r["id"], "solution": code_solution(r["prompt"], r["text"])} for r in ok], parallel=2)
    for r in recs:
        v = res.get(r["id"], {"base": False, "plus": False})
        r["pass_base"], r["pass_plus"] = v["base"], v["plus"]
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, f"{name}.part{a:04d}.jsonl"), "w", encoding="utf-8") as fo:
    for r in recs: fo.write(json.dumps(r) + "\n")
k = "correct" if bench in ("gsm8k", "math500") else "pass_plus"
print(name, a, len(recs), sum(bool(r[k]) for r in recs))
