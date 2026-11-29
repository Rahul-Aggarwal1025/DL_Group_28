"""Official grading of a generation run (run in an isolated Linux sandbox with evalplus + math-verify).

python grade_run.py <run_dir>   ->  <run_dir>/graded/*.jsonl  and  <run_dir>/scores.json
HumanEval/32 is excluded: its official reference solution fails under evalplus 0.3.1 (checker bug).
"""
import json, sys, glob, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grading import grade_gsm8k, grade_math, grade_code, code_solution

EXCLUDE = {"HumanEval/32"}


def main(run_dir):
    os.makedirs(os.path.join(run_dir, "graded"), exist_ok=True)
    scores = {}
    for f in sorted(glob.glob(os.path.join(run_dir, "generations", "*.jsonl"))):
        name = os.path.basename(f)[:-6]
        bench = name.split("__")[0].rsplit("_L", 1)[0].split("@")[0]
        recs = []
        for l in open(f, encoding="utf-8"):
            try:
                recs.append(json.loads(l)) if l.strip() else None
            except json.JSONDecodeError:
                pass
        recs = [r for r in recs if r["id"] not in EXCLUDE]
        if bench in ("gsm8k", "math500"):
            sub = {"gsm8k": "gsm8k_300.jsonl", "math500": "math500_100.jsonl"}[bench]
            gold = {}
            for p in glob.glob(os.path.join(run_dir, "..", "..", "..", "..", "04_data", "processed", "subsets", sub)) + \
                     glob.glob(os.path.join(os.environ.get("SUBSETS", ""), sub)):
                gold = {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}
            for r in recs:
                if "error" in r: r["correct"] = False; continue
                g = gold[r["id"]]["gold"]
                r["correct"], r["pred"] = (grade_gsm8k if bench == "gsm8k" else grade_math)(r["text"], g)
                if bench == "math500": r["level"] = gold[r["id"]]["level"]
            s = {"n": len(recs), "acc": round(sum(r["correct"] for r in recs) / max(1, len(recs)), 4)}
            if bench == "math500":
                s["acc_by_level"] = {lv: round(sum(r["correct"] for r in recs if r["level"] == lv) /
                                               max(1, sum(r["level"] == lv for r in recs)), 3) for lv in range(1, 6)}
        else:
            ok = [r for r in recs if "error" not in r]
            res = grade_code(bench, [{"id": r["id"], "solution": code_solution(r["prompt"], r["text"])} for r in ok])
            for r in recs:
                v = res.get(r["id"], {"base": False, "plus": False})
                r["pass_base"], r["pass_plus"] = v["base"], v["plus"]
            s = {"n": len(recs), "pass@1_base": round(sum(r["pass_base"] for r in recs) / max(1, len(recs)), 4),
                 "pass@1_plus": round(sum(r["pass_plus"] for r in recs) / max(1, len(recs)), 4)}
        s["avg_gen_len"] = round(sum(r.get("n_new", 0) for r in recs) / max(1, len(recs)), 1)
        s["hit_max"] = sum(bool(r.get("hit_max")) for r in recs)
        scores[name] = s
        with open(os.path.join(run_dir, "graded", name + ".jsonl"), "w", encoding="utf-8") as fo:
            for r in recs: fo.write(json.dumps(r) + "\n")
        print(name, json.dumps(s))
    json.dump(scores, open(os.path.join(run_dir, "scores.json"), "w"), indent=2)
    return scores


if __name__ == "__main__":
    main(sys.argv[1])
