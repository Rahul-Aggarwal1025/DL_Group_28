"""Run 015 merge: graded parts (~/gradework/out15) -> results/run015_translator_v5/graded + scores.json
with paired sign tests and full-compute loop-equivalents (C092 costs). Usage: python r15_merge.py <parts_dir>"""
import json, glob, os, sys, math, collections
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "run015_translator_v5")
parts = sys.argv[1]
recs = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(parts, "*.part*.jsonl"))):
    n = os.path.basename(f).split(".part")[0]
    recs[n] += [json.loads(l) for l in open(f) if l.strip()]
os.makedirs(os.path.join(R, "graded"), exist_ok=True)
ok = {}
for n, rs in recs.items():
    seen = {}
    for r in rs: seen[r["id"]] = r
    rs = list(seen.values())
    with open(os.path.join(R, "graded", n + ".jsonl"), "w") as fo:
        for r in rs: fo.write(json.dumps(r) + "\n")
    k = "pass_plus" if n.startswith("mbpp") else "correct"
    ok[n] = {r["id"]: bool(r[k]) for r in rs}
TR = {1: 0.153, 2: 0.102, 3: 0.051}; CHECK = 0.082
def shares(n):
    h = collections.Counter()
    for l in open(os.path.join(R, "features", n + ".jsonl")):
        if l.strip(): h.update(json.loads(l)["exits"])
    t = sum(h.values()); return {k: h[k] / t for k in (1, 2, 3, 4)}
def sign(a, b):
    ids = a.keys() & b.keys(); w = sum(a[i] and not b[i] for i in ids); l = sum(b[i] and not a[i] for i in ids); n = w + l
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(w, l) + 1)) / 2 ** n) if n else 1.0
    return {"a_only": w, "b_only": l, "p": round(p, 4)}
scores = {}
for n in sorted(ok):
    s = shares(n); avg = sum(k * v for k, v in s.items())
    tr = 0 if "_tr" not in n else sum(TR[k] * s[k] for k in (1, 2, 3))
    chk = 0 if "always" in n else CHECK * (avg - 1)
    scores[n] = {"n": len(ok[n]), "acc": round(100 * sum(ok[n].values()) / len(ok[n]), 1), "avg_loops": round(avg, 3),
                 "exit_share": {k: round(100 * v, 1) for k, v in s.items()}, "translator_cost": round(tr, 3),
                 "check_cost": round(chk, 3), "loop_equiv": round(avg + tr + chk, 3)}
tests = {}
for b in ("gsm8k-dev", "math500-dev", "mbpp-dev"):
    for rule in ("conf0.9", "conf0.9first0.995"):
        v5, v4 = f"{b}__full_{rule}_tr5_r256e", f"{b}__full_{rule}_tr4_r256e"
        tests[f"{v5} vs {v4}"] = sign(ok[v5], ok[v4])
        for v in (v5, v4): tests[f"{v} vs always2"] = sign(ok[v], ok[f"{b}__full_always2"])
json.dump({"scores": scores, "paired_sign_tests": tests,
           "note": "DEV sets. GSM8K exact match, MATH math-verify, MBPP+ EvalPlus 0.3.1 plus. loop_equiv = avg loops + translator FLOPs (0.153/0.102/0.051 per loop-1/2/3 exit) + confidence checks (0.082 per loop beyond 1), C092."},
          open(os.path.join(R, "scores.json"), "w"), indent=1)
for n, v in scores.items(): print(f"{n:48s} {v['acc']:5.1f}  loops {v['avg_loops']:.2f}  equiv {v['loop_equiv']:.2f}  L1 {v['exit_share'][1]:.0f}%")
for k, v in tests.items(): print(k, v)
