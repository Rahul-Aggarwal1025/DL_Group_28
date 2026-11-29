import json, glob, os, sys, math
R = os.path.expanduser("~/mnt/Project/06_runs/results")
RUN = os.path.join(R, "run014_v3sweep_translator_v4")
OUT = os.path.expanduser("~/gradework/out14")
# 1) merge chunk files -> RUN/graded/<name>.jsonl
os.makedirs(os.path.join(RUN, "graded"), exist_ok=True)
names = sorted({os.path.basename(p).split(".part")[0] for p in glob.glob(OUT + "/*.jsonl")})
for n in names:
    recs = []
    for p in sorted(glob.glob(f"{OUT}/{n}.part*.jsonl")):
        recs += [json.loads(l) for l in open(p)]
    with open(os.path.join(RUN, "graded", n + ".jsonl"), "w") as fo:
        for r in recs: fo.write(json.dumps(r) + "\n")

def bench_of(n): return n.split("__")[0].split("@")[0]
def ok(r, b): return bool(r["correct"]) if b in ("gsm8k", "math500") else bool(r["pass_plus"])
def load(run, n):
    for sub in ("graded", "generations"):
        p = os.path.join(R, run, sub, n + ".jsonl")
        if os.path.exists(p):
            b = bench_of(n); d = {}
            for l in open(p):
                if not l.strip(): continue
                r = json.loads(l)
                if r["id"] == "HumanEval/32": continue
                if sub == "generations" and b != "gsm8k": continue
                d[r["id"]] = ok(r, b)
            if d: return d
    return None
def loops(run, n):
    if "always" in n and "_cd" not in n and "_tr" not in n: return float(n.split("always")[1][0])
    try: return json.load(open(os.path.join(R, run, "summary.json")))[n]["avg_exit_per_token"]
    except Exception: return None
def sign(a, b):
    ids = sorted(set(a) & set(b)); w = sum(a[i] and not b[i] for i in ids); l = sum(b[i] and not a[i] for i in ids)
    k, m = min(w, l), w + l
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, j) for j in range(k + 1)) / 2 ** m)
    A = 100 * sum(a[i] for i in ids) / len(ids); B = 100 * sum(b[i] for i in ids) / len(ids)
    return f"{A:.1f} vs {B:.1f} (n={len(ids)}, +{w}/-{l}, p={p:.3g})"

R14 = "run014_v3sweep_translator_v4"
base = {  # bench -> label -> (run, name)
 "gsm8k": {"always1": (R14, "gsm8k__full_always1"), "always2": ("run009_ee_sweep", "gsm8k__full_always2"),
           "always3": ("run009_ee_sweep", "gsm8k__full_always3"), "always4": ("run008_kv_diagnosis", "gsm8k__full_always4"),
           "copyfwd": ("run008_kv_diagnosis", "gsm8k__full_conf0.9"), "v3": ("run013_translator_v3", "gsm8k__full_conf0.9_tr3_r256e"),
           "v3_first0.995": ("run013_translator_v3", "gsm8k__full_conf0.9first0.995_tr3_r256e"),
           "min2": ("run011_translator_v2", "gsm8k__full_conf0.9min2")},
 "humaneval@instruct": {"always1": (R14, "humaneval@instruct__full_always1"), "always2": ("run009_ee_sweep", "humaneval@instruct__full_always2"),
           "always4": ("run009_ee_sweep", "humaneval@instruct__full_always4"), "copyfwd": ("run009_ee_sweep", "humaneval@instruct__full_conf0.9"),
           "v3": ("run013_translator_v3", "humaneval@instruct__full_conf0.9_tr3_r256e"),
           "v3_first0.995": (R14, "humaneval@instruct__full_conf0.9first0.995_tr3_r256e"),
           "min2": ("run011_translator_v2", "humaneval@instruct__full_conf0.9min2")},
 "mbpp": {"always1": (R14, "mbpp__full_always1"), "always2": ("run009_ee_sweep", "mbpp__full_always2"),
           "always4": ("run009_ee_sweep", "mbpp__full_always4"), "copyfwd": ("run008_kv_diagnosis", "mbpp__full_conf0.9"),
           "v3": ("run013_translator_v3", "mbpp__full_conf0.9_tr3_r256e"),
           "v3_first0.995": (R14, "mbpp__full_conf0.9first0.995_tr3_r256e"),
           "min2": ("run012_min2_controls", "mbpp__full_conf0.9min2")},
 "math500": {"always1": (R14, "math500__full_always1"), "always2": ("run009_ee_sweep", "math500__full_always2"),
           "always4": ("run009_ee_sweep", "math500__full_always4"), "copyfwd": ("run009_ee_sweep", "math500__full_conf0.9"),
           "v3": ("run013_translator_v3", "math500__full_conf0.9_tr3_r256e"),
           "v3_first0.995": (R14, "math500__full_conf0.9first0.995_tr3_r256e"),
           "min2": ("run012_min2_controls", "math500__full_conf0.9min2")},
}
scores, tests, table = {}, {}, {}
for b, bl in base.items():
    lab = {}
    for k, (run, n) in bl.items():
        d = load(run, n); L = loops(run, n)
        if d is None: print("MISSING", b, k, run, n); continue
        lab[k] = (d, L)
    for n in names:
        if not n.startswith(b + "__"): continue
        d = load(R14, n); L = loops(R14, n)
        scores[n] = {"n": len(d), "acc": round(100 * sum(d.values()) / len(d), 2), "avg_loops": L}
        k = n.split("__full_")[1]
        lab.setdefault(k, (d, L))
    a1, a2 = lab["always1"], lab["always2"]
    acc = lambda d: 100 * sum(d.values()) / len(d)
    table[b] = {k: [round(acc(d), 1), round(L, 3) if L else L] for k, (d, L) in lab.items()}
    for k, (d, L) in lab.items():
        if k.startswith("always") or k in ("copyfwd", "min2"): continue
        if L and 1 <= L <= 2: table[b][k].append(f"equal-compute fixed1/2 mix: {acc(a1[0]) + (L-1)*(acc(a2[0])-acc(a1[0])):.1f}")
        for ref in ("always1", "always2", "always4", "copyfwd", "v3", "v3_first0.995"):
            if ref == k or ref not in lab: continue
            tests[f"{b}: {k} vs {ref}"] = sign(d, lab[ref][0])
json.dump({"scores": scores, "table_acc_loops": table, "paired_sign_tests": tests,
           "note": "code = pass@1 plus (HumanEval/32 excluded); GSM8K/MATH = acc. loops = avg exits per token."},
          open(os.path.join(RUN, "scores.json"), "w"), indent=1)
for b in table:
    print("==", b); [print("  ", k, v) for k, v in table[b].items()]
print(); [print(k, "|", v) for k, v in tests.items()]
