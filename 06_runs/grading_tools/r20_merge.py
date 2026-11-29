"""Run 020/022/019 final merge (22 Nov 2026).
Reads graded files (results/<run>/graded/*.jsonl; GSM8K falls back to the live `correct` in generations/),
per-token exits (results/<run>/features/*.jsonl) and writes:
  results/run020_final_benchmark/scores.json  (TEST sets: acc, loops, full-compute loop-equivalents, gap to fixed-depth line, sign tests)
  results/run022_prof_ideas/scores.json        (DEV sets: Run 022 + Run 019 v7 vs tiny)
Usage (Project folder): python 06_runs/grading_tools/r20_merge.py
Costs (C092, C101, Run 019 doc): translator FLOPs in loop-equivalents per exit at loop 1/2/3; checks 0.082 per loop beyond 1.
"""
import json, glob, os, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))

TINY = {1: 0.031, 2: 0.021, 3: 0.010}
COST = {  # translator tag -> per-exit cost; extra per-deep-loop cost
    "tr3_r256e": ({1: 0.153, 2: 0.102, 3: 0.051}, 0.0), "tr4_r256e": ({1: 0.153, 2: 0.102, 3: 0.051}, 0.0),
    "tr5_r256e": ({1: 0.153, 2: 0.102, 3: 0.051}, 0.0),
    "tr7t_r64nh": (TINY, 0.0), "tr9k_r64nh_kv": (TINY, 0.0),
    "tr9e_r64nh_evo": ({1: 0.031, 2: 0.0315, 3: 0.015}, 0.0),   # evo branch: +50% input MACs on loop-2/3 exits
    "nm7r": ({1: 0.0409, 2: 0.0262, 3: 0.0183}, 0.0026),         # v7 writer + reader LoRA per deep loop run
}
CHECK = 0.082


def find(name, kind, prefer=()):
    for run in prefer:
        p = os.path.join(RES, run, kind, name + ".jsonl")
        if os.path.exists(p): return p
    hits = sorted(glob.glob(os.path.join(RES, "*", kind, name + ".jsonl")))
    return hits[-1] if hits else None


def outcomes(name, prefer=()):
    p = find(name, "graded", prefer)
    src = p
    if p is None and name.split("__")[0].split("-")[0] == "gsm8k":
        p = find(name, "generations", prefer); src = p
    if p is None: return None, None
    k = "pass_plus" if name.startswith(("mbpp", "humaneval")) else "correct"
    out = {}
    for l in open(p, encoding="utf-8"):
        if not l.strip(): continue
        r = json.loads(l)
        if r["id"] == "HumanEval/32": continue
        out[r["id"]] = bool(r.get(k, False))
    return out, os.path.relpath(src, RES)


def shares(name, prefer=()):
    p = find(name, "features", prefer)
    if p is None:
        if "always" in name:
            k = int(name.split("always")[1][0]); return {i: float(i == k) for i in (1, 2, 3, 4)}
        return None
    h = collections.Counter()
    for l in open(p, encoding="utf-8"):
        if l.strip(): h.update(json.loads(l)["exits"])
    t = sum(h.values()); return {k: h[k] / t for k in (1, 2, 3, 4)}


def tag_of(name):
    for t in COST:
        if name.endswith("_" + t): return t
    return None


def score(name, prefer=()):
    ok, src = outcomes(name, prefer)
    if ok is None: return None
    s = shares(name, prefer)
    d = {"n": len(ok), "acc": round(100 * sum(ok.values()) / len(ok), 1), "src": src}
    if s:
        avg = sum(k * v for k, v in s.items()); t = tag_of(name)
        tr = 0.0
        if t:
            per, deep = COST[t]; tr = sum(per[k] * s[k] for k in (1, 2, 3)) + deep * (avg - 1)
        chk = 0.0 if "always" in name else CHECK * (avg - 1)
        d.update(avg_loops=round(avg, 3), exit_share={k: round(100 * v, 1) for k, v in s.items()},
                 translator_cost=round(tr, 3), check_cost=round(chk, 3), loop_equiv=round(avg + tr + chk, 3))
    return d, ok


def sign(a, b):
    ids = a.keys() & b.keys(); w = sum(a[i] and not b[i] for i in ids); l = sum(b[i] and not a[i] for i in ids); n = w + l
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(w, l) + 1)) / 2 ** n) if n else 1.0
    return {"n_paired": len(ids), "a_only": w, "b_only": l, "p": round(p, 4)}


def line_at(fixed, x):
    """fixed: {loops: acc}; piecewise-linear interpolation (flat beyond the ends)."""
    xs = sorted(fixed)
    if x <= xs[0]: return fixed[xs[0]]
    for a, b in zip(xs, xs[1:]):
        if x <= b: return fixed[a] + (fixed[b] - fixed[a]) * (x - a) / (b - a)
    return fixed[xs[-1]]


def build(benches, configs, prefer, fixed_names):
    scores, okd = {}, {}
    for b in benches:
        for c in configs:
            n = f"{b}__full_{c}"
            r = score(n, prefer)
            if r is None: continue
            scores[n], okd[n] = r
        fixed = {k: scores[f"{b}__full_always{k}"]["acc"] for k in fixed_names if f"{b}__full_always{k}" in scores}
        for c in configs:
            n = f"{b}__full_{c}"
            if n in scores and "loop_equiv" in scores[n] and len(fixed) >= 2 and "always" not in c:
                scores[n]["fixed_line_at_equiv"] = round(line_at(fixed, scores[n]["loop_equiv"]), 1)
                scores[n]["gap_vs_fixed_line"] = round(scores[n]["acc"] - scores[n]["fixed_line_at_equiv"], 1)
    return scores, okd


def pooled(okd, benches, a, b):
    A, B = {}, {}
    for bn in benches:
        na, nb = f"{bn}__full_{a}", f"{bn}__full_{b}"
        if na in okd and nb in okd:
            A.update({bn + ":" + k: v for k, v in okd[na].items()}); B.update({bn + ":" + k: v for k, v in okd[nb].items()})
    return sign(A, B) if A else None


def table(scores, benches, configs, label):
    print(f"\n== {label}: acc (loop-equivalents) [gap to fixed-depth line]")
    print(f"{'config':34s}" + "".join(f"{b:>26s}" for b in benches))
    for c in configs:
        row = f"{c:34s}"
        for b in benches:
            s = scores.get(f"{b}__full_{c}")
            if not s: row += f"{'-':>26s}"; continue
            g = f" [{s['gap_vs_fixed_line']:+.1f}]" if "gap_vs_fixed_line" in s else ""
            row += f"{s['acc']:>6.1f} ({s.get('loop_equiv', 0):.2f}){g:>9s}".rjust(26)
        print(row)


# ---------------- TEST sets (Run 020 + old baselines) ----------------
TB = ["gsm8k", "math500", "humaneval@instruct", "mbpp"]
TC = ["always1", "always2", "always3", "always4", "conf0.9", "conf0.9first0.995", "conf0.9_oraclekv",
      "conf0.9_tr3_r256e", "conf0.9first0.995_tr3_r256e", "conf0.9_tr4_r256e", "conf0.9first0.995_tr4_r256e",
      "conf0.9_tr5_r256e", "conf0.9first0.995_tr5_r256e", "conf0.9_tr7t_r64nh", "conf0.9first0.995_tr7t_r64nh"]
PREF_T = ("run020_final_benchmark", "run014_v3sweep_translator_v4", "run013_translator_v3", "run009_ee_sweep", "run008_kv_diagnosis")
ts, tok = build(TB, TC, PREF_T, (1, 2, 3, 4))
tests = {}
for rule in ("conf0.9", "conf0.9first0.995"):
    tiny = f"{rule}_tr7t_r64nh"
    for other in (f"{rule}_tr5_r256e", f"{rule}_tr3_r256e", f"{rule}_tr4_r256e", "always2", "always3", "always4", rule):
        for b in TB:
            na, nb = f"{b}__full_{tiny}", f"{b}__full_{other}"
            if na in tok and nb in tok: tests[f"{na} vs {other}"] = sign(tok[na], tok[nb])
        tests[f"POOLED {tiny} vs {other}"] = pooled(tok, TB, tiny, other)
table(ts, TB, TC, "TEST sets")
json.dump({"scores": ts, "paired_sign_tests": tests,
           "note": "TEST subsets (GSM8K 300, MATH-500 100, HumanEval+ 163 (HE/32 dropped), MBPP+ 150). GSM8K exact, MATH math-verify, code EvalPlus 0.3.1 plus. "
                   "loop_equiv = avg loops + translator FLOPs + confidence checks (0.082 per loop beyond 1). gap = acc minus fixed-depth line (always1..4, linear) at loop_equiv. "
                   "conf0.9first0.995 without a translator = copy-forward + strict rule (cfstrict, Run 020); conf0.9 = copy-forward (run008/009)."},
          open(os.path.join(RES, "run020_final_benchmark", "scores.json"), "w"), indent=1)

# ---------------- DEV sets (Run 022 + Run 019 v7, vs tiny Run 018) ----------------
DB = ["gsm8k-dev", "math500-dev", "mbpp-dev"]
DC = ["always1", "always2", "always3", "conf0.9_tr7t_r64nh", "conf0.9first0.995_tr7t_r64nh",
      "conf0.9_tr9k_r64nh_kv", "conf0.9first0.995_tr9k_r64nh_kv", "conf0.9_tr9e_r64nh_evo", "conf0.9first0.995_tr9e_r64nh_evo",
      "conf0.9memq75_tr7t_r64nh", "conf0.9rv25_tr7t_r64nh", "conf0.9memq50_tr7t_r64nh", "conf0.9rv50_tr7t_r64nh",
      "conf0.9_nm7r", "conf0.9first0.995_nm7r", "conf0.9mem75_nm7r"]
PREF_D = ("run022_prof_ideas", "run019_nativemem", "run018_translator_small", "run016_translator_v6_context", "run015_translator_v5")
ds, dok = build(DB, DC, PREF_D, (1, 2, 3))
dtests = {}
for a, b in [("conf0.9memq75_tr7t_r64nh", "conf0.9rv25_tr7t_r64nh"), ("conf0.9memq50_tr7t_r64nh", "conf0.9rv50_tr7t_r64nh"),
             ("conf0.9memq75_tr7t_r64nh", "conf0.9_tr7t_r64nh"), ("conf0.9memq50_tr7t_r64nh", "conf0.9first0.995_tr7t_r64nh"),
             ("conf0.9_tr9k_r64nh_kv", "conf0.9_tr7t_r64nh"), ("conf0.9first0.995_tr9k_r64nh_kv", "conf0.9first0.995_tr7t_r64nh"),
             ("conf0.9_tr9e_r64nh_evo", "conf0.9_tr7t_r64nh"), ("conf0.9first0.995_tr9e_r64nh_evo", "conf0.9first0.995_tr7t_r64nh"),
             ("conf0.9_nm7r", "conf0.9_tr7t_r64nh"), ("conf0.9first0.995_nm7r", "conf0.9first0.995_tr7t_r64nh"),
             ("conf0.9mem75_nm7r", "conf0.9_nm7r")]:
    for bn in DB:
        na, nb = f"{bn}__full_{a}", f"{bn}__full_{b}"
        if na in dok and nb in dok: dtests[f"{na} vs {b}"] = sign(dok[na], dok[nb])
    dtests[f"POOLED {a} vs {b}"] = pooled(dok, DB, a, b)
table(ds, DB, DC, "DEV sets")
json.dump({"scores": ds, "paired_sign_tests": dtests,
           "note": "DEV sets (GSM8K 200, MATH 100, MBPP+ 100). Same grading/cost rules as run020 scores.json; risk head / random veto cost ~0 (2K-param linear on h_1). "
                   "tiny = run018 tr7t_r64nh; kv = tiny recipe + 0.1 KV loss (tr9k); evo = tiny + zero-init loop-2 KV branch (tr9e, best ckpt = step 0); "
                   "memqXX = MemAware risk veto at risk quantile XX; rvYY = RandomVeto YY% (control); nm7r = v7 NativeMem (Run 019)."},
          open(os.path.join(RES, "run022_prof_ideas", "scores.json"), "w"), indent=1)

print("\n== sign tests (POOLED over benches; a_only/b_only/p)")
for k, v in list(tests.items()) + list(dtests.items()):
    if k.startswith("POOLED") and v: print(f"{k:80s} {v['a_only']:4d} {v['b_only']:4d}  p={v['p']}")
