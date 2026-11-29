"""Dump every number the deck uses into deck_facts.json (per-item outcomes included, so CIs / sign tests are recomputed from raw grades).
Run from the Project folder:  python 06_runs/grading_tools/deck_facts.py"""
import json, glob, os, collections
RES = "06_runs/results"
TINY = {1: 0.031, 2: 0.021, 3: 0.010}; BIG = {1: 0.153, 2: 0.102, 3: 0.051}; V1 = {1: 0.0765, 2: 0.051, 3: 0.0255}
COST = {"tr_r128": V1, "tr2_r256w": BIG, "tr3_r256e": BIG, "tr4_r256e": BIG, "tr5_r256e": BIG, "tr7t_r64nh": TINY,
        "tr9k_r64nh_kv": TINY, "tr9e_r64nh_evo": {1: 0.031, 2: 0.0315, 3: 0.015}}
CHECK = 0.082
def find(name, kind, prefer):
    for run in prefer:
        p = f"{RES}/{run}/{kind}/{name}.jsonl"
        if os.path.exists(p): return p
    h = sorted(glob.glob(f"{RES}/*/{kind}/{name}.jsonl")); return h[-1] if h else None
def get(name, prefer=()):
    p = find(name, "graded", prefer); src = p
    if p is None and name.startswith("gsm8k"): p = find(name, "generations", prefer); src = p
    if p is None: return None
    k = "pass_plus" if name.startswith(("mbpp", "humaneval")) else "correct"
    items = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r["id"] != "HumanEval/32": items[r["id"]] = bool(r.get(k, False))
    d = {"src": src, "n": len(items), "acc": round(100 * sum(items.values()) / len(items), 2), "items": items}
    fp = find(name, "features", prefer)
    if fp or "always" in name:
        if fp:
            h = collections.Counter()
            for l in open(fp, encoding="utf-8"):
                if l.strip(): h.update(json.loads(l)["exits"])
            t = sum(h.values()); s = {k: h[k] / t for k in (1, 2, 3, 4)}
        else:
            kk = int(name.split("always")[1][0]); s = {k: float(k == kk) for k in (1, 2, 3, 4)}
        avg = sum(k * v for k, v in s.items())
        tag = next((t for t in COST if name.endswith("_" + t)), None)
        tr = sum(COST[tag][k] * s[k] for k in (1, 2, 3)) if tag else 0.0
        chk = 0.0 if "always" in name else CHECK * (avg - 1)
        d.update(loops=round(avg, 4), translator=round(tr, 4), checks=round(chk, 4), loop_eq=round(avg + tr + chk, 4),
                 exit_share={k: round(100 * v, 2) for k, v in s.items()})
    return d
PT = ("run020_final_benchmark", "run014_v3sweep_translator_v4", "run013_translator_v3", "run012_min2_controls", "run011_translator_v2",
      "run010_note_translator", "run009_ee_sweep", "run008_kv_diagnosis", "run007_early_exit")
B = ["gsm8k", "math500", "humaneval@instruct", "mbpp"]
C = ["always1", "always2", "always3", "always4", "conf0.9", "conf0.9first0.995", "conf0.9_oraclekv", "conf0.9min2", "gate0.5",
     "conf0.9_tr_r128", "conf0.9_tr2_r256w", "conf0.9_tr3_r256e", "conf0.9first0.995_tr3_r256e", "conf0.9_tr4_r256e", "conf0.9first0.995_tr4_r256e",
     "conf0.9_tr5_r256e", "conf0.9first0.995_tr5_r256e", "conf0.9_tr7t_r64nh", "conf0.9first0.995_tr7t_r64nh"]
out = {"test": {}, "shared": {}, "dev": {}}
for b in B:
    for c in C:
        d = get(f"{b}__full_{c}", PT)
        if d: out["test"][f"{b}|{c}"] = d
    d = get(f"{b}__shared_always4", ("run007_early_exit",))
    if d: out["shared"][b] = d
DB = ["gsm8k-dev", "math500-dev", "mbpp-dev"]
DC = ["always1", "always2", "always3", "conf0.9_tr7t_r64nh", "conf0.9first0.995_tr7t_r64nh", "conf0.9_tr9k_r64nh_kv", "conf0.9first0.995_tr9k_r64nh_kv",
      "conf0.9memq75_tr7t_r64nh", "conf0.9rv25_tr7t_r64nh", "conf0.9memq50_tr7t_r64nh", "conf0.9rv50_tr7t_r64nh"]
PD = ("run022_prof_ideas", "run018_translator_small", "run016_translator_v6_context", "run015_translator_v5")
for b in DB:
    for c in DC:
        d = get(f"{b}__full_{c}", PD)
        if d: out["dev"][f"{b}|{c}"] = d
# token statistics from the fixed-4 run (teacher-forced on its own text)
tok = {}
for b in B:
    n = 0; settle = collections.Counter(); c1 = 0; c1a = 0; a1 = 0
    for l in open(f"{RES}/run020_final_benchmark/features/{b}__full_always4.jsonl", encoding="utf-8"):
        for t in json.loads(l)["log"]:
            a = t["arg"]; n += 1; k = 4
            while k > 1 and a[k - 2] == a[3]: k -= 1
            settle[k] += 1; a1 += a[0] == a[3]
            if t["p1"][0] >= 0.9: c1 += 1; c1a += a[0] == a[3]
    tok[b] = {"tokens": n, "settle": {k: round(100 * settle[k] / n, 2) for k in (1, 2, 3, 4)}, "loop1_eq_final": round(100 * a1 / n, 2),
              "conf09_loop1": round(100 * c1 / n, 2), "conf09_agree": round(100 * c1a / max(c1, 1), 2)}
out["tokens"] = tok
out["timing"] = json.load(open(f"{RES}/run021_timing/summary.json"))
out["late"] = json.load(open(f"{RES}/run022_prof_ideas/late_entry_diag.json"))
out["risk"] = json.load(open(f"{RES}/run022_prof_ideas/risk_head.json"))
tj = json.load(open(f"{RES}/run018_translator_small/translator_tiny_train.json"))
out["tiny_train_val"] = [(v["step"], v["kl_deep"]) for v in tj["history"]["val"]] if "history" in tj else None
out["kl"] = {"v5": 0.0739, "v6b": 0.0738, "v6": 0.0741, "v7": 0.0741, "r64": 0.0763, "noh": 0.0766, "tiny": 0.0783, "kv": 0.0770,
             "copy_forward": 0.3429, "exact_floor": 0.008}
json.dump(out, open("06_runs/grading_tools/deck_facts.json", "w"), indent=0)
print({k: len(v) for k, v in out.items() if isinstance(v, dict)})
for k, v in out["test"].items(): print(k, v["n"], v["acc"], v.get("loop_eq"), os.path.basename(os.path.dirname(os.path.dirname(v["src"]))))
