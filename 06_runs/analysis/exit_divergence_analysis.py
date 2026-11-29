import json, os, collections
R = os.path.expanduser("~/mnt/Project/06_runs/results")
def feats(run, n):
    p = f"{R}/{run}/features/{n}.jsonl"
    return {json.loads(l)["id"]: json.loads(l) for l in open(p) if l.strip()} if os.path.exists(p) else None
def correct(run, n):
    b = n.split("__")[0].split("@")[0]
    for sub in ("graded", "generations"):
        p = f"{R}/{run}/{sub}/{n}.jsonl"
        if os.path.exists(p) and (sub == "graded" or b == "gsm8k"):
            out = {}
            for l in open(p):
                if not l.strip(): continue
                r = json.loads(l)
                if r["id"] == "HumanEval/32": continue
                v = r["pass_plus"] if "pass_plus" in r else r.get("correct")
                out[r["id"]] = v in (True, "True")
            return out
CFG = {
 "gsm8k": [("run008_kv_diagnosis","gsm8k__full_conf0.9","copyfwd"),("run008_kv_diagnosis","gsm8k__full_conf0.9_oraclekv","oracle"),
           ("run013_translator_v3","gsm8k__full_conf0.9_tr3_r256e","v3"),("run014_v3sweep_translator_v4","gsm8k__full_conf0.9_tr4_r256e","v4"),
           ("run013_translator_v3","gsm8k__full_conf0.9first0.995_tr3_r256e","v3_strict")],
 "humaneval@instruct": [("run009_ee_sweep","humaneval@instruct__full_conf0.9","copyfwd"),("run009_ee_sweep","humaneval@instruct__full_conf0.9_oraclekv","oracle"),
           ("run013_translator_v3","humaneval@instruct__full_conf0.9_tr3_r256e","v3"),("run014_v3sweep_translator_v4","humaneval@instruct__full_conf0.9_tr4_r256e","v4"),
           ("run014_v3sweep_translator_v4","humaneval@instruct__full_conf0.9first0.995_tr3_r256e","v3_strict")],
 "mbpp": [("run008_kv_diagnosis","mbpp__full_conf0.9","copyfwd"),("run008_kv_diagnosis","mbpp__full_conf0.9_oraclekv","oracle"),
           ("run013_translator_v3","mbpp__full_conf0.9_tr3_r256e","v3"),("run014_v3sweep_translator_v4","mbpp__full_conf0.9_tr4_r256e","v4"),
           ("run014_v3sweep_translator_v4","mbpp__full_conf0.9first0.995_tr3_r256e","v3_strict")],
 "math500": [("run009_ee_sweep","math500__full_conf0.9","copyfwd"),("run009_ee_sweep","math500__full_conf0.9_oraclekv","oracle"),
           ("run013_translator_v3","math500__full_conf0.9_tr3_r256e","v3"),("run014_v3sweep_translator_v4","math500__full_conf0.9_tr4_r256e","v4"),
           ("run014_v3sweep_translator_v4","math500__full_conf0.9first0.995_tr3_r256e","v3_strict"),
           ("run014_v3sweep_translator_v4","math500__full_conf0.9first0.995_tr4_r256e","v4_strict")],
}
res = {}
for b, cfgs in CFG.items():
    print("=" * 30, b)
    F, C = {}, {}
    for run, n, lab in cfgs:
        F[lab], C[lab] = feats(run, n), correct(run, n)
        f = F[lab]
        h = collections.Counter(); prem = collections.Counter(); prem_n = collections.Counter(); nolog = 0
        for d in f.values():
            for e, lg in zip(d["exits"], d["log"]):
                h[e] += 1
                if e < 4:
                    a = lg["arg"]
                    if len(a) < 4 or lg["p1"][3] == 0: nolog += 1; continue
                    prem_n[e] += 1; prem[e] += a[e-1] != a[3]
        tot = sum(h.values())
        acc = 100*sum(C[lab].values())/len(C[lab])
        print(f"{lab:10s} acc {acc:5.1f} | exit share L1..L4 " + " ".join(f"{100*h[k]/tot:4.1f}" for k in (1,2,3,4)) +
              f" | early-exit token != own loop-4 argmax: " + " ".join(f"L{k} {100*prem[k]/max(1,prem_n[k]):4.1f}%" for k in (1,2,3)) + (f" (no loop4 log {nolog})" if nolog else ""))
    # item flips + first divergence vs oracle
    O = F["oracle"]
    for lab in [l for _,_,l in cfgs if l not in ("oracle",)]:
        A = F[lab]; ids = sorted(set(O) & set(A) & set(C[lab]) & set(C["oracle"]))
        lost = [i for i in ids if C["oracle"][i] and not C[lab][i]]; won = [i for i in ids if C[lab][i] and not C["oracle"][i]]
        divloop = collections.Counter(); div = collections.Counter(); ident = 0; pos = []; loss_div = collections.Counter()
        for i in ids:
            eo = [lg["arg"][e-1] for e, lg in zip(O[i]["exits"], O[i]["log"])]
            ea = [lg["arg"][e-1] for e, lg in zip(A[i]["exits"], A[i]["log"])]
            t = next((k for k in range(min(len(eo), len(ea))) if eo[k] != ea[k]), None)
            if t is None: ident += 1; continue
            pos.append(t)
            la, lo = A[i]["exits"][t], O[i]["exits"][t]
            prefix = A[i]["exits"][:t]; l1 = sum(e == 1 for e in prefix)/max(1, len(prefix))
            # at divergence: did this run stop earlier than oracle, same loop, or later?
            divloop[la] += 1
            kind = "earlier" if la < lo else ("same" if la == lo else "later")
            div[kind] += 1
            if i in lost: loss_div[kind] += 1
        print(f"  {lab:10s} vs oracle: lost {len(lost)}, won {len(won)} | identical outputs {ident}/{len(ids)} | "
              f"first-divergence stop: {dict(div)} (lost items: {dict(loss_div)}) | stop loop at divergence {dict(sorted(divloop.items()))} | median diverge token {sorted(pos)[len(pos)//2] if pos else '-'}")
