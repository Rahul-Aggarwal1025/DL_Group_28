# ===== Run 015 (HPC): translator v5 = more + balanced + on-policy training text, mostly the strict loop-1 rule =====
# Why (C088/C089): v4's MATH text fixed MATH (in-domain data is the lever); stop decisions are already ~perfect, the loss is the
# skipped-loop memory read by hard tokens; code has no HumanEval-like training data. Tuning is now done on DEV sets only
# (04_data/processed/dev); the test subsets are not touched in this run. Parts (chain with submit_run015.sh):
#   smoke    : ~5 min on the real model - every new code path with tiny limits (gen, HumanEval-style prompts, on-policy gen,
#              2 training steps, dev-set eval). The rest of the chain only runs if this passes.
#   gen      : normal 4-loop Ouro text for 600 new GSM8K-train, 800 new MATH-train and 2000 KodCode code prompts
#              (1000 MBPP-style + 1000 HumanEval-style; built on the login node by make_code_train_prompts.py)
#   onpolicy : ON-POLICY text: the early-exit system itself (v4 + strict loop-1 rule) on 200 GSM8K + 200 MATH + 200 code prompts
#   train    : v5 = v4 fine-tuned on all text (old 2596 GSM8K/MBPP + 800 MATH + the new files); rules mostly the strict rule;
#              resumable (re-submit the same part)
#   deveval  : v5 vs v4 (strict rule and conf0.9) + fixed 2 loops on the three dev sets
import json, sys, shutil
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
import torch
from ouro_utils import load_ouro
from hpc_utils import JobInfo
from early_exit import Confidence, Always

RUN_ID = "run015_translator_v5"
OUT = PROJECT / "06_runs" / "results"
RUN_DIR = OUT / RUN_ID
TD = RUN_DIR / "train_data"
TP = PROJECT / "04_data" / "processed" / "translator"
PROMPTS = {"gsm8k2": TP / "translator_train_gsm8k_extra.jsonl", "math2": TP / "translator_train_math_extra.jsonl",
           "code": TP / "translator_train_code.jsonl", "op_mathgsm": TP / "translator_onpolicy_prompts.jsonl",
           "op_code": TP / "translator_onpolicy_code.jsonl"}
GEN_OLD = OUT / "run010_note_translator" / "train_data" / "gen_4loop.jsonl"                     # 2000 GSM8K + 596 MBPP
GEN_MATH = OUT / "run014_v3sweep_translator_v4" / "train_data" / "gen_4loop_math.jsonl"         # 800 MATH (v4)
GEN_NEW = {"gsm8k2": TD / "gen_4loop_gsm8k2.jsonl", "math2": TD / "gen_4loop_math2.jsonl", "code": TD / "gen_4loop_code.jsonl"}
GEN_OP = TD / "gen_onpolicy.jsonl"
V4_CKPT = PROJECT / "09_checkpoints" / "run014_v3sweep_translator_v4" / "translator_v4_r256e.pt"
V5_NAME = "tr5_r256e"
V5_CKPT = PROJECT / "09_checkpoints" / RUN_ID / "translator_v5_r256e.pt"
DEV = ("gsm8k-dev", "math500-dev", "mbpp-dev")

part = sys.argv[1]
RUN_DIR.mkdir(parents=True, exist_ok=True); TD.mkdir(parents=True, exist_ok=True); V5_CKPT.parent.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
tok, model = load_ouro("Ouro-1.4B")
for p in model.parameters(): p.requires_grad_(False)
logf = open(RUN_DIR / f"progress_{part}.log", "a", encoding="utf-8")
def log(m):
    print(m, flush=True); logf.write(m + "\n"); logf.flush()
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

c9, c9f99, c9f995 = Confidence(0.9), Confidence(0.9, tau1=0.99), Confidence(0.9, tau1=0.995)

def run_plan(plan, run_id=RUN_ID, out_root=OUT, limit=None):
    from early_exit import run_ee_plan, build_token_types
    tt = build_token_types(tok, model.config.vocab_size)
    return run_ee_plan(run_id, model, tok, plan, out_root, limit=limit, max_batch=16, token_types=tt)

def guarded(desc, fn):
    job = JobInfo(RUN_DIR, part, desc)
    try:
        extra = fn() or {}
        job.finish("done", **extra)
    except BaseException as e:
        job.finish("failed", error=repr(e)); raise

if part == "smoke":
    import prompts as PR
    from kv_translator import generate_train_data, generate_onpolicy_data, train_translator_e2e, load_translator
    def smoke():
        for b in PR.BENCHES.values(): b["max_new"] = 12
        S = RUN_DIR / "smoke"; shutil.rmtree(S, ignore_errors=True); S.mkdir()
        code = rd(PROMPTS["code"])
        mb = [r for r in code if r["bench"] == "mbpp"][:1]; he = [r for r in code if r["bench"] == "humaneval@instruct"][:1]
        assert mb and he, "code prompt file needs both styles"
        rows = rd(PROMPTS["gsm8k2"])[:2] + rd(PROMPTS["math2"])[:2] + mb + he
        generate_train_data(model, tok, rows, S / "g.jsonl", max_batch=4, log=log)
        g = rd(S / "g.jsonl"); assert len(g) == 6 and all(len(r["gen_ids"]) >= 1 for r in g), g
        heg = [r for r in g if r["bench"] == "humaneval@instruct"][0]
        assert tok.decode(heg["prompt_ids"]).endswith("```python\n"), tok.decode(heg["prompt_ids"])[-80:]
        log(f"S1 ok: 4-loop gen incl. HumanEval-style prompt; sample: {tok.decode(heg['gen_ids'])!r}")
        T4 = load_translator(V4_CKPT, device=model.device)[0]
        op_rows = rd(PROMPTS["op_mathgsm"])[:2] + rd(PROMPTS["op_code"])[:2]
        generate_onpolicy_data(model, tok, op_rows, S / "op.jsonl", c9f995, T4, max_batch=4, log=log)
        op = rd(S / "op.jsonl"); assert len(op) == 4 and all(r["id"].startswith("op/") and len(r["gen_ids"]) >= 1 for r in op), op
        log(f"S2 ok: on-policy gen; avg exits {[r['avg_exit'] for r in op]}")
        tr, h = train_translator_e2e(model, tok, [S / "g.jsonl", S / "op.jsonl"], V4_CKPT, S / "v5s.pt", "tr5s", [c9, c9f995],
                                     epochs=1, max_steps=2, seqs_per_step=2, max_tokens=1600, lr=1e-5, val_frac=0.34,
                                     eval_every=1, ckpt_every=1, log=log)
        assert (S / "v5s.pt").exists() and len(h["val"]) >= 2
        log("S3 ok: 2 training steps on the new file mix (incl. on-policy rows)")
        s = run_plan([("gsm8k-dev", c9f995, "full", {"translator": T4}), ("math500-dev", c9, "full", {"translator": T4}),
                      ("mbpp-dev", Always(2), "full")], run_id="smoke_eval", out_root=S, limit=2)
        need = ["gsm8k-dev__full_conf0.9first0.995_tr4_r256e", "math500-dev__full_conf0.9_tr4_r256e", "mbpp-dev__full_always2"]
        assert all(k in s and s[k]["n"] == 2 for k in need), s
        g1 = rd(S / "smoke_eval" / "generations" / f"{need[0]}.jsonl")
        dev_ids = {r["id"] for r in rd(PROJECT / "04_data/processed/dev/gsm8k_dev_200.jsonl")}
        assert all(r["id"] in dev_ids for r in g1), "dev eval must use the dev file"
        log("S4 ok: dev-set eval (gsm8k-dev / math500-dev / mbpp-dev)")
        log("SMOKE PASSED")
    guarded(["smoke test of all Run 015 code paths"], smoke)

elif part == "gen":
    from kv_translator import generate_train_data
    def gen():
        (TD / "prompts").mkdir(exist_ok=True)
        for p in PROMPTS.values(): shutil.copy(p, TD / "prompts" / p.name)        # comes down with the results
        n = {}
        for k in ("gsm8k2", "math2", "code"):
            generate_train_data(model, tok, rd(PROMPTS[k]), GEN_NEW[k], max_batch=16, log=log)
            n[k] = sum(1 for _ in open(GEN_NEW[k], encoding="utf-8"))
        return {"n_rows": n}
    guarded(["4-loop training text for new GSM8K/MATH/code prompts"], gen)

elif part == "onpolicy":
    from kv_translator import generate_onpolicy_data, load_translator
    def onp():
        T4 = load_translator(V4_CKPT, device=model.device)[0]
        rows = rd(PROMPTS["op_mathgsm"]) + rd(PROMPTS["op_code"])
        generate_onpolicy_data(model, tok, rows, GEN_OP, c9f995, T4, max_batch=16, log=log)
        return {"n_rows": sum(1 for _ in open(GEN_OP, encoding="utf-8"))}
    guarded(["on-policy text (v4 + conf0.9first0.995)"], onp)

elif part == "train":
    from kv_translator import train_translator_e2e
    files = [GEN_OLD, GEN_MATH, GEN_NEW["gsm8k2"], GEN_NEW["math2"], GEN_NEW["code"], GEN_OP]   # first two = v4's files (same val split)
    assert all(f.exists() for f in files) and V4_CKPT.exists(), [str(f) for f in files if not f.exists()]
    cfg = dict(epochs=2, max_steps=3000, seqs_per_step=4, max_tokens=1600, lr=1e-4, val_frac=0.05, seed=0, eval_every=250,
               ckpt_every=250)
    rules = [c9, c9f995, c9f995, c9, c9f995, c9f99]          # rules[0] = validation rule (same as v3/v4); half the steps strict
    def train():
        tr, hist = train_translator_e2e(model, tok, files, V4_CKPT, V5_CKPT, V5_NAME, rules, log=log, **cfg)
        (RUN_DIR / "translator_v5_train.json").write_text(json.dumps(
            {"config": cfg, "rules": [r.name for r in rules], "files": [str(f.relative_to(PROJECT)) for f in files],
             "ckpt": str(V5_CKPT.relative_to(PROJECT)), "history": hist}, indent=1))
        return {"val_copy_forward": hist["val_copy_forward"], "val_init": hist["val"][0], "val_final": hist["val"][-1], "best": hist["best"]}
    guarded(["train translator v5 end to end (init v4)", cfg, [r.name for r in rules]], train)

elif part == "deveval":
    from kv_translator import load_translator
    T4 = {"translator": load_translator(V4_CKPT, device=model.device)[0]}
    T5 = {"translator": load_translator(V5_CKPT, device=model.device)[0]}
    plan = [(b, r, "full", T) for r in (c9f995, c9) for T in (T5, T4) for b in DEV] + [(b, Always(2), "full") for b in DEV]
    guarded([(p[0], p[1].name) for p in plan], lambda: {"summary_keys": sorted(run_plan(plan))})
else:
    raise SystemExit(f"unknown part {part}")
print("ALL DONE")
