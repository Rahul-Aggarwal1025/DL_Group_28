# ===== Run 014 (HPC): v3 sweep (no training) + translator v4 =====
# Run 013: v3 (end-to-end trained) matches fixed-2 on GSM8K/HE+ with fewer loops; the strict loop-1 rule
# (conf0.9first0.995) + v3 beats fixed-2 on GSM8K at equal loops; MATH-500 still loses. v3's best checkpoint was its
# last step (still improving) and it never saw MATH-style text. Parts (chain with submit_run014.sh):
#   sweep  : v3 + strict loop-1 rule on HE+/MBPP+/MATH, more strictness levels on GSM8K, and 1-loop baselines on all four
#            (exact equal-compute baseline from this engine)
#   gen    : normal 4-loop Ouro on 800 MATH *train* problems (no MATH-500 overlap) -> training text
#   train  : v4 = v3 fine-tuned 3 more epochs on GSM8K-train + MBPP + MATH-train text, rules incl. the strict loop-1 rule;
#            resumable (re-submit the same part after a timeout / kill)
#   eval4  : v4 at conf0.9 and conf0.9first0.995 on all four benchmarks
import json, sys
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
import torch
from ouro_utils import load_ouro
from hpc_utils import JobInfo
from early_exit import Confidence, Always

RUN_ID = "run014_v3sweep_translator_v4"
OUT = PROJECT / "06_runs" / "results"
RUN_DIR = OUT / RUN_ID
GEN_OLD = OUT / "run010_note_translator" / "train_data" / "gen_4loop.jsonl"
MATH_PROMPTS = PROJECT / "04_data" / "processed" / "translator" / "translator_train_math.jsonl"
GEN_MATH = RUN_DIR / "train_data" / "gen_4loop_math.jsonl"
V3_CKPT = PROJECT / "09_checkpoints" / "run013_translator_v3" / "translator_v3_r256e.pt"
V4_NAME = "tr4_r256e"
V4_CKPT = PROJECT / "09_checkpoints" / RUN_ID / "translator_v4_r256e.pt"

part = sys.argv[1]
RUN_DIR.mkdir(parents=True, exist_ok=True); V4_CKPT.parent.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
tok, model = load_ouro("Ouro-1.4B")
for p in model.parameters(): p.requires_grad_(False)
logf = open(RUN_DIR / f"progress_{part}.log", "a", encoding="utf-8")
def log(m):
    print(m, flush=True); logf.write(m + "\n"); logf.flush()

c9, c9f99, c9f995, c9f999 = Confidence(0.9), Confidence(0.9, tau1=0.99), Confidence(0.9, tau1=0.995), Confidence(0.9, tau1=0.999)

def run_plan(plan):
    from early_exit import run_ee_plan, build_token_types
    desc = [(p[0], p[1].name, p[2], {k: getattr(v, "name", v) for k, v in (p[3] if len(p) > 3 else {}).items()}) for p in plan]
    job = JobInfo(RUN_DIR, part, desc)
    try:
        tt = build_token_types(tok, model.config.vocab_size)
        s = run_ee_plan(RUN_ID, model, tok, plan, OUT, limit=None, max_batch=16, token_types=tt)
        job.finish("done", summary_keys=sorted(s))
    except BaseException as e:
        job.finish("failed", error=repr(e)); raise

if part == "sweep":
    from kv_translator import load_translator
    T3 = {"translator": load_translator(V3_CKPT, device=model.device)[0]}
    run_plan([  # most informative first. Run 013: GSM8K f995+v3 81.0@1.99 (fixed-2 75.7); conf0.9+v3 HE+ 56.4, MATH 40, MBPP+ 54
        ("math500", c9f995, "full", T3), ("humaneval@instruct", c9f995, "full", T3), ("mbpp", c9f995, "full", T3),
        ("gsm8k", Always(1), "full"), ("humaneval@instruct", Always(1), "full"), ("math500", Always(1), "full"), ("mbpp", Always(1), "full"),
        ("gsm8k", c9f99, "full", T3), ("gsm8k", c9f999, "full", T3), ("math500", c9f99, "full", T3), ("humaneval@instruct", c9f999, "full", T3),
    ])

elif part == "gen":
    from kv_translator import generate_train_data
    job = JobInfo(RUN_DIR, part, ["generate 4-loop MATH-train training text", MATH_PROMPTS.name])
    try:
        rows = [json.loads(l) for l in open(MATH_PROMPTS, encoding="utf-8")]
        generate_train_data(model, tok, rows, GEN_MATH, max_batch=16, log=log)
        job.finish("done", n_rows=sum(1 for _ in open(GEN_MATH, encoding="utf-8")))
    except BaseException as e:
        job.finish("failed", error=repr(e)); raise

elif part == "train":
    from kv_translator import train_translator_e2e
    assert GEN_OLD.exists() and GEN_MATH.exists() and V3_CKPT.exists(), "needs Run 010 data, the gen part, and the v3 checkpoint"
    cfg = dict(epochs=3, seqs_per_step=4, max_tokens=1600, lr=1e-4, val_frac=0.05, seed=0, eval_every=200, ckpt_every=200)
    rules = [c9, c9, c9f99, c9f995, Confidence(0.7)]          # rules[0] = validation rule (same as v3's, comparable)
    job = JobInfo(RUN_DIR, part, ["train translator v4 end to end (init v3)", cfg, [r.name for r in rules]])
    try:
        tr, hist = train_translator_e2e(model, tok, [GEN_OLD, GEN_MATH], V3_CKPT, V4_CKPT, V4_NAME, rules, log=log, **cfg)
        (RUN_DIR / "translator_v4_train.json").write_text(json.dumps(
            {"config": cfg, "rules": [r.name for r in rules], "ckpt": str(V4_CKPT.relative_to(PROJECT)), "history": hist}, indent=1))
        job.finish("done", val_copy_forward=hist["val_copy_forward"], val_init=hist["val"][0], val_final=hist["val"][-1],
                   best=hist["best"])
    except BaseException as e:
        job.finish("failed", error=repr(e)); raise

elif part == "eval4":
    from kv_translator import load_translator
    T4 = {"translator": load_translator(V4_CKPT, device=model.device)[0]}
    run_plan([(b, r, "full", T4) for r in (c9f995, c9) for b in ("gsm8k", "math500", "humaneval@instruct", "mbpp")])
else:
    raise SystemExit(f"unknown part {part}")
print("ALL DONE")
