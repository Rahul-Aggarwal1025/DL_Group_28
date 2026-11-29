# ===== Run 010 (HPC): the note translator =====
# Run 008: at conf0.9 most early-exit damage comes from the memory (K/V) early-stopped tokens leave for later tokens.
# The translator predicts, for each skipped loop, the K/V the token would have written (Ouro stays frozen).
# Three parts, run in order (submit with --dependency, see hpc_context.md / chat):
#   gen   : normal 4-loop Ouro on held-out TRAINING prompts (GSM8K train 2000 + MBPP tasks not in MBPP+ 596) -> token ids
#   train : teacher-forced 4-loop forwards give the true per-loop K/V; train the translator (relative-to-copy-forward MSE)
#   eval  : early exit with the translator on the test benchmarks (compare: copy-forward = lower bar, oracle KV = ceiling)
import json, sys
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
import torch
from ouro_utils import load_ouro
from hpc_utils import JobInfo

RUN_ID = "run010_note_translator"
OUT = PROJECT / "06_runs" / "results"
RUN_DIR = OUT / RUN_ID
TRAIN_PROMPTS = PROJECT / "04_data" / "processed" / "translator" / "translator_train_prompts.jsonl"
GEN_F = RUN_DIR / "train_data" / "gen_4loop.jsonl"
RANK = 128
CKPT = PROJECT / "09_checkpoints" / RUN_ID / f"translator_r{RANK}.pt"     # ~380 MB, kept out of the results folder

part = sys.argv[1]
RUN_DIR.mkdir(parents=True, exist_ok=True); CKPT.parent.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
tok, model = load_ouro("Ouro-1.4B")
for p in model.parameters(): p.requires_grad_(False)
logf = open(RUN_DIR / f"progress_{part}.log", "a", encoding="utf-8")
def log(m):
    print(m, flush=True); logf.write(m + "\n"); logf.flush()

if part == "gen":
    from kv_translator import generate_train_data
    job = JobInfo(RUN_DIR, part, ["generate 4-loop training data", str(TRAIN_PROMPTS.name)])
    try:
        rows = [json.loads(l) for l in open(TRAIN_PROMPTS, encoding="utf-8")]
        generate_train_data(model, tok, rows, GEN_F, max_batch=16, log=log)
        job.finish("done", n_rows=sum(1 for _ in open(GEN_F, encoding="utf-8")))
    except BaseException as e:
        job.finish("failed", error=repr(e)); raise

elif part == "train":
    from kv_translator import train_translator
    cfg = dict(rank=RANK, epochs=4, seqs_per_step=8, tokens_per_step=1024, lr=1e-3, val_frac=0.05, seed=0, eval_every=200)
    job = JobInfo(RUN_DIR, part, ["train translator", cfg])
    try:
        tr, hist = train_translator(model, tok, GEN_F, CKPT, log=log, **cfg)
        (RUN_DIR / f"translator_r{RANK}_train.json").write_text(json.dumps({"config": cfg, "ckpt": str(CKPT.relative_to(PROJECT)),
                                                                          "history": hist}, indent=1))
        job.finish("done", final_val=hist["val"][-1])
    except BaseException as e:
        job.finish("failed", error=repr(e)); raise

elif part == "eval":
    from kv_translator import load_translator
    from early_exit import run_ee_plan, build_token_types, Confidence, OuroGate
    tr, extra = load_translator(CKPT, device=model.device)
    T = {"translator": tr}
    plan = [("gsm8k", Confidence(0.9), "full", T), ("mbpp", Confidence(0.9), "full", T),
            ("gsm8k", Confidence(0.7), "full", T), ("gsm8k", OuroGate(0.5), "full", T), ("gsm8k", Confidence(0.5), "full", T),
            ("humaneval@instruct", Confidence(0.9), "full", T), ("math500", Confidence(0.9), "full", T),
            ("mbpp", Confidence(0.7), "full", T)]
    job = JobInfo(RUN_DIR, part, [(p[0], p[1].name, p[2], tr.name) for p in plan])
    try:
        tt = build_token_types(tok, model.config.vocab_size)
        s = run_ee_plan(RUN_ID, model, tok, plan, OUT, limit=None, max_batch=16, token_types=tt)
        job.finish("done", summary_keys=sorted(s))
    except BaseException as e:
        job.finish("failed", error=repr(e)); raise
else:
    raise SystemExit(f"unknown part {part}")
print("ALL DONE")
