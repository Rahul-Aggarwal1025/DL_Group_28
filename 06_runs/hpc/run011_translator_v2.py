# ===== Run 011 (HPC): note translator v2 + the "never stop at loop 1" operating point =====
# Run 010 (v1): the translator beats copy-forward everywhere but stays below fixed 2 loops on HumanEval+, GSM8K, MATH-500.
# v2 changes, each separately testable in the eval:
#   (1) loss weighted by what later tokens actually READ (key error by query energy per RoPE pair, value error by
#       o_proj column energy) instead of plain MSE;  (2) rank 256 (v1: 128), 6 epochs (v1: 4);
#   (3) operating point conf0.9min2: confidence rule that may stop from loop 2 on, never at loop 1 (Ouro's gate is
#       lossless largely because it never stops at loop 1). Target: beat the fixed-loop line (2 loops / 3 loops).
# Parts, run in order (chain with --dependency=afterok):  train -> eval.  Resumable.
# Reuses Run 010's training data (Ouro's own 4-loop generations on held-out training prompts; no test items).
import json, sys
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
import torch
from ouro_utils import load_ouro
from hpc_utils import JobInfo

RUN_ID = "run011_translator_v2"
OUT = PROJECT / "06_runs" / "results"
RUN_DIR = OUT / RUN_ID
GEN_F = OUT / "run010_note_translator" / "train_data" / "gen_4loop.jsonl"
V1_CKPT = PROJECT / "09_checkpoints" / "run010_note_translator" / "translator_r128.pt"
RANK = 256
V2_CKPT = PROJECT / "09_checkpoints" / RUN_ID / f"translator_v2_r{RANK}w.pt"

part = sys.argv[1]
RUN_DIR.mkdir(parents=True, exist_ok=True); V2_CKPT.parent.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
tok, model = load_ouro("Ouro-1.4B")
for p in model.parameters(): p.requires_grad_(False)
logf = open(RUN_DIR / f"progress_{part}.log", "a", encoding="utf-8")
def log(m):
    print(m, flush=True); logf.write(m + "\n"); logf.flush()

if part == "train":
    from kv_translator import train_translator
    assert GEN_F.exists(), f"missing Run 010 training data: {GEN_F}"
    cfg = dict(rank=RANK, epochs=6, seqs_per_step=8, tokens_per_step=1024, lr=1e-3, val_frac=0.05, seed=0,
               eval_every=300, loss="weighted", n_weight_batches=24)
    job = JobInfo(RUN_DIR, part, ["train translator v2", cfg])
    try:
        tr, hist = train_translator(model, tok, GEN_F, V2_CKPT, log=log, **cfg)
        (RUN_DIR / f"translator_v2_r{RANK}w_train.json").write_text(json.dumps(
            {"config": cfg, "ckpt": str(V2_CKPT.relative_to(PROJECT)), "history": hist}, indent=1))
        job.finish("done", final_val=hist["val"][-1])
    except BaseException as e:
        job.finish("failed", error=repr(e)); raise

elif part == "eval":
    from kv_translator import load_translator
    from early_exit import run_ee_plan, build_token_types, Confidence
    v2, _ = load_translator(V2_CKPT, device=model.device)
    v1, _ = load_translator(V1_CKPT, device=model.device)
    T2, T1 = {"translator": v2}, {"translator": v1}
    c9, c9m2, c7m2 = Confidence(0.9), Confidence(0.9, min_loops=2), Confidence(0.7, min_loops=2)
    plan = [  # most informative first; fixed-loop baselines (always2/3/4) already exist from Run 009
        ("gsm8k", c9m2, "full"),                  # min-2 operating point, copy-forward memory
        ("gsm8k", c9m2, "full", T2),              # ... + translator v2
        ("gsm8k", c9, "full", T2),                # v2 vs v1 at the Run 010 operating point (v1: 71.0)
        ("humaneval@instruct", c9m2, "full", T2),
        ("mbpp", c9m2, "full", T2),
        ("math500", c9m2, "full", T2),
        ("humaneval@instruct", c9, "full", T2),   # v1: 48.5 plus
        ("math500", c9, "full", T2),              # v1: 42.0
        ("gsm8k", c9m2, "full", T1),              # min-2 with v1 (isolates the v2 gain at min-2)
        ("gsm8k", c7m2, "full", T2),              # cheaper min-2 point
        ("humaneval@instruct", c9m2, "full"),     # min-2 copy-forward on code
        ("mbpp", c9, "full", T2),                 # v1: 54.0 plus (= ceiling)
    ]
    desc = [(p[0], p[1].name, p[2], p[3]["translator"].name if len(p) > 3 else "copy-forward") for p in plan]
    job = JobInfo(RUN_DIR, part, desc)
    try:
        tt = build_token_types(tok, model.config.vocab_size)
        s = run_ee_plan(RUN_ID, model, tok, plan, OUT, limit=None, max_batch=16, token_types=tt)
        job.finish("done", summary_keys=sorted(s))
    except BaseException as e:
        job.finish("failed", error=repr(e)); raise
else:
    raise SystemExit(f"unknown part {part}")
print("ALL DONE")
