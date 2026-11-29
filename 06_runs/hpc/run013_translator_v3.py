# ===== Run 013 (HPC): translator v3 (trained end to end) + two-threshold rule + contrast emission =====
# Runs 010/011: translators trained to REPRODUCE the true deeper-loop K/V beat copy-forward but v2's lower
# reconstruction error bought no accuracy. v3 fine-tunes v2 on the real objective: with Ouro frozen, run the actual
# early-exit computation (teacher-forced) and make every token's exit-loop prediction match the full-depth one.
# Also new (no training): Confidence(0.9, tau1=..) = stricter threshold for loop-1 exits only; contrast=0.3 =
# LoopCD-style emission z_k + 0.3 (z_k - z_1) (Liu et al. 2026) at the exit loop.
# Parts: train -> eval (chain with --dependency=afterok). Train on a 2g.48gb slice (backprop through 3 loops).
import json, sys
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
import torch
from ouro_utils import load_ouro
from hpc_utils import JobInfo
from early_exit import Confidence, Always

RUN_ID = "run013_translator_v3"
OUT = PROJECT / "06_runs" / "results"
RUN_DIR = OUT / RUN_ID
GEN_F = OUT / "run010_note_translator" / "train_data" / "gen_4loop.jsonl"
V2_CKPT = PROJECT / "09_checkpoints" / "run011_translator_v2" / "translator_v2_r256w.pt"
V3_NAME = "tr3_r256e"
V3_CKPT = PROJECT / "09_checkpoints" / RUN_ID / "translator_v3_r256e.pt"

part = sys.argv[1]
RUN_DIR.mkdir(parents=True, exist_ok=True); V3_CKPT.parent.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
tok, model = load_ouro("Ouro-1.4B")
for p in model.parameters(): p.requires_grad_(False)
logf = open(RUN_DIR / f"progress_{part}.log", "a", encoding="utf-8")
def log(m):
    print(m, flush=True); logf.write(m + "\n"); logf.flush()

if part == "train":
    from kv_translator import train_translator_e2e
    assert GEN_F.exists() and V2_CKPT.exists(), "needs Run 010 training data and the Run 011 v2 checkpoint"
    cfg = dict(epochs=2, seqs_per_step=4, max_tokens=1600, lr=1e-4, val_frac=0.05, seed=0, eval_every=150)
    rules = [Confidence(0.9), Confidence(0.9), Confidence(0.9), Confidence(0.7)]      # 75% conf0.9, 25% conf0.7
    job = JobInfo(RUN_DIR, part, ["train translator v3 end to end", cfg, [r.name for r in rules]])
    try:
        tr, hist = train_translator_e2e(model, tok, GEN_F, V2_CKPT, V3_CKPT, V3_NAME, rules, log=log, **cfg)
        (RUN_DIR / "translator_v3_train.json").write_text(json.dumps(
            {"config": cfg, "rules": [r.name for r in rules], "ckpt": str(V3_CKPT.relative_to(PROJECT)), "history": hist}, indent=1))
        job.finish("done", val_copy_forward=hist["val_copy_forward"], val_init=hist["val"][0], val_final=hist["val"][-1],
                   best=hist["best"])
    except BaseException as e:
        job.finish("failed", error=repr(e)); raise

elif part == "eval":
    from kv_translator import load_translator
    from early_exit import run_ee_plan, build_token_types
    v3, _ = load_translator(V3_CKPT, device=model.device)
    T3, CD = {"translator": v3}, {"contrast": 0.3}
    c9, c9m2 = Confidence(0.9), Confidence(0.9, min_loops=2)
    c9f98, c9f995 = Confidence(0.9, tau1=0.98), Confidence(0.9, tau1=0.995)
    plan = [  # most informative first. References: Run 009 (fixed loops, copy-forward, oracle), 010 (v1), 011 (v2, min2)
        ("gsm8k", c9, "full", T3),                       # v1 71.0, v2 72.3, copy-fwd 65.3, oracle 82.3, fixed-2 75.7
        ("humaneval@instruct", c9, "full", T3),          # v1 48.5, copy-fwd 31.9, oracle 61.4, fixed-2 57.7
        ("gsm8k", c9f98, "full", T3),                    # two-threshold rule + v3
        ("gsm8k", c9f98, "full"),                        # ... copy-forward control
        ("math500", c9, "full", T3),                     # v1 42, v2 44, oracle 57, fixed-2 54
        ("mbpp", c9, "full", T3),                        # v1 54.0, v2 56.0, oracle 54.0, fixed-2 58.0
        ("humaneval@instruct", c9f98, "full", T3),
        ("gsm8k", c9m2, "full", CD),                     # contrast emission on the min-2 point (83.0 without)
        ("gsm8k", Always(4), "full", CD),                # same trick for the fixed-depth baseline (86.3 without)
        ("humaneval@instruct", c9m2, "full", CD),        # 63.2 without
        ("humaneval@instruct", Always(4), "full", CD),   # 62.6 without
        ("gsm8k", c9f995, "full", T3),
    ]
    desc = [(p[0], p[1].name, p[2], {k: getattr(v, "name", v) for k, v in (p[3] if len(p) > 3 else {}).items()}) for p in plan]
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
