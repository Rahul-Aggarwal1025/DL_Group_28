# ===== Run 010 eval, finished on the LAPTOP (HPC compute nodes lost /home on 2026-11-05, see hpc_context.md 7b) =====
# Same configs and output folder as the HPC eval part; finished configs are skipped, half-done ones resume.
# Order = most informative first. Stop any time (Kernel -> Interrupt); re-run to resume.
# If the GPU driver crashes: restart the kernel and run the same cell again.
# Needs the trained translator: 09_checkpoints/run010_note_translator/translator_r128.pt (download from the HPC login node).
import sys, json
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "03_src"))
import torch
from ouro_utils import load_ouro
from kv_translator import load_translator
from early_exit import run_ee_plan, build_token_types, Confidence, OuroGate
from hpc_utils import JobInfo

RUN_ID = "run010_note_translator"
OUT = PROJECT / "06_runs" / "results"
CKPT = PROJECT / "09_checkpoints" / RUN_ID / "translator_r128.pt"
assert CKPT.exists(), f"translator checkpoint missing: {CKPT}"

tok, model = load_ouro("Ouro-1.4B")
tr, extra = load_translator(CKPT, device=model.device)
print("translator", tr, "| trained steps", extra.get("steps"))
T = {"translator": tr}
plan = [("humaneval@instruct", Confidence(0.9), "full", T),
        ("math500", Confidence(0.9), "full", T),
        ("gsm8k", OuroGate(0.5), "full", T),
        ("mbpp", Confidence(0.7), "full", T),
        ("gsm8k", Confidence(0.5), "full", T)]
job = JobInfo(OUT / RUN_ID, "eval_laptop", [(p[0], p[1].name, p[2], tr.name) for p in plan])
try:
    tt = build_token_types(tok, model.config.vocab_size)
    s = run_ee_plan(RUN_ID, model, tok, plan, OUT, limit=None, max_batch=16, token_types=tt)
    job.finish("done", summary_keys=sorted(s))
except BaseException as e:
    job.finish("failed", error=repr(e)); raise
print("ALL DONE")
