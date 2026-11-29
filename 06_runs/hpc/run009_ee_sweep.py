# ===== Run 009 (HPC): early-exit sweep with per-loop ("full") memory, oracle vs copy-forward, on all 4 benchmarks =====
# Why: Run 008 showed the early-exit memory (not the stop decision) causes most of the damage at conf0.9 on GSM8K/MBPP.
# This run (1) adds same-engine fixed-loop baselines (always2/3/4) so comparisons are fair (engine always4 = 86.3 vs
# HF generate 88.3 on GSM8K), (2) sweeps stop rules (conf 0.5/0.7/0.9, Ouro gate 0.5) with oracle and copy-forward
# memory, (3) extends the diagnosis to HumanEval+ (instruct prompt) and MATH-500.
# oracle_kv = upper bound for the note translator (no compute saving); plain "full" = current copy-forward memory.
# Each part is its own Slurm job; finished configs are skipped and half-done ones resume. Features are saved
# (per-token per-loop logs) as judge-training data.
import sys
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
from ouro_utils import load_ouro
from early_exit import run_ee_plan, build_token_types, Always, Confidence, OuroGate
from hpc_utils import JobInfo

RUN_ID = "run009_ee_sweep"
OUT = PROJECT / "06_runs" / "results"
O = {"oracle_kv": True}
def both(bench, rule):            # oracle memory + copy-forward memory for one rule
    return [(bench, rule, "full", O), (bench, rule, "full")]

PARTS = {
    "A": [("gsm8k", Always(2), "full"), ("gsm8k", Always(3), "full")]
         + both("gsm8k", Confidence(0.7)) + both("gsm8k", OuroGate(0.5)) + [("gsm8k", Confidence(0.5), "full")],
    "B": [("mbpp", Always(2), "full"), ("mbpp", Always(4), "full")]
         + both("mbpp", Confidence(0.7)) + both("mbpp", Confidence(0.5)) + both("mbpp", OuroGate(0.5)),
    "C": [("humaneval@instruct", Always(2), "full"), ("humaneval@instruct", Always(4), "full")]
         + both("humaneval@instruct", Confidence(0.9)) + both("humaneval@instruct", OuroGate(0.5)),
    "D": [("math500", Always(2), "full"), ("math500", Always(4), "full")] + both("math500", Confidence(0.9)),
}

part = sys.argv[1]
plan = PARTS[part]
(OUT / RUN_ID).mkdir(parents=True, exist_ok=True)
tok, model = load_ouro("Ouro-1.4B")
job = JobInfo(OUT / RUN_ID, part, [(p[0], p[1].name) + tuple(p[2:]) for p in plan])
try:
    tt = build_token_types(tok, model.config.vocab_size)
    s = run_ee_plan(RUN_ID, model, tok, plan, OUT, limit=None, max_batch=16, token_types=tt)
    job.finish("done", summary_keys=sorted(s))
except BaseException as e:
    job.finish("failed", error=repr(e)); raise
print("ALL DONE")
