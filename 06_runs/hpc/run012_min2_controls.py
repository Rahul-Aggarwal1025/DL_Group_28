# ===== Run 012 (HPC): copy-forward controls for the "never stop at loop 1" operating point =====
# Run 011 ran conf0.9min2 with plain (copy-forward) per-loop memory only on GSM8K and HumanEval+; on MATH-500 and
# MBPP+ it ran only with translator v2. The translator was neutral/harmful at min2 elsewhere, so these two runs give
# the clean claim (min-2 rule + per-loop memory, no translator) on all four benchmarks. ~15 min on a 1g.24gb slice.
import sys
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
from ouro_utils import load_ouro
from early_exit import run_ee_plan, build_token_types, Confidence
from hpc_utils import JobInfo

RUN_ID = "run012_min2_controls"
OUT = PROJECT / "06_runs" / "results"
PARTS = {"A": [("math500", Confidence(0.9, min_loops=2), "full"), ("mbpp", Confidence(0.9, min_loops=2), "full")]}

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
