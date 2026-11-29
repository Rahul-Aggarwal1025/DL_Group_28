# ===== Run 008 (HPC resume): how much early-exit damage comes from memory (KV) vs the stop decision =====
# Same plan as the laptop run, split into parts that run as parallel Slurm jobs. Finished configs are skipped,
# a half-done config resumes from where it stopped.
import sys
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
from ouro_utils import load_ouro
from early_exit import run_ee_plan, build_token_types, Always, Confidence
from hpc_utils import JobInfo

RUN_ID = "run008_kv_diagnosis"
OUT = PROJECT / "06_runs" / "results"
ORACLE = {"oracle_kv": True}
PARTS = {
    "A": [("mbpp", Confidence(0.9), "full", ORACLE), ("mbpp", Confidence(0.9), "full")],
    "B": [("gsm8k", Confidence(0.9), "shared", ORACLE), ("gsm8k", Always(4), "full")],
    "C": [("gsm8k", Confidence(0.5), "full", ORACLE)],
    "done_on_laptop": [("gsm8k", Confidence(0.9), "full", ORACLE), ("gsm8k", Confidence(0.9), "full")],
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
