# ===== Run 023 (HPC): FULL test benchmarks = the REST of each benchmark (full minus the Run 020 test subsets), no training, no weight writes =====
# Rest sets (04_data/processed/rest, make_rest_sets.py): gsm8k-rest 1019, math500-rest 400, mbpp-rest 128 (MBPP+ minus subset minus dev).
# HumanEval+ needs nothing (the 164-item subset already is the full set). Full result = Run 008-020 subset files + these rest files
# (generation is deterministic; Run 020 always4 reproduced the old files text-for-text).
# Parts (chain with submit_run023.sh, ONE account; priority order):
#   smoke   : every config on 2 items per rest bench (into results/run023_full_benchmark/smoke)
#   tiny    : translator tiny (tr7t_r64nh), rules conf0.9 + conf0.9first0.995                   (main result)
#   always2 / always4 / always1 / always3 : fixed-depth line
#   cf      : copy-forward (no translator), conf0.9                                             (what the translator adds)
#   v5      : translator v5 (tr5_r256e), both rules                                             ("5x cheaper, same acc")
import os, sys, shutil
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
import torch
from ouro_utils import load_ouro
from hpc_utils import JobInfo
from early_exit import Confidence, Always

RUN_ID = "run023_full_benchmark"
OUT = PROJECT / "06_runs" / "results"
RUN_DIR = OUT / RUN_ID
CKP = PROJECT / "09_checkpoints"
TINY = CKP / "run018_translator_small" / "tr7t_r64nh.pt"
V5 = CKP / "run015_translator_v5" / "translator_v5_r256e.pt"
BENCH = ("gsm8k-rest", "math500-rest", "mbpp-rest")

part = sys.argv[1]
RUN_DIR.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
# RUN023_MODEL / RUN023_LIMIT only for the CPU dry run on tiny Ouro (unset on the HPC)
tok, model = load_ouro(os.environ.get("RUN023_MODEL", "Ouro-1.4B"), device="cuda" if torch.cuda.is_available() else "cpu")
LIMIT = int(os.environ["RUN023_LIMIT"]) if os.environ.get("RUN023_LIMIT") else None
for p in model.parameters(): p.requires_grad_(False)
logf = open(RUN_DIR / f"progress_{part}.log", "a", encoding="utf-8")
def log(m):
    print(m, flush=True); logf.write(m + "\n"); logf.flush()

c9, c9f995 = Confidence(0.9), Confidence(0.9, tau1=0.995)
RULES = (c9f995, c9)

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

def tr(path):
    from kv_translator import load_translator
    assert path.exists(), f"missing checkpoint {path}"
    return {"translator": load_translator(path, device=model.device)[0]}

def plans():
    """Lazily built plan per part (translators are loaded only for the part that needs them)."""
    return {
        "tiny": lambda: (lambda T: [(b, r, "full", T) for r in RULES for b in BENCH])(tr(TINY)),
        "always2": lambda: [(b, Always(2), "full") for b in BENCH],
        "always4": lambda: [(b, Always(4), "full") for b in BENCH],
        "cf": lambda: [(b, c9, "full") for b in BENCH],
        "always1": lambda: [(b, Always(1), "full") for b in BENCH],
        "always3": lambda: [(b, Always(3), "full") for b in BENCH],
        "v5": lambda: (lambda T: [(b, r, "full", T) for r in RULES for b in BENCH])(tr(V5)),
    }

FULL_N = {"gsm8k-rest": 1019, "math500-rest": 400, "mbpp-rest": 128}

def check_plan(plan, s, n=None):
    """Every config of the plan finished with n items (n=None -> the full test subset). run_ee_plan skips a failed config
    and goes on, so this makes the job FAIL visibly; resubmitting the same part resumes where it stopped."""
    from early_exit import config_tag
    bad = []
    for p in plan:
        o = p[3] if len(p) > 3 else {}
        k = f"{p[0]}__{config_tag(p[2], p[1], False, o.get('translator'))}"
        if k not in s or s[k]["n"] != (n or FULL_N[p[0]]): bad.append((k, s.get(k, {}).get("n")))
    assert not bad, f"incomplete configs: {bad}"

if part == "smoke":
    def smoke():
        miss = [str(f) for f in (TINY, V5) if not f.exists()]
        assert not miss, f"missing checkpoints: {miss}"
        S = RUN_DIR / "smoke"; shutil.rmtree(S, ignore_errors=True); S.mkdir()
        n = 2
        for name, mk in plans().items():
            plan = mk()
            s = run_plan(plan, run_id="smoke_eval", out_root=S, limit=n)
            check_plan(plan, s, n)
            log(f"S ok: {name} ({len(plan)} configs x {n} items)")
        log(f"max GPU memory {(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0) / 2**30:.1f} GB")
        log("SMOKE PASSED")
    guarded(["smoke test of Run 023 (full benchmarks, rest sets)"], smoke)

elif part in plans():
    plan = plans()[part]()
    def ev():
        s = run_plan(plan, limit=LIMIT)
        check_plan(plan, s, LIMIT)
        return {"summary_keys": sorted(s)}
    guarded([(p[0], p[1].name, getattr((p[3] if len(p) > 3 else {}).get("translator"), "name", None)) for p in plan], ev)

else:
    raise SystemExit(f"unknown part {part}")
print("ALL DONE")
