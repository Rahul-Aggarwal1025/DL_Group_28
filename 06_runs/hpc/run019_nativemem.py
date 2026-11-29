# ===== Run 019 (HPC): NativeMem = translator v7 (01_research/06_nativemem_hypothesis.md, C099/C100), dev sets only =====
# Why: the v2-v6 translators memorise their training texts (same training batches: v5 -35% KL vs v4; held-out: -5%).
# NativeMem = small NATIVE writer (writes K/V through Ouro's own frozen k_proj/v_proj; exact loop-2/layer-1 slot)
#           + deep-loop READER LoRA (q_proj/o_proj, loops 2-4 only) + memory-aware exit (risk head),
#           trained on v5's texts (new to this writer) + 6000 fresh human GSM8K/MATH solutions, one pass, dense losses.
# Parts (chain with submit_run019.sh): smoke -> trainA -> trainB -> deveval   [+ optional trainB_nr = no-reader ablation]
#   trainA : stage A, importance-weighted K/V error + risk head (fresh writer), 1 epoch
#   trainB : stage B, end to end KL + attention-output alignment + K/V anchor, writer + reader, EMA, 2000 steps;
#            logs copy-forward and ORACLE-memory KL on v5's 368 held-out texts ("core"; v5 = 0.0739)
#   deveval: conf0.9, strict (first0.995) and memaware (veto the 25% riskiest confident loop-1 exits) on the 3 dev sets
#   trainB_nr: same as trainB without the reader (held-out KL only) -> how much the reader adds
import json, os, sys, shutil
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
import torch
from ouro_utils import load_ouro
from hpc_utils import JobInfo
from early_exit import Confidence, MemAware

RUN_ID = "run019_nativemem"
OUT = PROJECT / "06_runs" / "results"
RUN_DIR = OUT / RUN_ID
FILES = [OUT / "run010_note_translator" / "train_data" / "gen_4loop.jsonl",                 # = v5's files, same order
         OUT / "run014_v3sweep_translator_v4" / "train_data" / "gen_4loop_math.jsonl",      #   -> same 368 held-out texts
         OUT / "run015_translator_v5" / "train_data" / "gen_4loop_gsm8k2.jsonl",
         OUT / "run015_translator_v5" / "train_data" / "gen_4loop_math2.jsonl",
         OUT / "run015_translator_v5" / "train_data" / "gen_4loop_code.jsonl",
         OUT / "run015_translator_v5" / "train_data" / "gen_onpolicy.jsonl"]
HUMAN_TXT = PROJECT / "04_data" / "processed" / "translator" / "human_texts_run019.jsonl"
HUMAN = RUN_DIR / "train_data" / "human_solutions.jsonl"
CK = PROJECT / "09_checkpoints" / RUN_ID
WA, WB, RB, WNR = CK / "nm7_stageA.pt", CK / "nm7r_writer.pt", CK / "nm7r_reader.pt", CK / "nm7w_writer.pt"
DEV = ("gsm8k-dev", "math500-dev", "mbpp-dev")
A_CFG = dict(r_enc=128, r_dec=96, exact_first=True, epochs=1, seqs_per_step=8, tokens_per_step=1024, lr=1e-3, wd=0.01,
             val_frac=0.05, seed=0, eval_every=400)
B_CFG = dict(reader_rank=16, steps=2000, seqs_per_step=4, max_tokens=1600, lr_writer=1e-4, lr_reader=2e-4, wd=0.01,
             lam_align=1.0, lam_kv=0.1, ema=0.995, val_frac=0.05, seed=0, eval_every=400, ckpt_every=200, core_files=6)

if os.environ.get("RUN019_DRY"):                                # CPU dry run only
    A_CFG.update(eval_every=4); B_CFG.update(steps=6, eval_every=3, ckpt_every=3)

part = sys.argv[1]
RUN_DIR.mkdir(parents=True, exist_ok=True); CK.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
# RUN019_MODEL / RUN019_LIMIT only for the CPU dry run on tiny Ouro (unset on the HPC)
tok, model = load_ouro(os.environ.get("RUN019_MODEL", "Ouro-1.4B"), device="cuda" if torch.cuda.is_available() else "cpu")
LIMIT = int(os.environ["RUN019_LIMIT"]) if os.environ.get("RUN019_LIMIT") else None
for p in model.parameters(): p.requires_grad_(False)
logf = open(RUN_DIR / f"progress_{part}.log", "a", encoding="utf-8")
def log(m):
    print(m, flush=True); logf.write(m + "\n"); logf.flush()

c9, c9f99, c9f995 = Confidence(0.9), Confidence(0.9, tau1=0.99), Confidence(0.9, tau1=0.995)
RULES = [c9, c9, c9f995, c9f99]                                  # rules[0] = validation rule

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

def human_rows():
    from native_mem import tokenize_human_rows
    tokenize_human_rows(tok, HUMAN_TXT, HUMAN, log=log)

def memaware_rule(writer_ckpt, q="75"):
    """Veto the (100-q)% riskiest confident loop-1 exits; None if the risk head did not learn (corr < 0.2)."""
    from kv_translator import load_translator
    ea = torch.load(WA, map_location="cpu", weights_only=False)["extra"]
    corr = ea["history"]["val"][-1].get("risk_corr", 0.0)
    if not corr >= 0.2:                                          # (also catches nan)
        log(f"risk head correlation {corr} < 0.2 -> memaware rule skipped"); return None
    thr = load_translator(writer_ckpt)[1]["risk_q"][q]
    log(f"memaware: risk corr {corr}, threshold q{q} = {thr:.3f}")
    return MemAware(0.9, thr, q)

if part == "smoke":
    from native_mem import train_native_stageA, train_nativemem_e2e, load_nativemem
    def smoke():
        assert all(f.exists() for f in FILES) and HUMAN_TXT.exists(), [str(f) for f in FILES + [HUMAN_TXT] if not f.exists()]
        human_rows()
        S = RUN_DIR / "smoke"; shutil.rmtree(S, ignore_errors=True); S.mkdir()
        sf = []
        for i, f in enumerate(FILES[:2] + [FILES[-1], HUMAN]):
            p = S / f"s{i}.jsonl"; sf.append(p)
            with open(p, "w", encoding="utf-8") as fo:
                for l, _ in zip(open(f, encoding="utf-8"), range(6)): fo.write(l)
        cfgA = {**A_CFG, "val_frac": 0.34, "eval_every": 2, "tokens_per_step": 512, "seqs_per_step": 4}
        train_native_stageA(model, tok, sf, S / "wa.pt", "nm7s", max_steps=3, n_weight_batches=2, log=log, **cfgA)
        log("S1 ok: stage A (3 steps)")
        cfgB = {**B_CFG, "steps": 2, "val_frac": 0.34, "eval_every": 1, "ckpt_every": 1, "core_files": 3}
        train_nativemem_e2e(model, tok, sf, S / "wa.pt", S / "wb.pt", S / "rb.pt", "nm7s", RULES, use_reader=True, log=log, **cfgB)
        log(f"S2 ok: stage B (2 steps, reader on); max GPU memory {(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0) / 2**30:.1f} GB")
        w, _ = load_nativemem(model, S / "wb.pt", S / "rb.pt")
        rules = [c9, c9f995, MemAware(0.9, 0.0, "s")]
        s = run_plan([(b, r, "full", {"translator": w}) for b in DEV for r in rules], run_id="smoke_eval", out_root=S, limit=2)
        assert len(s) == 9 and all(v["n"] == 2 for v in s.values()), s
        log("S3 ok: dev-set eval with writer + reader, 3 rules incl. memaware")
        log("SMOKE PASSED")
    guarded(["smoke test of Run 019 (NativeMem)"], smoke)

elif part == "trainA":
    from native_mem import train_native_stageA
    def trainA():
        human_rows()
        w, hist = train_native_stageA(model, tok, FILES + [HUMAN], WA, "nm7a", log=log, **A_CFG)
        (RUN_DIR / "stageA_train.json").write_text(json.dumps({"config": A_CFG, "history": hist}, indent=1))
        return {"val_final": hist["val"][-1]}
    guarded(["stage A: fresh NativeWriter, weighted K/V error + risk head", A_CFG], trainA)

elif part in ("trainB", "trainB_nr"):
    from native_mem import train_nativemem_e2e
    reader = part == "trainB"
    def trainB():
        hist = train_nativemem_e2e(model, tok, FILES + [HUMAN], WA, WB if reader else WNR, RB, "nm7r" if reader else "nm7w",
                                   RULES, use_reader=reader, log=log, **({**B_CFG, "steps": 1500, "eval_every": 500} if not reader else B_CFG))
        (RUN_DIR / f"stageB{'' if reader else '_noreader'}_train.json").write_text(json.dumps({"config": B_CFG, "history": hist}, indent=1))
        return {"best": hist["best"], "floor": hist["val_oracle_floor"], "copy_forward": hist["val_copy_forward"],
                "val_final": hist["val"][-1]}
    guarded([f"stage B end to end, reader={reader}", B_CFG], trainB)

elif part == "deveval":
    from native_mem import load_nativemem
    w, _ = load_nativemem(model, WB, RB)
    rules = [c9, c9f995] + [r for r in [memaware_rule(WB)] if r is not None]
    plan = [(b, r, "full", {"translator": w}) for r in rules for b in DEV]
    guarded([(p[0], p[1].name) for p in plan], lambda: {"summary_keys": sorted(run_plan(plan, limit=LIMIT))})
else:
    raise SystemExit(f"unknown part {part}")
print("ALL DONE")
