# ===== Run 016 (HPC): translator v6 = v5 + CONTEXT branch (architecture change), dev sets only =====
# Why (C089, C094, C095): v5 = v4 although it had 2.4x more data -> the per-token MLP is the bottleneck: errors start at hard
# tokens that read the translated deep memory of easy NEIGHBOURS, which a per-token network cannot see. v6 adds an
# EAGLE-style tiny attention (1 head, ctx_dim 64) over the loop-1 K/V of the last 64 tokens + the embedding of the token
# just emitted (kv_translator.ContextKVTranslator). It is built from v5 with the new output weights at zero (== v5 exactly),
# and ONLY the new context weights are trained (freeze_old): v5 itself is the control, any change is the architecture's.
# Parts (chain with submit_run016.sh):
#   smoke   : ~10 min on the real model: fresh v6 == v5 token for token on dev prompts; 2 frozen-base training steps;
#             dev-set eval path with v6. Nothing else runs unless this passes.
#   train   : v6 context weights, same 6 training files + rules as v5, 2000 steps (~2 h), resumable (resubmit the part)
#   deveval : v6 at conf0.9 and the strict rule on the 3 dev sets + fixed 1 and 3 loops on the dev sets (the equal-compute
#             line; fixed 2 loops and v4/v5 dev results come from Run 015). Test subsets untouched.
import json, sys, shutil
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
import torch
from ouro_utils import load_ouro
from hpc_utils import JobInfo
from early_exit import Confidence, Always

RUN_ID = "run016_translator_v6_context"
OUT = PROJECT / "06_runs" / "results"
RUN_DIR = OUT / RUN_ID
FILES = [OUT / "run010_note_translator" / "train_data" / "gen_4loop.jsonl",                 # = v5's files, same order
         OUT / "run014_v3sweep_translator_v4" / "train_data" / "gen_4loop_math.jsonl",      #   (same val split as v5)
         OUT / "run015_translator_v5" / "train_data" / "gen_4loop_gsm8k2.jsonl",
         OUT / "run015_translator_v5" / "train_data" / "gen_4loop_math2.jsonl",
         OUT / "run015_translator_v5" / "train_data" / "gen_4loop_code.jsonl",
         OUT / "run015_translator_v5" / "train_data" / "gen_onpolicy.jsonl"]
V5_CKPT = PROJECT / "09_checkpoints" / "run015_translator_v5" / "translator_v5_r256e.pt"
CK = PROJECT / "09_checkpoints" / RUN_ID
V6_INIT, V6_CKPT, V6_NAME = CK / "translator_v6_init.pt", CK / "translator_v6_r256c.pt", "tr6_r256c"
CTX_DIM, WINDOW = 64, 64
DEV = ("gsm8k-dev", "math500-dev", "mbpp-dev")

part = sys.argv[1]
RUN_DIR.mkdir(parents=True, exist_ok=True); CK.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
tok, model = load_ouro("Ouro-1.4B")
for p in model.parameters(): p.requires_grad_(False)
logf = open(RUN_DIR / f"progress_{part}.log", "a", encoding="utf-8")
def log(m):
    print(m, flush=True); logf.write(m + "\n"); logf.flush()

c9, c9f99, c9f995 = Confidence(0.9), Confidence(0.9, tau1=0.99), Confidence(0.9, tau1=0.995)
RULES = [c9, c9f995, c9f995, c9, c9f995, c9f99]           # = v5's rules (rules[0] = validation rule)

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

def make_init():
    from kv_translator import make_context_translator
    if not V6_INIT.exists():
        make_context_translator(V5_CKPT, V6_INIT, "tr6_init", ctx_dim=CTX_DIM, window=WINDOW, seed=0)
        log(f"built {V6_INIT.name} from {V5_CKPT.name} (ctx_dim {CTX_DIM}, window {WINDOW})")

if part == "smoke":
    import prompts as PR
    from eval_pipeline import load_items
    from early_exit import ee_generate
    from kv_translator import load_translator, train_translator_e2e
    def smoke():
        assert V5_CKPT.exists() and all(f.exists() for f in FILES), [str(f) for f in FILES + [V5_CKPT] if not f.exists()]
        make_init()
        T5 = load_translator(V5_CKPT, device=model.device)[0]
        T6 = load_translator(V6_INIT, device=model.device)[0]
        n6 = sum(p.numel() for n, p in T6.named_parameters() if n.startswith("ctx_"))
        log(f"S0: {T6!r} | new context params {n6 / 1e6:.1f}M (base {sum(p.numel() for p in T5.parameters()) / 1e6:.1f}M)")
        for bench in ("gsm8k", "math500", "mbpp"):
            items = load_items(bench, limit=4, split="dev")
            ps = [PR.build_prompt(bench, it) for it in items]
            for rule in (c9, c9f995):
                a, _ = ee_generate(model, tok, ps, 48, PR.BENCHES[bench]["stops"], rule, cache_mode="full", K=4,
                                   log_features=False, translator=T5)
                b, _ = ee_generate(model, tok, ps, 48, PR.BENCHES[bench]["stops"], rule, cache_mode="full", K=4,
                                   log_features=False, translator=T6)
                assert [(x["ids"], x["exits"]) for x in a] == [(x["ids"], x["exits"]) for x in b], (bench, rule.name)
        log("S1 ok: fresh v6 == v5 token for token (3 dev sets x 2 rules x 4 prompts x 48 tokens)")
        S = RUN_DIR / "smoke"; shutil.rmtree(S, ignore_errors=True); S.mkdir()
        rows = []
        for f in FILES[:2] + FILES[-2:]:
            rows += [json.loads(l) for l, _ in zip(open(f, encoding="utf-8"), range(3))]
        with open(S / "s.jsonl", "w", encoding="utf-8") as fo:
            for r in rows: fo.write(json.dumps(r) + "\n")
        _, h = train_translator_e2e(model, tok, [S / "s.jsonl"], V6_INIT, S / "v6s.pt", "tr6s", [c9, c9f995], epochs=1,
                                    max_steps=2, seqs_per_step=2, max_tokens=1600, lr=1e-4, val_frac=0.34, eval_every=1,
                                    ckpt_every=1, log=log, new_lr_mult=10.0, freeze_old=True)
        assert (S / "v6s.pt").exists() and len(h["val"]) >= 2
        log("S2 ok: 2 frozen-base training steps (context weights only)")
        s = run_plan([(b, c9f995, "full", {"translator": T6}) for b in DEV], run_id="smoke_eval", out_root=S, limit=2)
        assert all(s[f"{b}__full_conf0.9first0.995_tr6_init"]["n"] == 2 for b in DEV), s
        log("S3 ok: dev-set eval with v6 (gsm8k-dev / math500-dev / mbpp-dev)")
        log("SMOKE PASSED")
    guarded(["smoke test of Run 016 (v6 context translator)"], smoke)

elif part == "train":
    from kv_translator import train_translator_e2e
    cfg = dict(epochs=2, max_steps=2000, seqs_per_step=4, max_tokens=1600, lr=1e-4, new_lr_mult=10.0, freeze_old=True,
               val_frac=0.05, seed=0, eval_every=250, ckpt_every=250)
    def train():
        make_init()
        tr, hist = train_translator_e2e(model, tok, FILES, V6_INIT, V6_CKPT, V6_NAME, RULES, log=log, **cfg)
        (RUN_DIR / "translator_v6_train.json").write_text(json.dumps(
            {"config": cfg, "ctx_dim": CTX_DIM, "window": WINDOW, "rules": [r.name for r in RULES],
             "files": [str(f.relative_to(PROJECT)) for f in FILES], "init": str(V6_INIT.relative_to(PROJECT)),
             "ckpt": str(V6_CKPT.relative_to(PROJECT)), "history": hist}, indent=1))
        return {"val_copy_forward": hist["val_copy_forward"], "val_init_v5": hist["val"][0], "val_final": hist["val"][-1],
                "best": hist["best"]}
    guarded(["train v6 context weights end to end (v5 frozen)", cfg], train)

elif part == "deveval":
    from kv_translator import load_translator
    T6 = {"translator": load_translator(V6_CKPT, device=model.device)[0]}
    plan = ([(b, r, "full", T6) for r in (c9f995, c9) for b in DEV]
            + [(b, Always(n), "full") for n in (1, 3) for b in DEV])
    guarded([(p[0], p[1].name) for p in plan], lambda: {"summary_keys": sorted(run_plan(plan))})
else:
    raise SystemExit(f"unknown part {part}")
print("ALL DONE")
