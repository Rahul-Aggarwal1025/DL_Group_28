# ===== Run 018 (HPC): CHEAPER translator architectures cut down from v5 (architecture ablations), dev sets only =====
# Why (C092, C094): the translator's own FLOPs eat most of the early-exit saving (v5: +0.153 loop for every token that stops
# after loop 1), and more data did not help -> make it cheaper. Three variants, each initialised from v5 by
# kv_translator.shrink_translator (rank cut keeps the most important hidden units; no-h drops the hidden-state input),
# then fine-tuned end to end with v5's data/rules for 1500 steps:
#   tiny : rank 64, no h  -> +0.031 loop per loop-1 exit (5x cheaper), 76M params
#   r64  : rank 64, h     -> +0.038, 95M
#   noh  : rank 256, no h -> +0.122, 303M
# Parts (chain with submit_run018.sh): smoke -> train:tiny -> eval:tiny -> train:r64 -> eval:r64 -> train:noh -> eval:noh
# eval:<v> = conf0.9 + strict rule on the 3 dev sets (fixed-depth baselines + v5 come from Runs 015/016).
import json, sys, shutil
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
import torch
from ouro_utils import load_ouro
from hpc_utils import JobInfo
from early_exit import Confidence

RUN_ID = "run018_translator_small"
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
VARIANTS = {"tiny": dict(rank=64, use_h=False, name="tr7t_r64nh"),
            "r64": dict(rank=64, use_h=True, name="tr7r_r64"),
            "noh": dict(rank=256, use_h=False, name="tr7h_r256nh")}
DEV = ("gsm8k-dev", "math500-dev", "mbpp-dev")

part = sys.argv[1]
RUN_DIR.mkdir(parents=True, exist_ok=True); CK.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
tok, model = load_ouro("Ouro-1.4B")
for p in model.parameters(): p.requires_grad_(False)
logf = open(RUN_DIR / f"progress_{part.replace(':', '_')}.log", "a", encoding="utf-8")
def log(m):
    print(m, flush=True); logf.write(m + "\n"); logf.flush()

c9, c9f99, c9f995 = Confidence(0.9), Confidence(0.9, tau1=0.99), Confidence(0.9, tau1=0.995)
RULES = [c9, c9f995, c9f995, c9, c9f995, c9f99]           # = v5's rules (rules[0] = validation rule)
init_p = lambda v: CK / f"{VARIANTS[v]['name']}_init.pt"
ckpt_p = lambda v: CK / f"{VARIANTS[v]['name']}.pt"

def run_plan(plan, run_id=RUN_ID, out_root=OUT, limit=None):
    from early_exit import run_ee_plan, build_token_types
    tt = build_token_types(tok, model.config.vocab_size)
    return run_ee_plan(run_id, model, tok, plan, out_root, limit=limit, max_batch=16, token_types=tt)

def guarded(desc, fn):
    job = JobInfo(RUN_DIR, part.replace(":", "_"), desc)
    try:
        extra = fn() or {}
        job.finish("done", **extra)
    except BaseException as e:
        job.finish("failed", error=repr(e)); raise

def make_init(v):
    from kv_translator import shrink_translator
    if not init_p(v).exists():
        cfg = VARIANTS[v]
        shrink_translator(V5_CKPT, init_p(v), cfg["name"] + "_init", rank=cfg["rank"], use_h=cfg["use_h"])
        log(f"built {init_p(v).name} from {V5_CKPT.name}: rank {cfg['rank']}, use_h {cfg['use_h']}")

if part == "smoke":
    from kv_translator import load_translator, train_translator_e2e
    def smoke():
        assert V5_CKPT.exists() and all(f.exists() for f in FILES), [str(f) for f in FILES + [V5_CKPT] if not f.exists()]
        for v in VARIANTS:
            make_init(v)
            t = load_translator(init_p(v))[0]
            assert t.rank == VARIANTS[v]["rank"] and t.use_h == VARIANTS[v]["use_h"]
            log(f"S0 {v}: {t!r} use_h={t.use_h} | {sum(p.numel() for p in t.parameters()) / 1e6:.0f}M params")
        S = RUN_DIR / "smoke"; shutil.rmtree(S, ignore_errors=True); S.mkdir()
        rows = []
        for f in FILES[:2] + FILES[-2:]:
            rows += [json.loads(l) for l, _ in zip(open(f, encoding="utf-8"), range(3))]
        with open(S / "s.jsonl", "w", encoding="utf-8") as fo:
            for r in rows: fo.write(json.dumps(r) + "\n")
        _, h = train_translator_e2e(model, tok, [S / "s.jsonl"], init_p("tiny"), S / "ts.pt", "tr7s", [c9, c9f995], epochs=1,
                                    max_steps=2, seqs_per_step=2, max_tokens=1600, lr=1e-4, val_frac=0.34, eval_every=1,
                                    ckpt_every=1, log=log)
        assert (S / "ts.pt").exists() and len(h["val"]) >= 2
        log("S1 ok: 2 training steps of the tiny translator")
        T = {"translator": load_translator(init_p("tiny"), device=model.device)[0]}
        s = run_plan([(b, c9f995, "full", T) for b in DEV], run_id="smoke_eval", out_root=S, limit=2)
        assert all(s[f"{b}__full_conf0.9first0.995_tr7t_r64nh_init"]["n"] == 2 for b in DEV), s
        log("S2 ok: dev-set eval with the tiny translator")
        log("SMOKE PASSED")
    guarded(["smoke test of Run 018 (cheaper translators)"], smoke)

elif part.startswith("train:"):
    from kv_translator import train_translator_e2e
    v = part.split(":")[1]
    cfg = dict(epochs=2, max_steps=1500, seqs_per_step=4, max_tokens=1600, lr=1e-4, val_frac=0.05, seed=0,
               eval_every=250, ckpt_every=250)
    def train():
        make_init(v)
        tr, hist = train_translator_e2e(model, tok, FILES, init_p(v), ckpt_p(v), VARIANTS[v]["name"], RULES, log=log, **cfg)
        (RUN_DIR / f"translator_{v}_train.json").write_text(json.dumps(
            {"variant": VARIANTS[v], "config": cfg, "rules": [r.name for r in RULES], "init": str(init_p(v).relative_to(PROJECT)),
             "files": [str(f.relative_to(PROJECT)) for f in FILES], "ckpt": str(ckpt_p(v).relative_to(PROJECT)),
             "history": hist}, indent=1))
        return {"val_copy_forward": hist["val_copy_forward"], "val_init": hist["val"][0], "val_final": hist["val"][-1],
                "best": hist["best"]}
    guarded([f"train {v} translator from v5 ({VARIANTS[v]})", cfg], train)

elif part.startswith("eval:"):
    from kv_translator import load_translator
    v = part.split(":")[1]
    T = {"translator": load_translator(ckpt_p(v), device=model.device)[0]}
    plan = [(b, r, "full", T) for r in (c9f995, c9) for b in DEV]
    guarded([(p[0], p[1].name) for p in plan], lambda: {"summary_keys": sorted(run_plan(plan))})
else:
    raise SystemExit(f"unknown part {part}")
print("ALL DONE")
