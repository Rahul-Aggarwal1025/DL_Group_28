# ===== Run 022 (HPC): the professor's three suggestions (feedback 22 Nov), dev sets / held-out texts =====
# All built on the tiny translator (Run 018: rank 64, no h, 76M params) = the current reference. Ouro frozen throughout.
# Parts (chain with submit_run022.sh):
#   smoke     : every part below at toy size (checkpoints to node /tmp, deleted)
#   risk      : IDEA 3 KV-aware exit gate. Closed-form risk head on h_1 -> predicted K/V reconstruction error of tiny
#               (all skipped loops, importance-weighted); dev eval of MemAware q75/q50 (veto the riskiest 25%/50% of
#               confident loop-1 exits) + RandomVeto 25%/50% (same extra compute, random tokens = control)
#   late      : IDEA 2 late-entry diagnostic: early exit after loop 2 vs late entry at loop 3 (entry adapter from the
#               token embedding; closed-form linear and a trained MLP), oracle context, held-out texts
#   kv_train  : IDEA 1a tiny retrained from the same init (v5 cut to rank 64, no h) with KL + 0.1 x K/V reconstruction loss
#   kv_eval   : its dev eval (conf0.9 + strict)                     [tiny itself: run018 dev results = the control]
#   evo_train : IDEA 1b tiny + KV-evolution branch (loop-1 K/V input for tokens stopping at loop 2/3), zero init,
#               only the new branch trains (freeze_old), validation on the strict rule (where loop-2 exits happen)
#   evo_eval  : its dev eval (conf0.9 + strict)
# Results: 06_runs/results/run022_prof_ideas/ (risk_head.json, late_entry_diag.json, *_train.json, dev generations).
import copy, json, os, sys, shutil
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "03_src"))
import torch
from ouro_utils import load_ouro
from hpc_utils import JobInfo
from early_exit import Confidence, MemAware

RUN_ID = "run022_prof_ideas"
OUT = PROJECT / "06_runs" / "results"
RUN_DIR = OUT / RUN_ID
FILES = [OUT / "run010_note_translator" / "train_data" / "gen_4loop.jsonl",                 # = v5's / tiny's files, same order
         OUT / "run014_v3sweep_translator_v4" / "train_data" / "gen_4loop_math.jsonl",      #   -> same 368 held-out texts
         OUT / "run015_translator_v5" / "train_data" / "gen_4loop_gsm8k2.jsonl",
         OUT / "run015_translator_v5" / "train_data" / "gen_4loop_math2.jsonl",
         OUT / "run015_translator_v5" / "train_data" / "gen_4loop_code.jsonl",
         OUT / "run015_translator_v5" / "train_data" / "gen_onpolicy.jsonl"]
CKP = PROJECT / "09_checkpoints"
V5 = CKP / "run015_translator_v5" / "translator_v5_r256e.pt"
TINY = CKP / "run018_translator_small" / "tr7t_r64nh.pt"
CK = CKP / RUN_ID
TINY_INIT, KV_CK, EVO_INIT, EVO_CK = (CK / "tr7t_r64nh_init.pt", CK / "tr9k_r64nh_kv.pt", CK / "tr9e_evo_init.pt",
                                      CK / "tr9e_r64nh_evo.pt")
RISK_CK, ENTRY_CK = CK / "risk_tiny.pt", CK / "entry_adapter.pt"
DEV = ("gsm8k-dev", "math500-dev", "mbpp-dev")
DRY = bool(os.environ.get("RUN022_DRY"))                       # CPU dry run on tiny Ouro only (unset on the HPC)
RANK = int(os.environ.get("RUN022_RANK", 64))
TR_CFG = dict(epochs=2, max_steps=1500, seqs_per_step=4, max_tokens=1600, lr=1e-4, val_frac=0.05, seed=0,
              eval_every=250, ckpt_every=250)                  # = Run 018 tiny
RISK_CFG = dict(n_train_batches=300, seqs=8, tokens_per_batch=1024)
LATE_CFG = dict(n_lin_batches=150, steps=1000, lr=1e-4, eval_every=250, n_val_batches=40)
if DRY:
    TR_CFG.update(max_steps=4, eval_every=2, ckpt_every=2, val_frac=0.34)
    RISK_CFG.update(n_train_batches=3, seqs=2, tokens_per_batch=64, conf=0.0)   # random model: nothing is confident
    LATE_CFG.update(n_lin_batches=2, steps=2, eval_every=2, n_val_batches=1)
VF = TR_CFG["val_frac"]

part = sys.argv[1]
RUN_DIR.mkdir(parents=True, exist_ok=True); CK.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
tok, model = load_ouro(os.environ.get("RUN022_MODEL", "Ouro-1.4B"), device="cuda" if torch.cuda.is_available() else "cpu")
LIMIT = int(os.environ["RUN022_LIMIT"]) if os.environ.get("RUN022_LIMIT") else None
for p in model.parameters(): p.requires_grad_(False)
logf = open(RUN_DIR / f"progress_{part}.log", "a", encoding="utf-8")
def log(m):
    print(m, flush=True); logf.write(m + "\n"); logf.flush()

c9, c9f99, c9f995 = Confidence(0.9), Confidence(0.9, tau1=0.99), Confidence(0.9, tau1=0.995)
RULES = [c9, c9f995, c9f995, c9, c9f995, c9f99]                 # = Run 018 tiny (rules[0] = validation rule)
RULES_EVO = [c9f995, c9, c9f995, c9f99]                         # validate where loop-2 exits happen (strict rule)

def run_plan(plan, run_id=RUN_ID, out_root=OUT, limit=None):
    from early_exit import run_ee_plan, build_token_types
    tt = build_token_types(tok, model.config.vocab_size)
    return run_ee_plan(run_id, model, tok, plan, out_root, limit=limit, max_batch=16, token_types=tt)

DEV_N = {"gsm8k-dev": 200, "math500-dev": 100, "mbpp-dev": 100}

def check(plan, s, n=None):
    """Every config finished with n items (None = the full dev set); run_ee_plan skips a failed config and goes on,
    so this makes the job FAIL visibly (resubmitting the part resumes)."""
    from early_exit import config_tag
    bad = []
    for p in plan:
        k = f"{p[0]}__{config_tag(p[2], p[1], False, p[3].get('translator'))}"
        if k not in s or s[k]["n"] != (n or DEV_N[p[0]]): bad.append((k, s.get(k, {}).get("n")))
    assert not bad, f"incomplete configs: {bad}"

def guarded(desc, fn):
    job = JobInfo(RUN_DIR, part, desc)
    try:
        extra = fn() or {}
        job.finish("done", **extra)
    except BaseException as e:
        job.finish("failed", error=repr(e)); raise

def tr_load(path):
    from kv_translator import load_translator
    return load_translator(path, device=model.device)[0]

def risk_rules(head):
    from prof_ideas import RandomVeto
    q = head["stats"]["risk_q"]
    return [MemAware(0.9, q["75"], "q75"), MemAware(0.9, q["50"], "q50"), RandomVeto(0.9, 0.25), RandomVeto(0.9, 0.50)]

def get_risk_head(ckpt_dir=CK, cfg=RISK_CFG):
    import prof_ideas as PI
    f = ckpt_dir / RISK_CK.name
    if f.exists():
        return torch.load(f, map_location="cpu", weights_only=False)
    wK, wV = PI.kv_weights(model, tok, FILES, val_frac=VF, n_batches=2 if DRY else 24)
    head = PI.fit_risk_head(model, tok, tr_load(TINY), FILES, wK, wV, val_frac=VF, log=log, **cfg)
    PI.save_small(head, f)
    return head

def train_kv(out_ckpt, init, cfg, kvw):
    from kv_translator import train_translator_e2e
    return train_translator_e2e(model, tok, FILES, init, out_ckpt, "tr9k_r64nh_kv", RULES, log=log, lam_kv=0.1,
                                kv_weights=kvw, **cfg)

def train_evo(out_ckpt, init, cfg):
    from kv_translator import train_translator_e2e
    return train_translator_e2e(model, tok, FILES, init, out_ckpt, "tr9e_r64nh_evo", RULES_EVO, log=log,
                                freeze_old=True, **cfg)

def make_tiny_init(path):
    from kv_translator import shrink_translator
    if not path.exists():
        shrink_translator(V5, path, "tr7t_r64nh_init", rank=RANK, use_h=False)
        log(f"built {path.name} from {V5.name} (rank {RANK}, no h) = Run 018 tiny's init")

def make_evo_init(path):
    from kv_translator import make_evo_translator
    if not path.exists():
        make_evo_translator(TINY, path, "tr9e_r64nh_evo_init"); log(f"built {path.name} from {TINY.name} (ctx_evo = 0)")

def late_entry(n_lin, steps, lr, eval_every, n_val_batches, ad_path, out_json, max_eval_batches=None):
    import prof_ideas as PI
    ad_lin = PI.fit_linear_entry(model, tok, FILES, model.config.hidden_size, val_frac=VF, n_batches=n_lin, log=log)
    ad_mlp, hist = PI.train_entry_adapter(model, tok, FILES, copy.deepcopy(ad_lin), ad_path, steps=steps, lr=lr,
                                          val_frac=VF, eval_every=eval_every, n_val_batches=n_val_batches, log=log)
    res = PI.late_entry_eval(model, tok, FILES, {"linear": ad_lin, "adapter": ad_mlp}, val_frac=VF, max_batches=max_eval_batches)
    res["adapter_training"] = hist
    Path(out_json).write_text(json.dumps(res, indent=1))
    log(f"late entry: agreement with the full-depth argmax {res['agree_full']} | KL {res['kl_mean']}")
    log(f"  EE2 vs LE adapter: {res['EE2_vs_LE_adapter']}")
    return res

if part == "smoke":
    def smoke():
        need = FILES + [V5, TINY]
        assert all(f.exists() for f in need), [str(f) for f in need if not f.exists()]
        S = RUN_DIR / "smoke"; shutil.rmtree(S, ignore_errors=True); S.mkdir()
        SC = Path(os.environ.get("TMPDIR", "/tmp")) / f"r022smoke_{os.environ.get('SLURM_JOB_ID', 'local')}"
        shutil.rmtree(SC, ignore_errors=True); SC.mkdir(parents=True)
        try:
            import prof_ideas as PI
            head = get_risk_head(SC, {**RISK_CFG, "n_train_batches": 2, "seqs": 2, "tokens_per_batch": 128})
            log(f"S1 ok: risk head fitted (toy) {head['stats']['corr_conf']}")
            T = PI.attach_risk(tr_load(TINY), head)
            plan = [(b, r, "full", {"translator": T}) for r in risk_rules(head) for b in DEV]
            check(plan, run_plan(plan, run_id="smoke_eval", out_root=S, limit=2), 2)
            log("S2 ok: dev eval with MemAware q75/q50 + RandomVeto 25/50 (2 items each)")
            cfg = {**TR_CFG, "max_steps": 2, "eval_every": 1, "ckpt_every": 1, "val_frac": 0.01}
            init = SC / TINY_INIT.name; make_tiny_init(init)
            wK, wV = PI.kv_weights(model, tok, FILES, val_frac=0.01, n_batches=2)
            train_kv(SC / "kv.pt", init, cfg, (wK, wV))
            log("S3 ok: tiny + KV loss, 2 training steps")
            ei = SC / EVO_INIT.name; make_evo_init(ei)
            train_evo(SC / "evo.pt", ei, cfg)
            E = tr_load(SC / "evo.pt")
            plan = [(b, c9f995, "full", {"translator": E}) for b in DEV]
            check(plan, run_plan(plan, run_id="smoke_eval", out_root=S, limit=2), 2)
            log("S4 ok: tiny + evolution branch, 2 training steps (freeze_old) + dev eval")
            late_entry(2, 2, 1e-4, 2, 1, SC / "ad.pt", S / "late_smoke.json", max_eval_batches=2)
            log("S5 ok: late entry (linear fit, 2 adapter steps, diagnostic on 2 held-out batches)")
            log(f"max GPU memory {(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0) / 2**30:.1f} GB")
            log("SMOKE PASSED")
        finally:
            shutil.rmtree(SC, ignore_errors=True)
    guarded(["smoke test of Run 022 (professor's ideas)"], smoke)

elif part == "risk":
    import prof_ideas as PI
    def risk():
        head = get_risk_head()
        (RUN_DIR / "risk_head.json").write_text(json.dumps(head["stats"], indent=1))
        T = PI.attach_risk(tr_load(TINY), head)
        plan = [(b, r, "full", {"translator": T}) for r in risk_rules(head) for b in DEV]
        check(plan, run_plan(plan, limit=LIMIT), LIMIT)
        return {"risk_stats": head["stats"]}
    guarded(["IDEA 3: risk head for tiny + MemAware q75/q50 + RandomVeto 25/50 on the dev sets", RISK_CFG], risk)

elif part == "late":
    guarded(["IDEA 2: late-entry diagnostic (oracle context, held-out texts)", LATE_CFG],
            lambda: {"agree_full": late_entry(LATE_CFG["n_lin_batches"], LATE_CFG["steps"], LATE_CFG["lr"],
                                              LATE_CFG["eval_every"], LATE_CFG["n_val_batches"], ENTRY_CK,
                                              RUN_DIR / "late_entry_diag.json")["agree_full"]})

elif part in ("kv_train", "evo_train"):
    import prof_ideas as PI
    def train():
        if part == "kv_train":
            make_tiny_init(TINY_INIT)
            kvw = PI.kv_weights(model, tok, FILES, val_frac=VF, n_batches=2 if DRY else 24)
            tr, hist = train_kv(KV_CK, TINY_INIT, TR_CFG, kvw); ck = KV_CK
        else:
            make_evo_init(EVO_INIT)
            tr, hist = train_evo(EVO_CK, EVO_INIT, TR_CFG); ck = EVO_CK
        (RUN_DIR / f"{part}.json").write_text(json.dumps(
            {"config": TR_CFG, "ckpt": str(ck.relative_to(PROJECT)), "history": hist}, indent=1, default=str))
        return {"val_copy_forward": hist["val_copy_forward"], "val_init": hist["val"][0], "val_final": hist["val"][-1],
                "best": hist["best"]}
    guarded([part, TR_CFG], train)

elif part in ("kv_eval", "evo_eval"):
    T = tr_load(KV_CK if part == "kv_eval" else EVO_CK)
    plan = [(b, r, "full", {"translator": T}) for r in (c9f995, c9) for b in DEV]
    def ev():
        check(plan, run_plan(plan, limit=LIMIT), LIMIT); return {"translator": T.name}
    guarded([(p[0], p[1].name, T.name) for p in plan], ev)
else:
    raise SystemExit(f"unknown part {part}")
print("ALL DONE")
