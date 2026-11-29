# Tests for Run 022 (professor's ideas) on a tiny random Ouro (CPU):  python test_v8.py
# Needs 08_models/Ouro-tiny-w (3 layers, hidden 128, 4 heads, random weights) and the pre-Run-022 code in 03_src_base/.
import sys, json, shutil, importlib.util, random
from pathlib import Path
P = Path.home() / "p"; sys.path.insert(0, str(P / "03_src"))
import torch
from ouro_utils import load_ouro
import early_exit as EE, kv_translator as KT, prof_ideas as PI

tok, model = load_ouro("Ouro-tiny-w", dtype=torch.float32, device="cpu")
with torch.no_grad():
    for n, p in model.named_parameters():
        if p.dim() == 2 and "embed" not in n and "lm_head" not in n: p.mul_(4)
for p in model.parameters(): p.requires_grad_(False)
c = model.config; L, K = c.num_hidden_layers, 4; kv = c.num_key_value_heads * c.head_dim; Hd = c.hidden_size

class R:                                    # deterministic mixed exit loops (all of 1..4 occur)
    name = "argmod"
    def __call__(self, f, k): return (f["arg"] % 4) <= k
prompts = ["Question: Tom has 3 apples and buys 5 more. How many?\nAnswer:", "def add(a, b):\n",
           "Hello world, this is a much longer test prompt for the loop memory", "Hi"]
d = P / "tmp_v8"; shutil.rmtree(d, ignore_errors=True); d.mkdir()
gen = lambda tr, n=20, rule=None, **kw: EE.ee_generate(model, tok, prompts, n, [], rule or R(), cache_mode="full", K=K,
                                                       translator=tr, **kw)[0]
sig = lambda res: [(x["ids"], x["exits"]) for x in res]

torch.manual_seed(1)
t5 = KT.KVTranslator(L, K, Hd, kv, rank=8, use_h=False, name="tiny_t")       # stands in for tiny (rank cut, no h)
with torch.no_grad(): t5.up.normal_(0, 0.3); t5.b2.normal_(0, 0.05)
KT.save_translator(t5, d / "tiny.pt"); t5 = KT.load_translator(d / "tiny.pt")[0]

# T0: the old paths are unchanged (engine incl. oracle/shared/translator, and the training path)
def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
sys.path.insert(0, str(P / "03_src_base"))
EO = load_mod("ee_old", P / "03_src_base" / "early_exit.py"); KO = load_mod("kt_old", P / "03_src_base" / "kv_translator.py")
t5o = KO.load_translator(d / "tiny.pt")[0]
for kw in [dict(cache_mode="full"), dict(cache_mode="full", oracle_kv=True), dict(cache_mode="shared")]:
    assert sig(EE.ee_generate(model, tok, prompts, 16, [], R(), K=K, log_features=False, **kw)[0]) == \
           sig(EO.ee_generate(model, tok, prompts, 16, [], R(), K=K, log_features=False, **kw)[0]), kw
r5 = gen(t5)
assert sig(r5) == sig(EO.ee_generate(model, tok, prompts, 20, [], R(), K=K, cache_mode="full", translator=t5o)[0])
assert {1, 2, 3, 4} <= {e for x in r5 for e in x["exits"]}

def emitted(r): return [lg["arg"][e - 1] for lg, e in zip(r["log"], r["exits"])]
def tf_batch(res, N=None):
    rows = [b for b in range(len(prompts)) if N is None or res[b]["n_new"] == N]
    seqs = [{"prompt_ids": tok(prompts[b])["input_ids"], "gen_ids": emitted(res[b])} for b in rows]
    ids, am, gb, gt = KT._batch_tensors(seqs, tok.pad_token_id, "cpu", 10**9, random.Random(0))
    order = sorted(range(gb.numel()), key=lambda i: (int(gb[i]), int(gt[i])))
    return rows, ids, am, gb[order], gt[order]
rows, ids, am, gb, gt = tf_batch(r5)
a = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), t5); b = KO.ee_teacher_forced(model, ids, am, gb, gt, R(), t5o)
assert torch.equal(a["exit_loop"], b["exit_loop"]) and torch.equal(a["s_logits"], b["s_logits"])
print("T0 ok: engine (full/oracle/shared/translator) and training path identical to the pre-Run-022 code")

# T1: fresh Evo translator == tiny exactly (engine + training path)
ev = KT.make_evo_translator(d / "tiny.pt", d / "evo_init.pt", "evo_t"); ev = KT.load_translator(d / "evo_init.pt")[0]
assert isinstance(ev, KT.EvoKVTranslator) and float(ev.ctx_evo.abs().max()) == 0 and len(ev.evo_pairs) == 3
re0 = gen(ev)
assert sig(re0) == sig(r5)
a = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), ev)
b = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), t5)
assert torch.equal(a["exit_loop"], b["exit_loop"]) and torch.allclose(a["s_logits"], b["s_logits"], atol=1e-5)
print("T1 ok: fresh EvoKVTranslator == tiny (engine and training path)")

# T2: live evolution branch changes generation; training path == engine token by token
torch.manual_seed(3)
with torch.no_grad(): ev.ctx_evo.normal_(0, 1.0)
re1 = gen(ev)
assert sig(re1) != sig(r5), "evolution branch should change the output"
N = 20
rows, ids2, am2, gb2, gt2 = tf_batch(re1, N)
assert rows, "need rows that ran the full N tokens"
o = KT.ee_teacher_forced(model, ids2, am2, gb2, gt2, R(), ev)
ex_tf, em_tf = o["exit_loop"].tolist(), o["s_logits"].argmax(-1).tolist()
i = 0
for b_ in rows:
    ex_g, em_g = [e - 1 for e in re1[b_]["exits"]], emitted(re1[b_])
    n_b = len(ex_g)
    assert ex_tf[i:i + n_b - 1] == ex_g[1:], (b_, ex_tf[i:i + n_b - 1], ex_g[1:])
    assert em_tf[i:i + n_b - 1] == em_g[1:], (b_,)
    i += n_b
n2 = sum(1 for x in re1 for e in x["exits"][1:] if e in (2, 3))
print(f"T2 ok: live evo branch changes the output; training path == engine token by token ({i - len(rows)} tokens, "
      f"{n2} loop-2/3 exits)")

# T3: from zero init, ctx_evo gets gradient; Ouro none
ez = KT.load_translator(d / "evo_init.pt")[0]; ez.train()
for p in ez.parameters(): p.requires_grad_(True)
loss, _ = KT.e2e_loss(KT.ee_teacher_forced(model, ids, am, gb, gt, R(), ez, grad=True)); loss.backward()
assert float(ez.ctx_evo.grad.abs().sum()) > 0 and all(p.grad is None for p in model.parameters())
print("T3 ok: ctx_evo receives gradient from its zero init; Ouro none")

# training data file (the model's own generations)
f1 = d / "td.jsonl"
with open(f1, "w") as f:
    for rep in range(4):
        for b_ in range(len(prompts)):
            f.write(json.dumps({"id": f"t{b_}_{rep}", "bench": "gsm8k", "prompt_ids": tok(prompts[b_])["input_ids"],
                                "gen_ids": emitted(r5[b_])}) + "\n")

# T4: trainer, Evo with freeze_old: only ctx_evo changes; saved/loaded as Evo
logs = []
try:
    KT.train_translator_e2e(model, tok, [f1], d / "evo_init.pt", d / "evo_tr.pt", "evo_t", [R()], epochs=1, max_steps=5,
                            seqs_per_step=2, max_tokens=4000, lr=1e-2, val_frac=0.25, eval_every=100, ckpt_every=1,
                            log=logs.append, freeze_old=True, _stop_after=2)
except RuntimeError as e:
    assert "test stop" in str(e)
st = torch.load(str(d / "evo_tr.pt") + ".resume", weights_only=False)["state"]
i0 = KT.load_translator(d / "evo_init.pt")[0].state_dict()
assert all(torch.equal(st[k], i0[k]) for k in st if k != "ctx_evo") and not torch.equal(st["ctx_evo"], i0["ctx_evo"])
assert isinstance(KT.load_translator(d / "evo_tr.pt")[0], KT.EvoKVTranslator)
print("T4 ok: freeze_old trains only ctx_evo (tiny weights bit-identical); saved/loaded as EvoKVTranslator")

# T5: lam_kv=0 trainer == pre-Run-022 trainer exactly; lam_kv>0 runs, logs kv, and changes the result
def run_tr(KTm, out, **kw):
    lg = []
    tr, h = KTm.train_translator_e2e(model, tok, [f1], d / "tiny.pt", d / out, "tk", [R(), EE.Confidence(0.5)], epochs=1,
                                     max_steps=3, seqs_per_step=2, max_tokens=4000, lr=1e-2, val_frac=0.25, eval_every=1,
                                     ckpt_every=0, log=lg.append, **kw)
    return tr, h, lg
_, h_new, _ = run_tr(KT, "k0.pt"); _, h_old, _ = run_tr(KO, "k0o.pt")
assert [v["kl_deep"] for v in h_new["val"]] == [v["kl_deep"] for v in h_old["val"]]
sd_n, sd_o = torch.load(d / "k0.pt", weights_only=False)["state"], torch.load(d / "k0o.pt", weights_only=False)["state"]
wK, wV = PI.kv_weights(model, tok, [f1], val_frac=0.25, n_batches=2, seqs=2)
assert wK.shape == (K, L, kv) and wV.shape == (L, kv)
_, h_kv, lg = run_tr(KT, "k1.pt", lam_kv=0.1, kv_weights=(wK, wV))
assert any(" kv " in l for l in lg), lg[-3:]
sd_k = torch.load(d / "k1.pt", weights_only=False)["state"]
print(f"T5 ok: lam_kv=0 == old trainer (val {[v['kl_deep'] for v in h_new['val']]}); lam_kv=0.1 runs "
      f"(val {[v['kl_deep'] for v in h_kv['val']]}), weights {'differ' if any(not torch.equal(sd_k[k], sd_n[k]) for k in sd_k) else 'SAME'}")

# T6: risk head (idea 3): closed-form fit, attach, MemAware / RandomVeto in the engine
head = PI.fit_risk_head(model, tok, t5, [f1], wK, wV, val_frac=0.25, n_train_batches=4, seqs=2, tokens_per_batch=64,
                        conf=0.0, log=lambda m: None)
s = head["stats"]
assert head["w"].shape == (Hd,) and "75" in s["risk_q"] and s["n_val_conf_tokens"] > 0
tr6 = PI.attach_risk(KT.load_translator(d / "tiny.pt")[0], head)
assert torch.allclose(tr6.risk(torch.ones(2, Hd)), (torch.ones(2, Hd) @ head["w"] + head["b"]))
c0 = EE.Confidence(0.0)
r_base = gen(tr6, rule=c0)
r_mem = gen(tr6, rule=EE.MemAware(0.0, s["risk_q"]["50"], "q50"))
r_rv = gen(tr6, rule=PI.RandomVeto(0.0, 0.5))
x1 = lambda rs: sum(e == 1 for x in rs for e in x["exits"][1:]) / sum(len(x["exits"]) - 1 for x in rs)
assert x1(r_base) == 1.0 and x1(r_mem) < 1.0 and x1(r_rv) < 1.0
assert sig(gen(tr6, rule=PI.RandomVeto(0.0, 0.5))) == sig(r_rv)
print(f"T6 ok: risk head fitted {s['corr_all']=}; loop-1 exit share: conf {x1(r_base):.2f}, memq50 {x1(r_mem):.2f}, "
      f"random veto 50% {x1(r_rv):.2f} (deterministic)")

# T7: late entry is EXACT when the entry state is the true loop-3 input (mixed oracle cache == full teacher)
mm = model.model
_, ids, am, gb, gt = tf_batch(r5)
pos = (am.long().cumsum(-1) - 1).clamp(min=0)
full, _ = PI._masks(model, am)
with torch.no_grad():
    h = mm.embed_tokens(ids); pe = mm.rotary_emb(h, pos)
    for k in range(2):
        for layer in mm.layers[:L]:
            h = layer(h, attention_mask=full, position_ids=pos, past_key_value=KT._PassCache(), use_cache=True,
                      cache_position=None, position_embeddings=pe, current_ut=k)
        h = mm.norm(h)
h2_true = h.clone()
class Oracle(torch.nn.Module):
    def forward(self, e): return h2_true
o = PI.late_entry_pass(model, ids, am, gb, gt, adapter=Oracle())
assert torch.allclose(o["zl"], o["z"][-1], atol=1e-4), float((o["zl"] - o["z"][-1]).abs().max())
o0 = PI.late_entry_pass(model, ids, am, gb, gt, adapter=PI.EntryAdapter(Hd))
assert not torch.allclose(o0["zl"], o["z"][-1], atol=1e-2)
print("T7 ok: late entry with the true loop-3 input reproduces the full-depth logits exactly (mixed oracle cache)")

# T8: linear entry fit, adapter training (grads reach the adapter only), diagnostic eval
ad = PI.fit_linear_entry(model, tok, [f1], Hd, val_frac=0.25, n_batches=3, seqs=2, log=lambda m: None)
o1 = PI.late_entry_pass(model, ids, am, gb, gt, adapter=ad)
lin_kl = float(PI._kl(o1["z"][-1], o1["zl"]).mean()); zero_kl = float(PI._kl(o0["z"][-1], o0["zl"]).mean())
ad2, hist = PI.train_entry_adapter(model, tok, [f1], ad, d / "ad.pt", steps=3, seqs=2, lr=1e-3, val_frac=0.25,
                                   eval_every=3, n_val_batches=2, log=lambda m: None)
assert all(p.grad is None for p in model.parameters()) and (d / "ad.pt").exists()
res = PI.late_entry_eval(model, tok, [f1], {"lin": ad, "mlp": ad2}, val_frac=0.25, seqs=2)
assert set(res["agree_full"]) == {"EE1", "EE2", "EE3", "LE_lin", "LE_mlp"} and "EE2_vs_LE_mlp" in res
x = res["EE2_vs_LE_mlp"]; assert abs(x["both"] + x["only_EE2"] + x["only_LE"] + x["neither"] - 1) < 1e-3
print(f"T8 ok: linear entry KL {lin_kl:.3f} (zero-init adapter {zero_kl:.3f}); adapter trained {hist['best']}; "
      f"diag {res['agree_full']}")
shutil.rmtree(d, ignore_errors=True)
print("ALL RUN 022 TESTS PASSED")
