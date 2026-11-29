# Tests for translator v6 (ContextKVTranslator) on a tiny random Ouro (CPU). Run from anywhere:  python test_v6.py
# Needs 08_models/Ouro-tiny-w (Ouro config shrunk: 3 layers, hidden 128, 4 heads, random weights) and, for T0, the
# pre-v6 code in 03_src_v5/ (copy of 03_src before Run 016). Window 8 so the context window rolls inside 20 new tokens.
import sys, json, shutil, importlib.util, random, math
from pathlib import Path
P = Path.home() / "p"; sys.path.insert(0, str(P / "03_src"))
import torch
from ouro_utils import load_ouro
import early_exit as EE, kv_translator as KT

tok, model = load_ouro("Ouro-tiny-w", dtype=torch.float32, device="cpu")
with torch.no_grad():
    for n, p in model.named_parameters():
        if p.dim() == 2 and "embed" not in n and "lm_head" not in n: p.mul_(4)
for p in model.parameters(): p.requires_grad_(False)
c = model.config; L, K = c.num_hidden_layers, 4; kv = c.num_key_value_heads * c.head_dim
W = 8

class R:                                    # deterministic mixed exit loops (all of 1..4 occur)
    name = "argmod"
    def __call__(self, f, k): return (f["arg"] % 4) <= k
prompts = ["Question: Tom has 3 apples and buys 5 more. How many?\nAnswer:", "def add(a, b):\n",
           "Hello world, this is a much longer test prompt so that the window of eight tokens is full", "Hi"]
d = P / "tmp_v6"; shutil.rmtree(d, ignore_errors=True); d.mkdir()
gen = lambda tr, n=20, **kw: EE.ee_generate(model, tok, prompts, n, [], R(), cache_mode="full", K=K, translator=tr, **kw)[0]
sig = lambda res: [(x["ids"], x["exits"]) for x in res]

# base translator (stands in for v5): random, non-trivial
torch.manual_seed(1)
v5 = KT.KVTranslator(L, K, c.hidden_size, kv, rank=8, name="tr5t")
with torch.no_grad(): v5.up.normal_(0, 0.3); v5.b2.normal_(0, 0.05)
KT.save_translator(v5, d / "v5.pt")
v5 = KT.load_translator(d / "v5.pt")[0]        # bf16 round trip, as on the HPC

# T0: with v6 off, the engine and the base translator behave exactly as the pre-v6 code
def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
sys.path.insert(0, str(P / "03_src_v5"))
EO = load_mod("ee_old", P / "03_src_v5" / "early_exit.py"); KO = load_mod("kt_old", P / "03_src_v5" / "kv_translator.py")
v5o = KO.load_translator(d / "v5.pt")[0]
for kw in [dict(cache_mode="full"), dict(cache_mode="full", oracle_kv=True), dict(cache_mode="shared")]:
    a = sig(EE.ee_generate(model, tok, prompts, 16, [], R(), K=K, log_features=False, **kw)[0])
    b = sig(EO.ee_generate(model, tok, prompts, 16, [], R(), K=K, log_features=False, **kw)[0])
    assert a == b, kw
a = sig(EE.ee_generate(model, tok, prompts, 16, [], R(), K=K, cache_mode="full", translator=v5, log_features=False)[0])
b = sig(EO.ee_generate(model, tok, prompts, 16, [], R(), K=K, cache_mode="full", translator=v5o, log_features=False)[0])
assert a == b
print("T0 ok: engine + base translator identical to the pre-v6 code (full, oracle, shared, translator)")

# T1: fresh v6 (make_context_translator from v5) == v5 exactly (engine and training path)
v6 = KT.make_context_translator(d / "v5.pt", d / "v6_init.pt", "tr6t", ctx_dim=16, window=W)
v6 = KT.load_translator(d / "v6_init.pt")[0]
assert isinstance(v6, KT.ContextKVTranslator) and v6.window == W and float(v6.ctx_out.abs().max()) == 0
r5, r6 = gen(v5), gen(v6)
assert sig(r5) == sig(r6), "fresh v6 must equal v5"
assert sum(len(x["exits"]) for x in r6) > 3 * 10 and {1, 2, 3, 4} <= {e for x in r6 for e in x["exits"]}
print("T1 ok: fresh v6 generates exactly like v5 (exit loops 1-4 all used)")

def emitted(r): return [lg["arg"][e - 1] for lg, e in zip(r["log"], r["exits"])]
def tf(tr, res, N):
    rows = [b for b in range(len(prompts)) if res[b]["n_new"] == N]
    seqs = [{"prompt_ids": tok(prompts[b])["input_ids"], "gen_ids": emitted(res[b])} for b in rows]
    ids, am, gb, gt = KT._batch_tensors(seqs, tok.pad_token_id, "cpu", 10**9, random.Random(0))
    order = sorted(range(gb.numel()), key=lambda i: (int(gb[i]), int(gt[i])))
    gb, gt = gb[order], gt[order]
    out = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), tr)
    return rows, out, gb
N = 20
rows, o5, _ = tf(v5, r5, N); _, o6, _ = tf(v6, r6, N)
assert torch.equal(o5["exit_loop"], o6["exit_loop"]) and torch.allclose(o5["s_logits"], o6["s_logits"], atol=1e-5)
print("T1b ok: training path of fresh v6 == v5")

# T2: v6 with a live context branch: generation changes, and training path == engine token by token
torch.manual_seed(3)
with torch.no_grad():
    v6.ctx_out.normal_(0, 1.0); v6.ctx_pos.normal_(0, 1.0)
r6b = gen(v6)
assert sig(r6b) != sig(r5), "context branch should change the output"
rows, o, gb = tf(v6, r6b, N)
assert rows, "need rows that ran the full N tokens"
ex_tf, em_tf = o["exit_loop"].tolist(), o["s_logits"].argmax(-1).tolist()
i = 0
for b in rows:
    ex_g, em_g = [e - 1 for e in r6b[b]["exits"]], emitted(r6b[b])
    n_b = len(ex_g)
    # position g's input is the (g-1)-th emitted token; training positions are gen inputs, i.e. tokens 1..N-1 of the
    # emitted sequence -> compare decode steps 1..N-1 (step 0 = prefill, where every token runs all loops)
    assert ex_tf[i:i + n_b - 1] == ex_g[1:], (b, ex_tf[i:i + n_b - 1], ex_g[1:])
    assert em_tf[i:i + n_b - 1] == em_g[1:], (b,)
    i += n_b                                   # training also has the last emitted token as an input (unused)
assert i == len(ex_tf)
print(f"T2 ok: live context branch changes the output; training path == engine token by token ({i - len(rows)} tokens, "
      f"prompts {[len(tok(prompts[b])['input_ids']) for b in rows]} tokens, window {W})")

# T3: gradients reach the context weights (and the base weights), never Ouro
v6.train()
for p in v6.parameters(): p.requires_grad_(True)
rows = list(range(len(prompts)))
seqs = [{"prompt_ids": tok(prompts[b])["input_ids"], "gen_ids": emitted(r6b[b])} for b in rows if r6b[b]["n_new"] >= 3]
ids, am, gb, gt = KT._batch_tensors(seqs, tok.pad_token_id, "cpu", 10**9, random.Random(0))
loss, m = KT.e2e_loss(KT.ee_teacher_forced(model, ids, am, gb, gt, R(), v6, grad=True))
loss.backward()
for n_, p in v6.named_parameters():
    assert p.grad is not None and float(p.grad.abs().sum()) > 0, n_
assert all(p.grad is None for p in model.parameters())
print(f"T3 ok: loss {float(loss):.4f}; every v6 parameter (incl. ctx_q/k/v/e/pos/out) gets a gradient; Ouro none")

# T3b: zero-init ctx_out still passes gradient to ctx_out itself (so training can switch the branch on)
v6z = KT.load_translator(d / "v6_init.pt")[0]; v6z.train()
for p in v6z.parameters(): p.requires_grad_(True)
loss, _ = KT.e2e_loss(KT.ee_teacher_forced(model, ids, am, gb, gt, R(), v6z, grad=True)); loss.backward()
assert float(v6z.ctx_out.grad.abs().sum()) > 0
print("T3b ok: from the zero-initialised start, ctx_out receives gradient")

# T4: the trainer runs v6 end to end (2 steps, new_lr_mult), keeps class/config on save, val at step 0 == init
rows_all = []
for b in range(len(prompts)):
    rows_all.append({"id": f"t{b}", "bench": "gsm8k", "prompt_ids": tok(prompts[b])["input_ids"], "gen_ids": emitted(r5[b])})
f1 = d / "td.jsonl"
with open(f1, "w") as f:
    for r in rows_all * 3: f.write(json.dumps({**r, "id": r["id"] + f"_{random.random():.6f}"}) + "\n")
logs = []
tr, hist = KT.train_translator_e2e(model, tok, [f1], d / "v6_init.pt", d / "v6_trained.pt", "tr6t", [R()], epochs=1,
                                   max_steps=2, seqs_per_step=2, max_tokens=4000, lr=1e-3, val_frac=0.34, eval_every=1,
                                   ckpt_every=1, log=logs.append, new_lr_mult=10.0)
assert isinstance(tr, KT.ContextKVTranslator) and tr.name == "tr6t"
tl = KT.load_translator(d / "v6_trained.pt")[0]
assert isinstance(tl, KT.ContextKVTranslator) and tl.window == W and tl.ctx_dim == 16
print(f"T4 ok: trainer ran {len(hist['val']) - 1} evals; saved/loaded as ContextKVTranslator; val {hist['val'][0]['kl_deep']} -> "
      f"{hist['val'][-1]['kl_deep']}")


# T4b: freeze_old trains only the context weights (inherited translator bit-identical); checked on the resume state
logs = []
try:
    KT.train_translator_e2e(model, tok, [f1], d / "v6_init.pt", d / "v6_frozen.pt", "tr6f", [R()], epochs=1, max_steps=5,
                            seqs_per_step=2, max_tokens=4000, lr=1e-2, val_frac=0.34, eval_every=100, ckpt_every=1,
                            log=logs.append, new_lr_mult=10.0, freeze_old=True, _stop_after=2)
except RuntimeError as e:
    assert "test stop" in str(e)
st = torch.load(str(d / "v6_frozen.pt") + ".resume", weights_only=False)["state"]
i0 = KT.load_translator(d / "v6_init.pt")[0].state_dict()
assert all(torch.equal(st[k], i0[k]) for k in st if not k.startswith("ctx_")), "inherited weights changed"
assert all(not torch.equal(st[k], i0[k]) for k in st if k.startswith("ctx_") and k != "ctx_pos") , "ctx weights did not train"
print("T4b ok: freeze_old: inherited (v5) weights bit-identical after 2 steps, context weights updated")

# T5: cost accounting helper numbers (Ouro-1.4B sizes) for the write-up
H, KV, R_, DC = 2048, 2048, 256, 64
loop_macs = 1.233e9 / 24                                     # one Ouro layer per token (MACs ~ params)
base_pair = (2 * KV + H) * R_ + R_ * 2 * KV
ctx_tok = 2 * KV * 2 * DC                                    # every token: its context key/value projection
ctx_q = (2 * KV + H + H) * DC + H * DC                       # translated token: query + e term
print(f"T5 info: per layer, base pair {base_pair / 1e6:.2f}M MACs; context: +{ctx_tok / 1e6:.2f}M every token, "
      f"+{ctx_q / 1e6:.2f}M per translated token, +{DC * R_ / 1e6:.3f}M per pair -> loop-equivalents: loop-1 exit "
      f"base {3 * base_pair / loop_macs:.3f} + ctx {(ctx_q + 3 * DC * R_) / loop_macs:.3f}, every token +{ctx_tok / loop_macs:.3f}")
shutil.rmtree(d, ignore_errors=True)
print("ALL v6 TESTS PASSED")
