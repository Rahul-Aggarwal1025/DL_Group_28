# CPU smoke test (tiny random Ouro, CPU). Paths assume the workspace layout; kept here as a record of what was verified.
import sys, json, importlib, copy, random
from pathlib import Path
P = Path.home() / "p"
sys.path.insert(0, str(P / "03_src"))
import torch
torch.manual_seed(0)
from ouro_utils import load_ouro
import early_exit as EE
import kv_translator as KT

tok, model = load_ouro("Ouro-tiny-w", dtype=torch.float32, device="cpu")
# make loops differ more than a 0.02-std random init would
with torch.no_grad():
    for n, p in model.named_parameters():
        if p.dim() == 2 and "embed" not in n and "lm_head" not in n: p.mul_(4)
c = model.config; L, K = c.num_hidden_layers, 4
class ArgRule:
    name = "argmod"
    def __call__(self, f, k): return (f["arg"] % 4) <= k        # deterministic mixed exit loops
rule = ArgRule()
prompts = ["Question: Tom has 3 apples and buys 5 more. How many?\nAnswer:", "def add(a, b):\n", "Hello world, this is a test of"]

def gen(mod, **kw):
    torch.manual_seed(0)
    r, lc = mod.ee_generate(model, tok, prompts, 20, [], rule, K=K, log_features=False, **kw)
    return [(x["text"], x["exits"]) for x in r]

# ---- T1: unchanged behaviour without translator (vs original engine)
sys.path.insert(0, str(P / "03_src_orig")); spec = importlib.util.spec_from_file_location("ee_orig", P / "03_src_orig" / "early_exit.py")
EO = importlib.util.module_from_spec(spec); spec.loader.exec_module(EO)
for mode, orc in [("shared", False), ("full", False), ("full", True)]:
    a, b = gen(EE, cache_mode=mode, oracle_kv=orc), gen(EO, cache_mode=mode, oracle_kv=orc)
    assert a == b, (mode, orc); 
ex = sum(gen(EE, cache_mode="full")[0][1], []) if False else [e for _, es in gen(EE, cache_mode="full") for e in es]
print("T1 ok: new engine == original (shared, full, oracle) | exit hist", [ex.count(k) for k in range(1, 5)])

# ---- T2: zero-init translator == copy-forward exactly
tr0 = KT.KVTranslator(L, K, c.hidden_size, c.num_key_value_heads * c.head_dim, rank=8, name="tr0")
assert gen(EE, cache_mode="full", translator=tr0) == gen(EE, cache_mode="full"); print("T2 ok: zero-init translator == copy-forward")
assert gen(EE, cache_mode="full", translator=tr0, oracle_kv=True) == gen(EE, cache_mode="full", oracle_kv=True); print("T2b ok: oracle ignores translator")

# ---- T3: rope round trip
k = torch.randn(2, 4, 5, 16); pos = torch.arange(5).view(1, 5).expand(2, 5) + 7
cos, sin = model.model.rotary_emb(k, pos)
assert torch.allclose(KT.unrope(KT.rope(k, cos, sin), cos, sin), k, atol=1e-5)
q = torch.randn_like(k); from importlib import import_module
mo = sys.modules[type(model).__module__]
_, ke = mo.apply_rotary_pos_emb(q, k, cos, sin); assert torch.allclose(KT.rope(k, cos, sin), ke, atol=1e-6)
print("T3 ok: rope/unrope match Ouro's apply_rotary_pos_emb")

# ---- record caches from the engine
caches = []
class RecCache(EE.LoopCache):
    def __init__(self, *a, **kw): super().__init__(*a, **kw); caches.append(self)
EE.LoopCache = RecCache


# ---- T4: capture_loop_kv (training data) == true per-loop K/V the engine writes in oracle mode
def emitted(r):
    return [lg["arg"][e - 1] for lg, e in zip(r["log"], r["exits"])]
caches.clear(); torch.manual_seed(0)
res, _ = EE.ee_generate(model, tok, prompts, 20, [], rule, cache_mode="full", K=K, log_features=True, oracle_kv=True)
cache = caches[-1]; G = cache.gen_len
rows = [b for b in range(len(prompts)) if res[b]["n_new"] == 20]
enc = tok(prompts, return_tensors="pt", padding=True); ids0, am0 = enc["input_ids"], enc["attention_mask"].bool()
B, T0 = ids0.shape
ids = torch.cat([ids0, torch.tensor([emitted(res[b])[:G] for b in range(B)])], 1)
am = torch.cat([am0, torch.ones(B, G, dtype=torch.bool)], 1)
sb = torch.tensor([b for b in rows for t in range(G)]); st = torch.tensor([T0 + t for b in rows for t in range(G)])
Kc, Vc, Hc = KT.capture_loop_kv(model, ids, am, sb, st)
n_real = am0.long().sum(-1)
pos = torch.stack([n_real[b] + torch.arange(G) for b in rows])
cos, sin = model.model.rotary_emb(Kc, pos)
mk = mv = 0.0
for k in range(K):
    for l in range(L):
        gk, gv = cache.gen[(k, l)]
        gk = KT.unrope(gk[rows], cos, sin).permute(0, 2, 1, 3).reshape(len(rows) * G, -1)
        gv = gv[rows].permute(0, 2, 1, 3).reshape(len(rows) * G, -1)
        mk = max(mk, float((gk - Kc[k, l]).abs().max() / gk.abs().max())); mv = max(mv, float((gv - Vc[k, l]).abs().max() / gv.abs().max()))
assert mk < 1e-4 and mv < 1e-4, (mk, mv)
print(f"T4 ok: training capture == engine's true per-loop K/V (max rel diff K {mk:.1e}, V {mv:.1e}) over {len(rows)}x{G} tokens, {K} loops, {L} layers")
# copy-forward error is real (sanity: loops differ)
d = float(((Kc[3] - Kc[0]).pow(2).sum() / Kc[3].pow(2).sum()).sqrt()); print(f"   loop1 vs loop4 key rel diff {d:.2f}")

# ---- T5: inference-form translate() == training-form deltas() (what is written into the cache at skipped loops)
torch.manual_seed(1)
tr = KT.KVTranslator(L, K, c.hidden_size, c.num_key_value_heads * c.head_dim, rank=8, name="trR")
with torch.no_grad():
    tr.up.normal_(0, 0.3); tr.b2.normal_(0, 0.05)
hist = []
class RecCache2(EE.LoopCache):
    def __init__(self, *a, **kw): super().__init__(*a, **kw); caches.append(self)
    def commit(self, exit_loop, n_computed):
        hist.append((exit_loop.clone(), self.h_exit.clone() if self.h_exit is not None else None, n_computed)); super().commit(exit_loop, n_computed)
EE.LoopCache = RecCache2
caches.clear(); torch.manual_seed(0)
res_t, _ = EE.ee_generate(model, tok, prompts, 20, [], rule, cache_mode="full", K=K, log_features=True, translator=tr)
EE.LoopCache = RecCache
cache = caches[-1]
res_c, _ = EE.ee_generate(model, tok, prompts, 20, [], rule, cache_mode="full", K=K, log_features=False)
changed = sum(a["text"] != b["text"] for a, b in zip(res_t, res_c))
n_real = am0.long().sum(-1); worst, n_checked = 0.0, 0
for t, (ex, h, nc) in enumerate(hist):
    for b in range(B):
        e = int(ex[b])
        posb = (n_real[b] + t).view(1, 1)
        cs, sn = model.model.rotary_emb(Kc, posb)
        for l in range(L):
            src_k = cache.gen[(e, l)][0][b:b + 1, :, t:t + 1]; src_v = cache.gen[(e, l)][1][b:b + 1, :, t:t + 1]
            kr = KT.unrope(src_k, cs, sn).permute(0, 2, 1, 3).reshape(1, -1); vr = src_v.permute(0, 2, 1, 3).reshape(1, -1)
            for k in range(e + 1, K):
                dk, dv = tr.deltas(tr.pidx[(e, k)], kr[None], vr[None], h[b:b + 1], layers=slice(l, l + 1))
                exp_k = KT.rope((kr + dk[0]).view(1, 1, -1, c.head_dim).permute(0, 2, 1, 3), cs, sn)
                exp_v = (vr + dv[0]).view(1, 1, -1, c.head_dim).permute(0, 2, 1, 3)
                got_k = cache.gen[(k, l)][0][b:b + 1, :, t:t + 1]; got_v = cache.gen[(k, l)][1][b:b + 1, :, t:t + 1]
                worst = max(worst, float((got_k - exp_k).abs().max()), float((got_v - exp_v).abs().max())); n_checked += 1
assert worst < 1e-4, worst
print(f"T5 ok: cache at skipped loops == training-form prediction (max abs diff {worst:.1e}, {n_checked} checks); "
      f"translator changed {changed}/{B} outputs vs copy-forward")
