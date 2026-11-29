# Tests for kv_translator.shrink_translator (Run 018) on a tiny random Ouro (CPU).
import sys, shutil
from pathlib import Path
P = Path.home() / "p"; sys.path.insert(0, str(P / "03_src"))
import torch
from ouro_utils import load_ouro
import early_exit as EE, kv_translator as KT
tok, model = load_ouro("Ouro-tiny-w", dtype=torch.float32, device="cpu")
with torch.no_grad():
    for n, p in model.named_parameters():
        if p.dim() == 2 and "embed" not in n and "lm_head" not in n: p.mul_(4)
c = model.config; L, kv, H = c.num_hidden_layers, c.num_key_value_heads * c.head_dim, c.hidden_size
d = P / "tmp_shrink"; shutil.rmtree(d, ignore_errors=True); d.mkdir()
torch.manual_seed(1)
base = KT.KVTranslator(L, 4, H, kv, rank=16, name="b")
with torch.no_grad(): base.up.normal_(0, 0.3); base.b1.normal_(0, 0.1); base.b2.normal_(0, 0.05)
KT.save_translator(base, d / "b.pt"); base = KT.load_translator(d / "b.pt")[0]
N = 7; kr, vr, h = torch.randn(N, kv), torch.randn(N, kv), torch.randn(N, H)
def out(tr, l, p): return torch.cat(tr._delta_one(l, p, kr, vr, h), -1)
# S0: same rank + same inputs -> identical (up to bf16 storage of the copy)
t0 = KT.shrink_translator(d / "b.pt", d / "s0.pt", "s0"); t0 = KT.load_translator(d / "s0.pt")[0]
for l in range(L):
    for p in range(6): assert torch.allclose(out(t0, l, p), out(base, l, p), atol=1e-6)
print("S0 ok: no cut -> identical to the base translator")
# S1: no h input == base with the h rows of down zeroed
t1 = KT.shrink_translator(d / "b.pt", d / "s1.pt", "s1", use_h=False); t1 = KT.load_translator(d / "s1.pt")[0]
assert t1.down.shape[2] == 2 * kv and not t1.use_h
ref = KT.load_translator(d / "b.pt")[0]
with torch.no_grad(): ref.down[:, :, 2 * kv:] = 0
for l in range(L):
    for p in range(6): assert torch.allclose(out(t1, l, p), out(ref, l, p), atol=1e-5)
print("S1 ok: use_h=False == base with h rows of down removed")
# S2: rank cut == base with the dropped units' up rows zeroed (and their GELU output removed)
t2 = KT.shrink_translator(d / "b.pt", d / "s2.pt", "s2", rank=6); t2 = KT.load_translator(d / "s2.pt")[0]
imp = base.down.norm(dim=2) * base.up.norm(dim=3)
keep = imp.topk(6, dim=-1).indices
ref = KT.load_translator(d / "b.pt")[0]
with torch.no_grad():
    m = torch.zeros_like(imp, dtype=torch.bool).scatter_(-1, keep, True)
    ref.up[~m] = 0
for l in range(L):
    for p in range(6): assert torch.allclose(out(t2, l, p), out(ref, l, p), atol=1e-5)
print("S2 ok: rank 16 -> 6 keeps the 6 most important units per (layer, pair) exactly")
# S3: tiny (rank cut + no h) runs in the engine and the e2e trainer path; params shrink as expected
t3 = KT.shrink_translator(d / "b.pt", d / "s3.pt", "s3", rank=6, use_h=False); t3 = KT.load_translator(d / "s3.pt")[0]
class R:
    name = "argmod"
    def __call__(self, f, k): return (f["arg"] % 4) <= k
res, _ = EE.ee_generate(model, tok, ["Question: 2+3?\nAnswer:", "def f(x):\n"], 12, [], R(), cache_mode="full", K=4,
                        translator=t3, log_features=False)
assert all(r["n_new"] > 0 for r in res)
nb, n3 = sum(p.numel() for p in base.parameters()), sum(p.numel() for p in t3.parameters())
print(f"S3 ok: tiny translator generates; params {nb} -> {n3}")
# S4: Ouro-1.4B cost table (MACs per (layer, pair) and loop-equivalents for a token stopping after loop 1)
loop = 1.233e9 / 24
for nm, r, uh in [("v5 (r256, h)", 256, True), ("r64 (h)", 64, True), ("noh (r256)", 256, False), ("tiny (r64, no h)", 64, False)]:
    din = 2 * 2048 + (2048 if uh else 0); mac = din * r + r * 4096
    print(f"  {nm:18s} {mac / 1e6:5.2f}M MACs/pair -> loop-1 exit +{3 * mac / loop:.3f} loop; params {24 * 6 * (din * r + r + r * 4096 + 4096) / 1e6:.0f}M")
shutil.rmtree(d, ignore_errors=True)
print("ALL SHRINK TESTS PASSED")
