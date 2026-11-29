import sys, json, shutil, importlib.util
from pathlib import Path
P = Path.home() / "p"; sys.path.insert(0, str(P / "03_src"))
import torch
from ouro_utils import load_ouro
import early_exit as EE, kv_translator as KT
import prompts as PR

tok, model = load_ouro("Ouro-tiny-w", dtype=torch.float32, device="cpu")
with torch.no_grad():
    for n, p in model.named_parameters():
        if p.dim() == 2 and "embed" not in n and "lm_head" not in n: p.mul_(4)
c = model.config; L, K = c.num_hidden_layers, 4; kv = c.num_key_value_heads * c.head_dim

# V1: rule names
assert EE.Confidence(0.9).name == "conf0.9" and EE.Confidence(0.9, 2).name == "conf0.9min2"
print("V1 ok: names conf0.9 / conf0.9min2")

# V2: engine output identical to the v1 code (copy-forward, oracle, random translator)
spec = importlib.util.spec_from_file_location("ee_v1", P / "03_src_v1" / "early_exit.py"); EO = importlib.util.module_from_spec(spec); spec.loader.exec_module(EO)
class R:
    name = "argmod"
    def __call__(self, f, k): return (f["arg"] % 4) <= k
torch.manual_seed(1)
trR = KT.KVTranslator(L, K, c.hidden_size, kv, rank=8, name="trR")
with torch.no_grad(): trR.up.normal_(0, 0.3)
prompts = ["Question: Tom has 3 apples and buys 5 more. How many?\nAnswer:", "def add(a, b):\n"]
for kw in [dict(cache_mode="full"), dict(cache_mode="full", oracle_kv=True), dict(cache_mode="full", translator=trR), dict(cache_mode="shared")]:
    a = [(x["text"], x["exits"]) for x in EE.ee_generate(model, tok, prompts, 16, [], R(), K=K, log_features=False, **kw)[0]]
    b = [(x["text"], x["exits"]) for x in EO.ee_generate(model, tok, prompts, 16, [], R(), K=K, log_features=False, **kw)[0]]
    assert a == b, kw
print("V2 ok: engine identical to v1 code (full, oracle, translator, shared)")

# V3: importance weights
rows = [json.loads(l) for l in open(P / "04_data/processed/translator/translator_train_prompts.jsonl")]
for b_ in PR.BENCHES.values(): b_["max_new"] = 20
out = P / "tmp_v2"; shutil.rmtree(out, ignore_errors=True); out.mkdir()
sel = [r for r in rows if r["bench"] == "gsm8k"][:12] + [r for r in rows if r["bench"] == "mbpp"][:8]
KT.generate_train_data(model, tok, sel, out / "gen.jsonl", max_batch=4, log=lambda m: None)
g = [json.loads(l) for l in open(out / "gen.jsonl")]
import random
batches = [KT._batch_tensors(g[i:i + 4], tok.pad_token_id, "cpu", 1, random.Random(0))[:2] for i in range(0, 8, 4)]
wK, wV = KT.importance_weights(model, batches)
assert wK.shape == (K, L, kv) and wV.shape == (L, kv) and torch.isfinite(wK).all() and torch.isfinite(wV).all()
assert torch.allclose(wK.mean(-1), torch.ones(K, L), atol=1e-4) and torch.allclose(wV.mean(-1), torch.ones(L), atol=1e-4)
assert not torch.allclose(wK[0], wK[3]), "loop-0 and loop-3 query weights should differ"
# reference for one (loop, layer): q_proj output energy computed by hand via a hook that records raw outputs
rec = []
hk = model.model.layers[1].self_attn.q_proj.register_forward_hook(lambda m, i, o: rec.append(o.detach().clone()))
for ids, am in batches:
    one = torch.zeros(1, dtype=torch.long); KT.capture_loop_kv(model, ids, am, one, one + ids.shape[1] - 1)
hk.remove()
D = c.head_dim; H = c.num_attention_heads
assert len(rec) == K * len(batches), len(rec)
ref = torch.zeros(H, D // 2); n = 0
for bi, (ids, am) in enumerate(batches):
    q = rec[bi * K + 2][am].view(-1, H, D)            # loop index 2 (third call of this layer in each batch)
    ref += (q[..., :D // 2] ** 2 + q[..., D // 2:] ** 2).sum(0); n += int(am.sum())
ref = torch.cat([ref, ref], -1).reshape(-1) / n; ref = ref / ref.mean()
assert torch.allclose(ref, wK[2, 1], atol=1e-4), float((ref - wK[2, 1]).abs().max())
Wo = model.model.layers[0].self_attn.o_proj.weight
refv = (Wo ** 2).sum(0); refv = refv / refv.mean()
assert torch.allclose(refv, wV[0], atol=1e-5)
print(f"V3 ok: importance weights (K spread {float(wK.max()):.2f}, V spread {float(wV.max()):.2f}) match hand-computed reference for loop 3 / layer 2 and o_proj")

# V4: weighted error of an untrained translator == 1.0 exactly
tr0 = KT.KVTranslator(L, K, c.hidden_size, kv, rank=8)
ids, am, sb, st = KT._batch_tensors(g[:4], tok.pad_token_id, "cpu", 64, random.Random(0))
Kc, Vc, Hc = KT.capture_loop_kv(model, ids, am, sb, st)
r, _ = KT.rel_errors(tr0, Kc, Vc, Hc, wK=wK, wV=wV)
assert all(abs(a - 1) < 1e-6 and abs(b - 1) < 1e-6 for a, b in r.values()), r
print("V4 ok: untrained translator = copy-forward (weighted error exactly 1.0)")

# V5: v2 training runs, weighted loss decreases, history has both metrics, save/load, name
tr, hist = KT.train_translator(model, tok, out / "gen.jsonl", out / "tr2.pt", rank=8, epochs=25, seqs_per_step=4, tokens_per_step=64,
                               lr=3e-3, val_frac=0.2, log=lambda m: None, eval_every=10**9, loss="weighted", n_weight_batches=3)
v0, v1 = hist["val"][0], hist["val"][-1]
assert tr.name == "tr2_r8w" and set(v0) >= {"mse", "weighted"} and hist["loss"] == "weighted"
tl = [h["loss"] for h in hist["train"]]; assert tl[-1] < tl[0], tl
print("V5 ok: v2 trains; train loss", tl[0], "->", tl[-1], "| val weighted 1->2:", v0["weighted"]["1->2"], "->", v1["weighted"]["1->2"])
tr2, extra = KT.load_translator(out / "tr2.pt"); assert extra["loss"] == "weighted" and tr2.name == "tr2_r8w"

# V6: min-2 rule end to end through run_ee_plan with the v2 translator: no token ever exits at loop 1
s = EE.run_ee_plan("runV", model, tok, [("gsm8k", EE.Confidence(1e-9, min_loops=2), "full", {"translator": tr2})], out, limit=3, max_batch=2)
assert "gsm8k__full_conf1e-09min2_tr2_r8w" in s, sorted(s)
recs = [json.loads(l) for l in open(out / "runV/generations/gsm8k__full_conf1e-09min2_tr2_r8w.jsonl")]
assert all(r["exit_hist"][0] == 0 for r in recs) and all(r["exit_hist"][1] > 0 for r in recs), [r["exit_hist"] for r in recs]
print("V6 ok: conf..min2 never exits at loop 1, exits at loop 2 instead; tag", sorted(s))
shutil.rmtree(out)
print("ALL V2 TESTS PASSED")
