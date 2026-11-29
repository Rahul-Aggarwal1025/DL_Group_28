import sys, json, shutil, importlib.util, random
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
for p in model.parameters(): p.requires_grad_(False)
c = model.config; L, K = c.num_hidden_layers, 4; kv = c.num_key_value_heads * c.head_dim

class R:                                    # deterministic mixed exit loops
    name = "argmod"
    def __call__(self, f, k): return (f["arg"] % 4) <= k
torch.manual_seed(1)
trR = KT.KVTranslator(L, K, c.hidden_size, kv, rank=8, name="trR")
with torch.no_grad(): trR.up.normal_(0, 0.3); trR.b2.normal_(0, 0.05)
prompts = ["Question: Tom has 3 apples and buys 5 more. How many?\nAnswer:", "def add(a, b):\n", "Hello world, this is a test of"]

# E0: engine unchanged vs the v2 code when the new options are off
spec = importlib.util.spec_from_file_location("ee_v2", P / "03_src_v2" / "early_exit.py"); EO = importlib.util.module_from_spec(spec); spec.loader.exec_module(EO)
for kw in [dict(cache_mode="full"), dict(cache_mode="full", oracle_kv=True), dict(cache_mode="full", translator=trR), dict(cache_mode="shared")]:
    a = [(x["text"], x["exits"]) for x in EE.ee_generate(model, tok, prompts, 16, [], R(), K=K, log_features=False, **kw)[0]]
    b = [(x["text"], x["exits"]) for x in EO.ee_generate(model, tok, prompts, 16, [], R(), K=K, log_features=False, **kw)[0]]
    assert a == b, kw
print("E0 ok: engine identical to v2 code (full, oracle, translator, shared)")

# E1: teacher-forced early exit (training path) == the generation engine, token by token
def emitted(r): return [lg["arg"][e - 1] for lg, e in zip(r["log"], r["exits"])]
N = 20
for label, tr in [("random translator", trR), ("copy-forward", None)]:
    res, _ = EE.ee_generate(model, tok, prompts, N, [], R(), cache_mode="full", K=K, log_features=True, translator=tr)
    rows = [b for b in range(len(prompts)) if res[b]["n_new"] == N]
    assert rows
    seqs = [{"prompt_ids": tok(prompts[b])["input_ids"], "gen_ids": emitted(res[b])} for b in rows]
    ids, am, gb, gt = KT._batch_tensors(seqs, tok.pad_token_id, "cpu", 10**9, random.Random(0))
    out = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), tr)
    ex, arg = (out["exit_loop"] + 1).tolist(), out["s_logits"].argmax(-1).tolist()
    n_chk, hist = 0, [0] * 4
    for i, b in enumerate(rows):
        em, exits = emitted(res[b]), res[b]["exits"]
        for j in range(N - 1):                       # position of gen token j predicts gen token j+1
            assert ex[i * N + j] == exits[j + 1], (label, b, j, ex[i * N + j], exits[j + 1])
            assert arg[i * N + j] == em[j + 1], (label, b, j)
            hist[exits[j + 1] - 1] += 1; n_chk += 1
    print(f"E1 ok ({label}): training path == engine on {n_chk} tokens (exit loops and emitted tokens); exit hist {hist}")

# E2: zero-init translator == copy-forward in the training path
tr0 = KT.KVTranslator(L, K, c.hidden_size, kv, rank=8)
a = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), tr0); b = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), None)
assert torch.equal(a["exit_loop"], b["exit_loop"]) and torch.allclose(a["s_logits"], b["s_logits"], atol=1e-5)
print("E2 ok: zero-init translator == copy-forward (training path)")

# E3: gradients reach the translator (and only it), finite and non-zero
tr = KT.KVTranslator(L, K, c.hidden_size, kv, rank=8)
loss, m = KT.e2e_loss(KT.ee_teacher_forced(model, ids, am, gb, gt, R(), tr, grad=True))
loss.backward()
g = tr.up.grad
assert g is not None and torch.isfinite(g).all() and float(g[:, tr.pidx[(0, 1)]].abs().sum()) > 0, "no gradient on pair 1->2"
assert all(p.grad is None for p in model.parameters())
print(f"E3 ok: loss {float(loss):.4f}, grad on translator finite/non-zero (|g| pair 1->2 = {float(g[:, tr.pidx[(0, 1)]].abs().sum()):.3g}); model has no grads | {m}")

# E4: end-to-end training lowers the validation KL to full depth
rows_ = [json.loads(l) for l in open(P / "04_data/processed/translator/translator_train_prompts.jsonl")]
for b_ in PR.BENCHES.values(): b_["max_new"] = 20
out_d = P / "tmp_v3"; shutil.rmtree(out_d, ignore_errors=True); out_d.mkdir()
sel = [r for r in rows_ if r["bench"] == "gsm8k"][:14] + [r for r in rows_ if r["bench"] == "mbpp"][:10]
KT.generate_train_data(model, tok, sel, out_d / "gen.jsonl", max_batch=4, log=lambda m: None)
KT.save_translator(KT.KVTranslator(L, K, c.hidden_size, kv, rank=8, name="tr2_r8w"), out_d / "init.pt")
lines = []
tr3, hist = KT.train_translator_e2e(model, tok, out_d / "gen.jsonl", out_d / "init.pt", out_d / "tr3.pt", "tr3_r8e", [R()], epochs=30,
                                    seqs_per_step=4, max_tokens=4000, lr=3e-3, val_frac=0.2, log=lines.append, eval_every=10**9)
v0, v1, cf = hist["val"][0], hist["val"][-1], hist["val_copy_forward"]
assert abs(v0["kl_deep"] - cf["kl_deep"]) < 1e-3, (v0, cf)           # zero-init start == copy-forward
assert v1["kl_deep"] < 0.9 * v0["kl_deep"], (v0, v1)
t2, extra = KT.load_translator(out_d / "tr3.pt"); assert t2.name == "tr3_r8e" and extra["loss"] == "e2e" and extra["init"] == "tr2_r8w"
print(f"E4 ok: e2e training: val KL to full depth {v0['kl_deep']} -> {v1['kl_deep']} (copy-forward {cf['kl_deep']}); "
      f"agreement on deep tokens {v0['agree_deep']} -> {v1['agree_deep']}; steps {extra['steps']}")

# E5: two-threshold rule
r = EE.Confidence(0.9, tau1=0.98); assert r.name == "conf0.9first0.98" and EE.Confidence(0.9).name == "conf0.9" and EE.Confidence(0.9, 2).name == "conf0.9min2"
f = {"p1": torch.tensor([0.95, 0.99, 0.5])}
assert r(f, 0).tolist() == [False, True, False] and r(f, 1).tolist() == [True, True, False]
a = [(x["text"], x["exits"]) for x in EE.ee_generate(model, tok, prompts, 12, [], EE.Confidence(1e-9, tau1=2.0), cache_mode="full", K=K, log_features=False)[0]]
b = [(x["text"], x["exits"]) for x in EE.ee_generate(model, tok, prompts, 12, [], EE.Confidence(1e-9, min_loops=2), cache_mode="full", K=K, log_features=False)[0]]
assert a == b
print("E5 ok: two-threshold rule (name, thresholds, tau1 > 1 == min_loops 2)")

# E6: contrast emission
a = EE.ee_generate(model, tok, prompts, 12, [], EE.Always(1), cache_mode="full", K=K, log_features=False, contrast=0.3)[0]
b = EE.ee_generate(model, tok, prompts, 12, [], EE.Always(1), cache_mode="full", K=K, log_features=False)[0]
assert [x["raw"] for x in a] == [x["raw"] for x in b]                 # exits at loop 1 are never contrasted
enc = tok(prompts[:1], return_tensors="pt"); i1, a1 = enc["input_ids"], enc["attention_mask"].bool()
one = torch.zeros(1, dtype=torch.long)
_, _, Hc = KT.capture_loop_kv(model, i1, a1, one, one + i1.shape[1] - 1)
z = model.lm_head(Hc[:, 0]).float(); z[:, 3] = float("-inf")
zc = z[3] + 0.3 * (z[3] - z[0]); zc[3] = float("-inf")
got = EE.ee_generate(model, tok, prompts[:1], 1, [], EE.Always(4), cache_mode="full", K=K, log_features=False, contrast=0.3)[0][0]["raw"]
assert got == tok.decode([int(zc.argmax())], skip_special_tokens=True), (got, int(zc.argmax()), int(z[3].argmax()))
n_diff = sum(x["raw"] != y["raw"] for x, y in zip(EE.ee_generate(model, tok, prompts, 12, [], EE.Always(4), cache_mode="full", K=K, log_features=False, contrast=3.0)[0],
                                                   EE.ee_generate(model, tok, prompts, 12, [], EE.Always(4), cache_mode="full", K=K, log_features=False)[0]))
s = EE.run_ee_plan("runC", model, tok, [("gsm8k", EE.Confidence(1e-9, min_loops=2), "full", {"contrast": 0.3, "translator": t2})], out_d, limit=2, max_batch=2)
assert "gsm8k__full_conf1e-09min2_tr3_r8e_cd0.3" in s, sorted(s)
rec = json.loads(open(out_d / "runC/generations/gsm8k__full_conf1e-09min2_tr3_r8e_cd0.3.jsonl").readline()); assert rec["contrast"] == 0.3
print(f"E6 ok: contrast emission matches hand-computed z4 + 0.3 (z4 - z1); strong contrast changes {n_diff}/3 outputs; tag + record field ok")
shutil.rmtree(out_d)
print("ALL V3 TESTS PASSED")
