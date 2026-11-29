# Tests for NativeMem (translator v7, Run 019) on a tiny random Ouro (CPU). Run from anywhere:  python test_v7.py
# Needs 08_models/Ouro-tiny-w (3 layers, hidden 128, 4 heads, random weights) and 03_src_base/ = 03_src before Run 019.
import sys, json, shutil, importlib.util, random
from pathlib import Path
P = Path.home() / "p"; sys.path.insert(0, str(P / "03_src"))
import torch
from ouro_utils import load_ouro
import early_exit as EE, kv_translator as KT, native_mem as NM

tok, model = load_ouro("Ouro-tiny-w", dtype=torch.float32, device="cpu")
with torch.no_grad():
    for n, p in model.named_parameters():
        if p.dim() == 2 and "embed" not in n and "lm_head" not in n: p.mul_(4)
for p in model.parameters(): p.requires_grad_(False)
c = model.config; L, K = c.num_hidden_layers, 4; kv = c.num_key_value_heads * c.head_dim; HID = c.hidden_size

class R:                                    # deterministic mixed exit loops (all of 1..4 occur)
    name = "argmod"
    def __call__(self, f, k): return (f["arg"] % 4) <= k
prompts = ["Question: Tom has 3 apples and buys 5 more. How many?\nAnswer:", "def add(a, b):\n",
           "Hello world, this is a much longer test prompt so that the window of eight tokens is full", "Hi"]
d = P / "tmp_v7"; shutil.rmtree(d, ignore_errors=True); d.mkdir()
gen = lambda tr, n=20, rule=None, **kw: EE.ee_generate(model, tok, prompts, n, [], rule or R(), cache_mode="full", K=K,
                                                     translator=tr, **kw)[0]
sig = lambda res: [(x["ids"], x["exits"]) for x in res]
def emitted(r): return [lg["arg"][e - 1] for lg, e in zip(r["log"], r["exits"])]

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
sys.path.insert(0, str(P / "03_src_base"))
EO = load_mod("ee_old", P / "03_src_base" / "early_exit.py"); KO = load_mod("kt_old", P / "03_src_base" / "kv_translator.py")

# T0: old translators / modes behave exactly as before Run 019 (engine + training path)
torch.manual_seed(1)
v5 = KT.KVTranslator(L, K, HID, kv, rank=8, name="tr5t")
with torch.no_grad(): v5.up.normal_(0, 0.3); v5.b2.normal_(0, 0.05)
KT.save_translator(v5, d / "v5.pt"); v5 = KT.load_translator(d / "v5.pt")[0]; v5o = KO.load_translator(d / "v5.pt")[0]
for kw in [dict(cache_mode="full"), dict(cache_mode="full", oracle_kv=True), dict(cache_mode="shared")]:
    a = sig(EE.ee_generate(model, tok, prompts, 16, [], R(), K=K, log_features=False, **kw)[0])
    b = sig(EO.ee_generate(model, tok, prompts, 16, [], R(), K=K, log_features=False, **kw)[0])
    assert a == b, kw
a = sig(EE.ee_generate(model, tok, prompts, 16, [], R(), K=K, cache_mode="full", translator=v5, log_features=False)[0])
b = sig(EO.ee_generate(model, tok, prompts, 16, [], R(), K=K, cache_mode="full", translator=v5o, log_features=False)[0])
assert a == b
r5 = gen(v5)
seqs = [{"prompt_ids": tok(prompts[b])["input_ids"], "gen_ids": emitted(r5[b])} for b in range(4)]
ids, am, gb, gt = KT._batch_tensors(seqs, tok.pad_token_id, "cpu", 10**9, random.Random(0))
for tr_new, tr_old in ((v5, v5o), (None, None)):
    on = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), tr_new); oo = KO.ee_teacher_forced(model, ids, am, gb, gt, R(), tr_old)
    assert torch.equal(on["exit_loop"], oo["exit_loop"]) and torch.allclose(on["s_logits"], oo["s_logits"], atol=1e-6)
    assert torch.allclose(on["t_logits"], oo["t_logits"], atol=1e-6)
print("T0 ok: engine (full/oracle/shared/v5) and training path (v5, copy-forward) identical to the pre-Run-019 code")

def tf(tr, res, N, rule=None):
    rows = [b for b in range(len(prompts)) if res[b]["n_new"] == N]
    seqs = [{"prompt_ids": tok(prompts[b])["input_ids"], "gen_ids": emitted(res[b])} for b in rows]
    ids, am, gb, gt = KT._batch_tensors(seqs, tok.pad_token_id, "cpu", 10**9, random.Random(0))
    order = sorted(range(gb.numel()), key=lambda i: (int(gb[i]), int(gt[i])))
    gb, gt = gb[order], gt[order]
    return rows, KT.ee_teacher_forced(model, ids, am, gb, gt, rule or R(), tr)

def same_as_engine(res, rows, o, tag):
    ex_tf, em_tf = o["exit_loop"].tolist(), o["s_logits"].argmax(-1).tolist()
    i = 0
    for b in rows:
        ex_g, em_g = [e - 1 for e in res[b]["exits"]], emitted(res[b])
        n_b = len(ex_g)
        assert ex_tf[i:i + n_b - 1] == ex_g[1:], (tag, b, ex_tf[i:i + n_b - 1], ex_g[1:])
        assert em_tf[i:i + n_b - 1] == em_g[1:], (tag, b)
        i += n_b
    assert i == len(ex_tf)
    return i - len(rows)

# T1: a fresh NativeWriter (U = 0, exact slot off) == copy-forward exactly; with the exact slot: engine == training path
w0 = NM.NativeWriter(L, K, HID, kv, r_enc=8, r_dec=6, exact_first=False, name="nm0")
rcf, rw0 = gen(None), gen(w0)
assert sig(rcf) == sig(rw0), "fresh NativeWriter must equal copy-forward"
oc = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), None); w0.prepare(model); ow = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), w0)
assert torch.equal(oc["exit_loop"], ow["exit_loop"]) and torch.allclose(oc["s_logits"], ow["s_logits"], atol=1e-5)
w0e = NM.NativeWriter(L, K, HID, kv, r_enc=8, r_dec=6, exact_first=True, name="nm0e")
rw0e = gen(w0e)
assert sig(rw0e) != sig(rcf), "exact slot should change the output vs copy-forward"
N = 20; rows, o = tf(w0e, rw0e, N); n = same_as_engine(rw0e, rows, o, "exact")
print(f"T1 ok: fresh writer == copy-forward (engine + training); exact loop-2/layer-1 slot: training == engine ({n} tokens)")

# T1b: the exact slot is the TRUE loop-2, layer-1 K/V
Kc, Vc, Hc = KT.capture_loop_kv(model, ids, am, gb, gt)
w0e.prepare(model); xk, xv = w0e._exact_kv(Hc[0].float())
assert torch.allclose(xk, Kc[1][0].float(), atol=1e-4) and torch.allclose(xv, Vc[1][0].float(), atol=1e-4)
print("T1b ok: exact slot == true loop-2 layer-1 K (RoPE removed) and V")

# T2: live writer + live reader: training path == engine token by token; teacher unaffected by the reader
torch.manual_seed(3)
w = NM.NativeWriter(L, K, HID, kv, r_enc=8, r_dec=6, exact_first=True, name="nm7t")
with torch.no_grad():
    w.U.normal_(0, 0.5); w.m.normal_(0, 0.3); w.w_risk.normal_(0, 1.0)
rparams = NM.install_reader(model, r=4, alpha=8)
r_noread = gen(w)                                         # reader installed, B = 0 -> must equal "no reader"
model_state = model._reader_state; del model._reader_state
r_plain = gen(w); model._reader_state = model_state
assert sig(r_noread) == sig(r_plain), "zero reader must be a no-op"
with torch.no_grad():
    for p in rparams: p.normal_(0, 0.3)
rw = gen(w)
assert sig(rw) != sig(r_plain), "live reader should change the output"
rows, o = tf(w, rw, N); n = same_as_engine(rw, rows, o, "live")
model._reader_state = None; o_no = tf(w, rw, N)[1]; model._reader_state = model_state
assert torch.allclose(o["t_logits"], o_no["t_logits"], atol=1e-5), "teacher must run without the reader"
assert model._reader_state.loop == -1
print(f"T2 ok: zero reader == none; live writer + reader: training path == engine ({n} tokens); teacher reader-free")

# T3: memory-aware exit runs in both paths and agrees
thr = float(torch.quantile(w.risk(torch.randn(64, HID)), 0.5))
ma = EE.MemAware(0.0, thr, "50")                         # tau 0: every token confident -> risk alone decides at loop 1
rm = gen(w, rule=ma)
rows, o = tf(w, rm, N, rule=ma); n = same_as_engine(rm, rows, o, "memaware")
ex = [e for x in rm for e in x["exits"]]
assert 1 in ex and 2 in ex, "risk should split loop-1 exits from loop-2 exits"
print(f"T3 ok: MemAware ({ma.name}) training path == engine ({n} tokens), exit histogram {[ex.count(k) for k in (1, 2, 3, 4)]}")

# T4: gradients reach writer (not the risk head) and reader; Ouro gets none; align/anchor/oracle options
seqs = [{"prompt_ids": tok(prompts[b])["input_ids"], "gen_ids": emitted(rw[b])} for b in range(4) if rw[b]["n_new"] >= 3]
ids, am, gb, gt = KT._batch_tensors(seqs, tok.pad_token_id, "cpu", 10**9, random.Random(0))
for p in w.trainable(risk=False) + rparams: p.requires_grad_(True)
w.train(); w.prepare(model)
wkv = {"wK": torch.ones(K, L, kv), "wV": torch.ones(L, kv)}
out = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), w, grad=True, align=True, anchor=wkv)
kl, m = KT.e2e_loss(out)
loss = kl + out["align"] + 0.1 * out["anchor"]
assert torch.isfinite(loss) and float(out["align"]) > 0 and float(out["anchor"]) > 0
loss.backward()
for n_, p in w.named_parameters():
    if not n_.endswith("_risk"): assert p.grad is not None and float(p.grad.abs().sum()) > 0, n_
assert all(float(p.grad.abs().sum()) > 0 for p in rparams)
assert all(p.grad is None for n_, p in model.named_parameters() if ".A" not in n_ and ".B" not in n_)
o_or = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), None, oracle=True)
o_cf = KT.ee_teacher_forced(model, ids, am, gb, gt, R(), None)
assert float(KT.e2e_loss(o_or)[0]) <= float(KT.e2e_loss(o_cf)[0]) + 1e-6
model._reader_state = None
o_or2 = KT.ee_teacher_forced(model, ids, am, gb, gt, Rall := EE.Always(4), None, oracle=True)
assert float(KT.e2e_loss(o_or2)[0]) < 1e-6, "always-4 with true memory must match the teacher exactly"
model._reader_state = model_state
for p in w.parameters(): p.grad = None
for p in rparams: p.grad = None
print(f"T4 ok: kl {float(kl):.4f} align {float(out['align']):.4f} anchor {float(out['anchor']):.4f}; grads on writer + "
      f"reader only; oracle KL {float(KT.e2e_loss(o_or)[0]):.4f} <= copy-forward {float(KT.e2e_loss(o_cf)[0]):.4f}; always4+oracle = 0")

# T5: save/load round trip (bf16) for writer and reader -> identical generation
NM.save_writer(w, d / "w.pt"); NM.save_reader(model, d / "r.pt")
wl = KT.load_translator(d / "w.pt")[0]
assert isinstance(wl, NM.NativeWriter) and wl.r_dec == 6
ref = gen(wl)
_, m2 = load_ouro("Ouro-tiny-w", dtype=torch.float32, device="cpu")
with torch.no_grad():
    for n_, p in m2.named_parameters():
        if p.dim() == 2 and "embed" not in n_ and "lm_head" not in n_: p.mul_(4)
NM.load_reader(m2, d / "r.pt")
wl2, _ = NM.load_nativemem(m2, d / "w.pt", d / "r.pt", device="cpu")
r2 = EE.ee_generate(m2, tok, prompts, 20, [], R(), cache_mode="full", K=K, translator=wl2)[0]
assert sig(r2) == sig(ref)
print("T5 ok: writer + reader save/load (bf16) reproduce generation exactly on a fresh model")

# T6: the trainers run end to end (Stage A -> Stage B with resume), human-text builder works on the real raw data
rows_all = [{"id": f"t{b}", "bench": "gsm8k", "prompt_ids": tok(prompts[b])["input_ids"], "gen_ids": emitted(rw[b])} for b in range(4)]
files = []
for fi in range(3):
    f = d / f"td{fi}.jsonl"; files.append(f)
    with open(f, "w") as fo:
        for j in range(6):
            r = rows_all[j % 4]; fo.write(json.dumps({**r, "id": f"f{fi}_{j}"}) + "\n")
logs = []
wa, ha = NM.train_native_stageA(model, tok, files, d / "wa.pt", "nm7a", r_enc=8, r_dec=6, seqs_per_step=2,
                                tokens_per_step=64, lr=1e-2, val_frac=0.34, max_steps=6, eval_every=3, log=logs.append,
                                n_weight_batches=2)
ea = KT.load_translator(d / "wa.pt")[1]
assert "risk_q" in ea and "75" in ea["risk_q"] and ha["val"][-1]["pairs"]["1->2"][0] < 1.0, ha["val"][-1]
logs2 = []
try:
    NM.train_nativemem_e2e(model, tok, files, d / "wa.pt", d / "wb.pt", d / "rb.pt", "nm7b", [R()], use_reader=True,
                           reader_rank=4, steps=4, seqs_per_step=2, max_tokens=4000, lr_writer=1e-3, lr_reader=1e-3,
                           val_frac=0.34, eval_every=2, ckpt_every=2, core_files=2, log=logs2.append, _stop_after=2)
except RuntimeError as e:
    assert "test stop" in str(e)
hb = NM.train_nativemem_e2e(model, tok, files, d / "wa.pt", d / "wb.pt", d / "rb.pt", "nm7b", [R()], use_reader=True,
                            reader_rank=4, steps=4, seqs_per_step=2, max_tokens=4000, lr_writer=1e-3, lr_reader=1e-3,
                            val_frac=0.34, eval_every=2, ckpt_every=2, core_files=2, log=logs2.append)
assert any("RESUMED at step 2" in x for x in logs2), logs2[-5:]
assert hb["val_oracle_floor"]["core"]["kl_deep"] <= hb["val_copy_forward"]["core"]["kl_deep"] + 1e-6
wb, eb = KT.load_translator(d / "wb.pt")
assert eb["risk_q"] == ea["risk_q"] and "history" in eb
print(f"T6 ok: stage A ({len(ha['val'])} evals, 1->2 {ha['val'][-1]['pairs']['1->2']}, risk corr {ha['val'][-1]['risk_corr']}); "
      f"stage B resumed + finished, best step {hb['best']['step']}, floor {hb['val_oracle_floor']['core']['kl_deep']} "
      f"<= copy-fwd {hb['val_copy_forward']['core']['kl_deep']}")
nt = NM.select_human_texts(P, d / "hum_text.jsonl", n_gsm8k=30, n_math=30, log=print)
n = NM.tokenize_human_rows(tok, d / "hum_text.jsonl", d / "hum.jsonl", log=print)
hr = [json.loads(l) for l in open(d / "hum.jsonl")]
used = set()
for f in (P / "04_data/processed/translator").glob("translator_*.jsonl"):
    used |= {json.loads(l)["id"] for l in open(f)}
assert n == len(hr) >= 50 and all(r["id"].startswith("hum/") and r["id"][4:] not in used for r in hr)
assert all(r["id"][4:].startswith(("gsm8k_train/", "math_train/train/")) for r in hr)
print("  sample:", tok.decode(hr[0]["gen_ids"])[:160].replace("\n", " | "))
print(f"T6b ok: {n} human rows, none from earlier prompts/dev, MATH train/ ids only")

# T7: cost accounting for the write-up (Ouro-1.4B sizes)
loop = 24 * (4 * 2048 * 2048 + 3 * 2048 * 5632)
nat = lambda t: 24 * 4096 * 128 + 2048 * 128 + t * 24 * (128 * 96 + 4096 * 96) + (2 * 2048 * 2048 if t == 3 else 0)
print(f"T7 info: NativeWriter (r_enc 128, r_dec 96) per exit at loop 1/2/3: "
      f"{nat(3) / loop:.4f} / {nat(2) / loop:.4f} / {nat(1) / loop:.4f} loop; reader per deep loop "
      f"{24 * 2 * 2 * 2048 * 16 / loop:.4f}")
shutil.rmtree(d, ignore_errors=True)
print("ALL v7 TESTS PASSED")
