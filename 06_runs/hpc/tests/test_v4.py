import sys, json, shutil, random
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
class R:
    name = "argmod"
    def __call__(self, f, k): return (f["arg"] % 4) <= k
for b_ in PR.BENCHES.values(): b_["max_new"] = 20
d = P / "tmp_v4"; shutil.rmtree(d, ignore_errors=True); d.mkdir()

# data: GSM8K/MBPP rows (as v3) + MATH-train rows from the real builder output
rows = [json.loads(l) for l in open(P / "04_data/processed/translator/translator_train_prompts.jsonl")]
mrows = [json.loads(l) for l in open(P / "04_data/processed/translator/translator_train_math.jsonl")][:10]
assert all(r["bench"] == "math500" and r["id"].startswith("math_train/train/") for r in mrows)
KT.generate_train_data(model, tok, [r for r in rows if r["bench"] == "gsm8k"][:12] + [r for r in rows if r["bench"] == "mbpp"][:8], d / "g1.jsonl", max_batch=4, log=lambda m: None)
KT.generate_train_data(model, tok, mrows, d / "g2.jsonl", max_batch=4, log=lambda m: None)
g2 = [json.loads(l) for l in open(d / "g2.jsonl")]
assert len(g2) == 10 and all(r["bench"] == "math500" for r in g2)
assert tok.decode(g2[0]["prompt_ids"]).rstrip().endswith("Solution:")
print("V0 ok: MATH-train text generated with the MATH-500 prompt format")

# V1: per-file split; for one file it equals the old single-file split
def old_split(f, frac, seed):
    rr = [json.loads(l) for l in open(f) if l.strip()]; rr = [r for r in rr if len(r["gen_ids"]) >= 2]
    random.Random(seed).shuffle(rr); n = max(1, int(len(rr) * frac)); return [r["id"] for r in rr[:n]]
_, v1, t1 = KT._split_rows(d / "g1.jsonl", 0.2, 0)
assert [r["id"] for r in v1] == old_split(d / "g1.jsonl", 0.2, 0)
_, v12, t12 = KT._split_rows([d / "g1.jsonl", d / "g2.jsonl"], 0.2, 0)
assert [r["id"] for r in v12 if r["_src"] == 0] == [r["id"] for r in v1] and any(r["_src"] == 1 for r in v12)
assert not ({r["id"] for r in v12} & {r["id"] for r in t12})
print(f"V1 ok: per-file split (file 1 split unchanged vs v3), val {len(v12)} train {len(t12)}")

KT.save_translator(KT.KVTranslator(L, K, c.hidden_size, kv, rank=8, name="tr3_r8e"), d / "init.pt")
kw = dict(epochs=4, seqs_per_step=2, max_tokens=4000, lr=3e-3, val_frac=0.2, eval_every=5, ckpt_every=4)
F = [d / "g1.jsonl", d / "g2.jsonl"]
# V2: uninterrupted reference run
ref, href = KT.train_translator_e2e(model, tok, F, d / "init.pt", d / "ref.pt", "tr4_r8e", [R()], log=lambda m: None, **kw)
total = KT.load_translator(d / "ref.pt")[1]["steps"]
assert "by_file" in href["val"][0] and set(href["val"][0]["by_file"]) == {"g1", "g2"}
assert href["best"]["kl_deep"] <= href["val"][0]["kl_deep"]
print(f"V2 ok: multi-file e2e training, {total} steps, val KL {href['val'][0]['kl_deep']} -> best {href['best']}; by file {href['val'][-1]['by_file']}")

# V3: interrupt after step 10 (resume point at step 8), then resume and finish
lines = []
try:
    KT.train_translator_e2e(model, tok, F, d / "init.pt", d / "v4.pt", "tr4_r8e", [R()], log=lines.append, _stop_after=10, **kw)
    raise AssertionError("should have stopped")
except RuntimeError as e:
    assert "test stop" in str(e)
assert Path(str(d / "v4.pt") + ".resume").exists() and (d / "v4.pt").exists()
part_best = KT.load_translator(d / "v4.pt")[1]
assert part_best.get("partial") is True
lines2 = []
tr4, h4 = KT.train_translator_e2e(model, tok, F, d / "init.pt", d / "v4.pt", "tr4_r8e", [R()], log=lines2.append, **kw)
assert any("RESUMED" in l and "at step 8" in l for l in lines2), lines2[:2]
ex = KT.load_translator(d / "v4.pt")[1]
assert ex["steps"] == total and not Path(str(d / "v4.pt") + ".resume").exists()
assert [v["step"] for v in h4["val"]][:3] == [0, 5, 10] or [v["step"] for v in h4["val"]][:2] == [0, 5]
assert h4["best"]["kl_deep"] <= h4["val"][0]["kl_deep"] and abs(h4["val"][-1]["kl_deep"] - href["val"][-1]["kl_deep"]) < 0.5 * href["val"][0]["kl_deep"]
print(f"V3 ok: killed at step 10, resumed from step 8, finished {ex['steps']}/{total} steps; best {h4['best']} (uninterrupted run {href['best']})")

# V4: when nothing improves, the saved translator is the INITIAL one (old v3 code kept the last step)
t0 = KT.KVTranslator(L, K, c.hidden_size, kv, rank=8, name="tr3_r8e")
with torch.no_grad(): t0.up.normal_(0, 0.3)
KT.save_translator(t0, d / "init2.pt")
trb, hb = KT.train_translator_e2e(model, tok, F, d / "init2.pt", d / "bad.pt", "trbad", [R()], log=lambda m: None,
                                  **{**kw, "lr": 0.5, "epochs": 1})
w0 = KT.load_translator(d / "init2.pt")[0].state_dict(); wb = KT.load_translator(d / "bad.pt")[0].state_dict()
if hb["best"]["step"] == 0:
    assert all(torch.equal(w0[k], wb[k]) for k in w0)
    print(f"V4 ok: no step beat the init (lr 0.5 diverged: final val {hb['val'][-1]['kl_deep']} vs init {hb['val'][0]['kl_deep']}) -> init weights saved")
else:
    print(f"V4 note: lr 0.5 still improved (best step {hb['best']['step']}); best-keeping covered by V2/V3")
assert KT.load_translator(d / "bad.pt")[0].name == "trbad"

# V5: new rule names / tags used by Run 014
assert EE.Confidence(0.9, tau1=0.999).name == "conf0.9first0.999" and EE.Always(1).name == "always1"
s = EE.run_ee_plan("runD", model, tok, [("math500", EE.Confidence(0.9, tau1=0.995), "full", {"translator": tr4}),
                                        ("mbpp", EE.Always(1), "full")], d, limit=2, max_batch=2)
assert sorted(s) == ["math500__full_conf0.9first0.995_tr4_r8e", "mbpp__full_always1"], sorted(s)
print("V5 ok: run014 config tags")
shutil.rmtree(d)
print("ALL V4 TESTS PASSED")
