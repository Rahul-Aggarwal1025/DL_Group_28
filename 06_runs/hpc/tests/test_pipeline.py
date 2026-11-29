import sys, json, random, shutil
from pathlib import Path
P = Path.home() / "p"; sys.path.insert(0, str(P / "03_src"))
import torch
from ouro_utils import load_ouro
import early_exit as EE, kv_translator as KT
tok, model = load_ouro("Ouro-tiny-w", dtype=torch.float32, device="cpu")
with torch.no_grad():
    for n, p in model.named_parameters():
        if p.dim() == 2 and "embed" not in n and "lm_head" not in n: p.mul_(4)
rows = [json.loads(l) for l in open(P / "04_data/processed/translator/translator_train_prompts.jsonl")]
sel = [r for r in rows if r["bench"] == "gsm8k"][:10] + [r for r in rows if r["bench"] == "mbpp"][:6]
out = P / "tmp_run"; shutil.rmtree(out, ignore_errors=True); out.mkdir()
import prompts as PR
for b in PR.BENCHES.values(): b["max_new"] = 24          # tiny test only
KT.generate_train_data(model, tok, sel[:9], out / "gen.jsonl", max_batch=4)
KT.generate_train_data(model, tok, sel, out / "gen.jsonl", max_batch=4)     # resume
g = [json.loads(l) for l in open(out / "gen.jsonl")]
assert len(g) == 16 and len({x["id"] for x in g}) == 16, len(g)
print("P1 ok: train-data generation + resume:", len(g), "rows, avg gen len", sum(len(x["gen_ids"]) for x in g) / len(g))
tr, hist = KT.train_translator(model, tok, out / "gen.jsonl", out / "tr.pt", rank=16, epochs=30, seqs_per_step=4,
                               tokens_per_step=64, lr=3e-3, val_frac=0.25, log=lambda m: None, eval_every=10**9)
v0, v1 = hist["val"][0]["mse"], hist["val"][-1]["mse"]
print("P2 val rel err step0:", {k: v for k, v in v0.items() if k != "step"})
print("P2 val rel err final:", {k: v for k, v in v1.items() if k != "step"})
assert all(abs(v0[k][0] - 1) < 1e-6 and abs(v0[k][1] - 1) < 1e-6 for k in v0 if k != "step"), "untrained must equal copy-forward (1.0)"
tl = [h["loss"] for h in hist["train"]]; assert tl[-1] < tl[0], tl
print("P2 ok: untrained = 1.0 exactly; train loss", tl[0], "->", tl[-1])
tr2, extra = KT.load_translator(out / "tr.pt")
x = torch.randn(1, 5, tr.kv_dim); y = torch.randn(1, 5, tr.kv_dim); h = torch.randn(5, tr.hidden)
a, b = tr.deltas(0, x, y, h), tr2.deltas(0, x, y, h)
assert max(float((a[0]-b[0]).abs().max()/a[0].abs().max()), float((a[1]-b[1]).abs().max()/a[1].abs().max())) < 2e-2
print("P3 ok: save (bf16, chunked) / load round trip; steps", extra["steps"])
class R:
    name = "argmod"
    def __call__(self, f, k): return (f["arg"] % 4) <= k
s = EE.run_ee_plan("runT", model, tok, [("gsm8k", R(), "full", {"translator": tr2}), ("gsm8k", R(), "full")], out, limit=3, max_batch=2, log=None) if False else \
    EE.run_ee_plan("runT", model, tok, [("gsm8k", R(), "full", {"translator": tr2}), ("gsm8k", R(), "full")], out, limit=3, max_batch=2)
print("P4 summary keys:", sorted(s)); assert "gsm8k__full_argmod_tr_r16" in s
r = json.loads(open(out / "runT/generations/gsm8k__full_argmod_tr_r16.jsonl").readline()); assert r["translator"] == "tr_r16"
print("P4 ok: run_ee_plan with translator, tag + record field")
