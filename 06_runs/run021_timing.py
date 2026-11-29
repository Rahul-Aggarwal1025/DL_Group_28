# ===== Run 021 (laptop GPU): batch-size-1 WALL-CLOCK timing (00_context/final_benchmark.md §6) =====
# Same 40 prompts (first 20 GSM8K + first 20 MBPP+ test items) for every setting, batch size 1, greedy, warm-up first.
# Settings: fixed 1/2/3/4 loops, copy-forward conf0.9, tiny + v5 translators with conf0.9 and the strict rule.
# Resumable: if it crashes, restart the kernel and run this cell again (finished prompts are skipped).
# Output: 06_runs/results/run021_timing/ (timing.jsonl per prompt, summary.json, meta.json)
import os, sys, json, time, platform
from pathlib import Path
import torch
PROJECT = Path(os.environ.get("DLP", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(PROJECT / "03_src"))
import early_exit as EE, kv_translator as KT, ouro_utils as OU
from prompts import BENCHES, build_prompt
from eval_pipeline import load_items

N_PER = int(os.environ.get("RUN021_N", 20))                 # prompts per benchmark
RUN = PROJECT / "06_runs" / "results" / "run021_timing"; RUN.mkdir(parents=True, exist_ok=True)
OUTF = RUN / "timing.jsonl"
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok, model = OU.load_ouro(os.environ.get("RUN021_MODEL", "Ouro-1.4B"), device=dev)
for p in model.parameters(): p.requires_grad_(False)
tt = EE.build_token_types(tok, model.config.vocab_size)
CK = PROJECT / "09_checkpoints"
TR = {"tiny": KT.load_translator(CK / "run018_translator_small" / "tr7t_r64nh.pt", device=model.device)[0],
      "v5": KT.load_translator(CK / "run015_translator_v5" / "translator_v5_r256e.pt", device=model.device)[0]}
c9, strict = EE.Confidence(0.9), EE.Confidence(0.9, tau1=0.995)
CONFIGS = [("always1", EE.Always(1), None), ("always2", EE.Always(2), None), ("always3", EE.Always(3), None),
           ("always4", EE.Always(4), None), ("copyfwd_conf0.9", c9, None),
           ("tiny_conf0.9", c9, "tiny"), ("tiny_strict", strict, "tiny"), ("v5_conf0.9", c9, "v5"), ("v5_strict", strict, "v5")]
ITEMS = [(b, it) for b in ("gsm8k", "mbpp") for it in load_items(b, N_PER)]
sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)

def gen(bench, item, rule, tr, max_new=None):
    cfg = BENCHES[bench]
    res, _ = EE.ee_generate(model, tok, [build_prompt(bench, item, None)], max_new or cfg["max_new"], cfg["stops"], rule,
                            cache_mode="full", K=4, token_types=tt, log_features=False, translator=TR.get(tr))
    return res[0]

meta = {"gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "torch": torch.__version__,
        "platform": platform.platform(), "n_per_bench": N_PER, "batch_size": 1}
(RUN / "meta.json").write_text(json.dumps(meta, indent=1))
done = {(r["config"], r["id"]) for r in map(json.loads, open(OUTF, encoding="utf-8"))} if OUTF.exists() else set()
print(meta, f"| {len(done)} prompt-runs already done")

with torch.inference_mode():
    for name, rule, tr in CONFIGS:
        todo = [(b, it) for b, it in ITEMS if (name, it["id"]) not in done]
        if not todo: continue
        for b, it in ITEMS[:1] + ITEMS[N_PER:N_PER + 1]: gen(b, it, rule, tr, max_new=32)   # warm-up (not timed)
        t_cfg = time.time()
        for b, it in todo:
            sync(); t0 = time.perf_counter()
            r = gen(b, it, rule, tr)
            sync(); dt = time.perf_counter() - t0
            with open(OUTF, "a", encoding="utf-8") as f:
                f.write(json.dumps({"config": name, "bench": b, "id": it["id"], "seconds": round(dt, 4), "n_new": r["n_new"],
                                    "n_prompt": r["n_prompt"], "avg_exit": r["avg_exit"], "text": r["text"]}) + "\n")
        print(f"{name}: {len(todo)} prompts in {(time.time() - t_cfg) / 60:.1f} min")

    # translator's own share of the time (separate pass: per-call GPU syncs would slow the main timing)
    share = {}
    for k in TR:
        tsum = [0.0]; orig = TR[k].translate
        def timed(*a, _o=orig, **kw):
            sync(); t0 = time.perf_counter(); out = _o(*a, **kw); sync(); tsum[0] += time.perf_counter() - t0; return out
        TR[k].translate = timed
        sync(); t0 = time.perf_counter()
        for b, it in ITEMS[:5] + ITEMS[N_PER:N_PER + 5]: gen(b, it, c9, k)
        sync(); share[k] = round(tsum[0] / (time.perf_counter() - t0), 4)
        TR[k].translate = orig
    print("translator share of wall-clock (conf0.9, 10 prompts):", share)

rows = [json.loads(l) for l in open(OUTF, encoding="utf-8")]
summ = {}
for name, _, _ in CONFIGS:
    rs = [r for r in rows if r["config"] == name]
    s, n = sum(r["seconds"] for r in rs), sum(r["n_new"] for r in rs)
    summ[name] = {"prompts": len(rs), "tokens": n, "seconds": round(s, 1), "tok_per_s": round(n / s, 2),
                  "ms_per_token": round(1000 * s / n, 2),
                  "avg_exit": round(sum(r["avg_exit"] * r["n_new"] for r in rs) / n, 3)}
base = summ["always4"]["ms_per_token"]
for v in summ.values(): v["speedup_vs_always4"] = round(base / v["ms_per_token"], 3)
(RUN / "summary.json").write_text(json.dumps({"meta": meta, "translator_share": share, "configs": summ}, indent=1))
print(f"{'setting':18s} {'tok/s':>7s} {'ms/tok':>7s} {'avg loops':>9s} {'speedup':>8s}")
for k, v in summ.items():
    print(f"{k:18s} {v['tok_per_s']:7.1f} {v['ms_per_token']:7.1f} {v['avg_exit']:9.2f} {v['speedup_vs_always4']:7.2f}x")
print("saved ->", RUN / "summary.json")
