"""Robust benchmark generation for Ouro (laptop / HPC).

- fixed subsets from 04_data/processed/subsets
- batches sized from free GPU memory, halved automatically on out-of-memory
- resumable: finished items are skipped when re-run (append-only jsonl per benchmark x loops)
- optional per-loop trace (confidence, entropy, margin, hidden-state change, exit gate) for stop-rule studies
- live maths accuracy (approx); official maths + code grading is done separately (grading.py)
"""
import json, math, os, time, datetime, sys
from pathlib import Path

import torch
import torch.nn.functional as F

from prompts import BENCHES, build_prompt, code_prefix, truncate_at_stops
from grading import grade_gsm8k, grade_math

PROJECT = Path(__file__).resolve().parents[1]
SUBSETS = PROJECT / "04_data" / "processed" / "subsets"
IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
NONEMB_PARAMS_PER_LOOP = 1.23e9
# Spare GPU memory kept free. 0.8 GB was too tight on the RTX 4060 laptop: two driver crashes, both at the first
# (largest) batch of a new config while VRAM was near full. 2.0 GB + max_batch 16 keeps well clear of the limit.
SAFETY_MARGIN_GB = 2.0  # Ouro-1.4B: 24 x (4*2048^2 + 3*2048*5632)


def now():
    return datetime.datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")


def read_jsonl(path):
    """Read a jsonl file, skipping a half-written last line (e.g. after a force-stop)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                try:
                    rows.append(json.loads(l))
                except json.JSONDecodeError:
                    pass
    return rows


def load_items(bench, limit=None, split=None):
    """split=None -> the test subset; split="dev" -> the dev set (BENCHES[bench]["dev"]); split="rest" -> rest of the full test set (Run 023)."""
    rows = [json.loads(l) for l in open(SUBSETS / BENCHES[bench][split if split in ("dev", "rest") else "file"], encoding="utf-8")]
    return rows[:limit] if limit else rows


# ----------------------------------------------------------------------------- per-loop trace
class Tracer:
    """Wraps model.model.forward; at every forward step records, for the LAST position of each row
    and for every loop k: argmax token, entropy, top-1 prob, top1-top2 margin, exit-gate prob,
    and cosine similarity of the hidden state with the previous loop."""

    def __init__(self, model):
        self.model, self.on, self.steps = model, False, []
        self._orig = model.model.forward
        model.model.forward = self._wrapped

    def _wrapped(self, *a, **kw):
        out, hs, gates = self._orig(*a, **kw)
        if self.on:
            with torch.no_grad():
                H = torch.stack([h[:, -1] for h in hs], 1)                 # B,K,D
                logits = self.model.lm_head(H).float()                     # B,K,V
                logp = logits.log_softmax(-1)
                p = logp.exp()
                top2 = p.topk(2, dim=-1).values
                cos = F.cosine_similarity(H[:, 1:].float(), H[:, :-1].float(), dim=-1) if H.shape[1] > 1 \
                    else torch.zeros(H.shape[0], 0, device=H.device)
                gate = torch.sigmoid(torch.stack([g[:, -1, 0] for g in gates], 1).float())
                self.steps.append(dict(arg=logits.argmax(-1), ent=-(p * logp).sum(-1), p1=top2[..., 0],
                                       margin=top2[..., 0] - top2[..., 1], gate=gate, cos=cos))
        return out, hs, gates

    def start(self):
        self.steps, self.on = [], True

    def stop(self):
        self.on = False
        if not self.steps:
            return None
        return {k: torch.stack([s[k] for s in self.steps], 0).cpu() for k in self.steps[0]}  # T,B,K

    def detach(self):
        self.model.model.forward = self._orig


def _row_trace(tr, b, n):
    r = lambda t: [[round(float(x), 5) for x in row] for row in t[:n, b].tolist()]
    return {"arg": tr["arg"][:n, b].tolist(), "ent": r(tr["ent"]), "p1": r(tr["p1"]), "margin": r(tr["margin"]),
            "gate": r(tr["gate"]), "cos": r(tr["cos"])}


# ----------------------------------------------------------------------------- generation
def generate_batch(model, tok, prompts, max_new, stops, tracer=None):
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    if tracer: tracer.start()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, suppress_tokens=[3],
                             pad_token_id=tok.pad_token_id, stop_strings=stops, tokenizer=tok)
    tr = tracer.stop() if tracer else None
    new = out[:, enc["input_ids"].shape[1]:].cpu()
    res = []
    for b in range(len(prompts)):
        ids = new[b]
        n = int((ids != tok.pad_token_id).sum())
        raw = tok.decode(ids[:n], skip_special_tokens=True)
        res.append(dict(raw=raw, text=truncate_at_stops(raw, stops), n_new=n,
                        n_prompt=int(enc["attention_mask"][b].sum()), hit_max=(n >= max_new),
                        trace=_row_trace(tr, b, n) if tr is not None else None))
    return res


def kv_bytes_per_token(model, loops):
    c = model.config
    hd = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
    return c.num_hidden_layers * loops * 2 * c.num_key_value_heads * hd * 2   # bf16 K and V


def plan_batch(model, loops, seq_len, max_batch=32, margin_gb=None):
    """Batch size that fits in free GPU memory (counts PyTorch's reserved-but-unused cache as free)."""
    if not torch.cuda.is_available():
        return max_batch
    free, _ = torch.cuda.mem_get_info()
    free += torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    margin_gb = SAFETY_MARGIN_GB if margin_gb is None else margin_gb
    usable = max(free - margin_gb * 1e9, 2e8)
    per_seq = kv_bytes_per_token(model, loops) * seq_len * 1.25
    return int(max(1, min(max_batch, usable // per_seq)))


def score(bench, text, item):
    bench = bench.split("@")[0]
    if bench == "gsm8k":
        return grade_gsm8k(text, item["gold"])
    if bench == "math500":
        return grade_math(text, item["gold"])
    return None, None


# ----------------------------------------------------------------------------- one benchmark x loops
def run_config(model, tok, bench, loops, out_dir, limit=None, trace=False, log=print, max_batch=16):
    """bench may carry a prompt style, e.g. 'humaneval@codeblock' (output files keep the full tag)."""
    base, _, style = bench.partition("@")
    cfg = BENCHES[base]
    out_dir = Path(out_dir)
    (out_dir / "generations").mkdir(parents=True, exist_ok=True)
    gen_f = out_dir / "generations" / f"{bench}_L{loops}.jsonl"
    tr_f = out_dir / "traces" / f"{bench}_L{loops}.jsonl"
    if trace: tr_f.parent.mkdir(parents=True, exist_ok=True)

    items = load_items(base, limit)
    done = set()
    if gen_f.exists():
        done = {r["id"] for r in read_jsonl(gen_f)}
        for fpath in (gen_f, tr_f):          # close a half-written last line so new records start cleanly
            if fpath.exists() and fpath.stat().st_size and not fpath.read_bytes().endswith(b"\n"):
                with open(fpath, "a", encoding="utf-8") as fx: fx.write("\n")
    todo = [it for it in items if it["id"] not in done]
    log(f"[{now()}] {bench} L{loops}: {len(items)} items, {len(done)} already done, {len(todo)} to run")

    model.model.total_ut_steps = loops
    tracer = Tracer(model) if trace else None
    prompts = {it["id"]: build_prompt(base, it, style or None) for it in todo}
    prefixes = {it["id"]: code_prefix(base, it, style or None) for it in todo} if base in ("humaneval", "mbpp") else {}
    lens = {i: len(tok(p)["input_ids"]) for i, p in prompts.items()}
    todo.sort(key=lambda it: lens[it["id"]])
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    t_start, n_done, tok_new = time.time(), 0, 0
    i, ceiling = 0, max_batch          # ceiling only shrinks after an out-of-memory error
    try:
        while i < len(todo):
            # size the batch from free memory, using the longest prompt it would contain
            bs = plan_batch(model, loops, lens[todo[i]["id"]] + cfg["max_new"], ceiling)
            while bs > 1 and lens[todo[min(len(todo), i + bs) - 1]["id"]] + cfg["max_new"] > 0 and \
                    plan_batch(model, loops, lens[todo[min(len(todo), i + bs) - 1]["id"]] + cfg["max_new"], ceiling) < bs:
                bs -= 1
            batch = todo[i:i + bs]
            try:
                t0 = time.time()
                res = generate_batch(model, tok, [prompts[it["id"]] for it in batch], cfg["max_new"], cfg["stops"], tracer)
                dt = time.time() - t0
            except torch.cuda.OutOfMemoryError:
                if tracer: tracer.on = False
                torch.cuda.empty_cache()
                if len(batch) == 1:
                    log(f"  OOM at batch 1 on {batch[0]['id']} - skipped")
                    with open(gen_f, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"id": batch[0]["id"], "error": "OOM"}) + "\n")
                    i += 1; continue
                ceiling = max(1, len(batch) // 2); log(f"  OOM -> max batch {ceiling}"); continue
            with open(gen_f, "a", encoding="utf-8") as f, (open(tr_f, "a", encoding="utf-8") if trace else open(os.devnull, "w")) as ft:
                for it, r in zip(batch, res):
                    ok, pred = score(base, r["text"], it)
                    rec = {"id": it["id"], "loops": loops, "text": r["text"], "raw": r["raw"], "pred": pred, "correct": ok,
                           "n_new": r["n_new"], "n_prompt": r["n_prompt"], "hit_max": r["hit_max"], "batch_size": len(batch),
                           "batch_seconds": round(dt, 2)}
                    if base in ("humaneval", "mbpp"):
                        rec["prompt"] = prefixes[it["id"]]      # code that the completion continues (for grading)
                    f.write(json.dumps(rec) + "\n")
                    if trace:
                        ft.write(json.dumps({"id": it["id"], "loops": loops, **r["trace"]}) + "\n")
                    tok_new += r["n_new"]
            i += len(batch); n_done += len(batch)
            el = time.time() - t_start
            eta = el / n_done * (len(todo) - n_done)
            log(f"  [{now()}] {bench} L{loops} {len(done) + n_done}/{len(items)} | batch {len(batch)} {dt:.0f}s | "
                f"{tok_new / el:.1f} tok/s | ETA {eta / 60:.0f} min")
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    finally:
        if tracer: tracer.detach()
        model.model.total_ut_steps = 4
    return summarize(gen_f, base, loops)


def summarize(gen_f, bench, loops):
    recs = read_jsonl(gen_f)
    ok = [r for r in recs if "error" not in r]
    s = {"bench": bench, "loops": loops, "n": len(recs), "errors": len(recs) - len(ok),
         "gen_tokens": sum(r["n_new"] for r in ok), "prompt_tokens": sum(r["n_prompt"] for r in ok),
         "hit_max": sum(r["hit_max"] for r in ok)}
    s["avg_gen_len"] = round(s["gen_tokens"] / max(1, len(ok)), 1)
    s["approx_flops"] = 2 * NONEMB_PARAMS_PER_LOOP * loops * (s["gen_tokens"] + s["prompt_tokens"])
    if bench in ("gsm8k", "math500"):
        s["acc_live"] = round(sum(bool(r["correct"]) for r in ok) / max(1, len(recs)), 4)
    return s


# ----------------------------------------------------------------------------- checks + full run
def consistency_check(model, tok, n=8, log=print):
    """Same GSM8K questions alone vs in one batch: do the extracted answers agree?"""
    items = load_items("gsm8k", n)
    cfg = BENCHES["gsm8k"]
    ps = [build_prompt("gsm8k", it) for it in items]
    single = [generate_batch(model, tok, [p], cfg["max_new"], cfg["stops"])[0]["text"] for p in ps]
    batched = [r["text"] for r in generate_batch(model, tok, ps, cfg["max_new"], cfg["stops"])]
    rows = []
    for it, s, b in zip(items, single, batched):
        rows.append({"id": it["id"], "same_text": s.strip() == b.strip(),
                     "same_answer": grade_gsm8k(s, it["gold"])[1] == grade_gsm8k(b, it["gold"])[1],
                     "single_correct": grade_gsm8k(s, it["gold"])[0], "batched_correct": grade_gsm8k(b, it["gold"])[0]})
    res = {"n": n, "same_text": sum(r["same_text"] for r in rows), "same_answer": sum(r["same_answer"] for r in rows),
           "single_correct": sum(r["single_correct"] for r in rows), "batched_correct": sum(r["batched_correct"] for r in rows),
           "rows": rows}
    log(f"consistency: same text {res['same_text']}/{n}, same answer {res['same_answer']}/{n}, "
        f"correct single {res['single_correct']} vs batched {res['batched_correct']}")
    return res


def run_eval(run_id, model, tok, plan, out_root, limit=None, trace_loops=(4,), do_consistency=False, max_batch=16):
    """plan: list of (bench, loops) in priority order. Everything is resumable."""
    out_dir = Path(out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "progress.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    sum_f = out_dir / "summary.json"
    summary = json.loads(sum_f.read_text()) if sum_f.exists() else {}
    log(f"===== {run_id} start {now()} | GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} | plan {plan} | limit {limit}")
    if do_consistency:
        summary["consistency"] = consistency_check(model, tok, log=log)
        sum_f.write_text(json.dumps(summary, indent=2))
    for bench, loops in plan:
        t0 = time.time()
        try:
            s = run_config(model, tok, bench, loops, out_dir, limit, trace=(loops in trace_loops), log=log, max_batch=max_batch)
        except Exception as e:
            import traceback
            fatal = type(e).__name__ == "AcceleratorError" or "CUDA error" in str(e)
            log(f"!! {bench} L{loops} failed: {e!r}\n{traceback.format_exc()}")
            if fatal:   # GPU driver crashed: CUDA stays broken until the kernel restarts, so stop instead of failing every config
                log(f"!!!! FATAL GPU ERROR at {now()} - restart the kernel and run the same cell again to resume")
                logf.close()
                raise RuntimeError("GPU crashed (CUDA error). Restart the kernel and re-run this cell - finished work is kept.") from e
            continue
        s["wall_minutes"] = round((time.time() - t0) / 60, 1)
        summary[f"{bench}_L{loops}"] = s
        sum_f.write_text(json.dumps(summary, indent=2))
        log(f"== done {bench} L{loops}: {json.dumps(s)}")
    log(f"===== {run_id} finished {now()}")
    logf.close()
    return summary
