"""Real per-token early exit for Ouro (looped LM), with pluggable stop rules ("the judge" socket).

Cache layout during generation
  - prompt tokens : one K/V cache per loop (Ouro s5.4.2: the prompt needs all loops)
  - generated     : cache_mode="shared" -> ONE K/V per layer for every loop (Ouro's decoding-time KV sharing);
                    a token that stops at loop e writes its loop-e K/V (optionally passed through kv_transform)
                    cache_mode="full"   -> one K/V per loop (exact Ouro); loops a token skipped are filled with its
                    exit-loop K/V (copy-forward)

Exit decision for decode step t (input = previously emitted token x_t):
  after every loop k the stop rule sees features of the prediction for x_{t+1}; the first loop where it says STOP
  is the exit loop e. x_{t+1} = argmax(logits at loop e) and x_t's K/V are taken from loop e.
  Rows in a batch are independent, so this is exactly per-token early exit; loops are skipped for the whole batch
  once every unfinished row has stopped (batch-level saving). Row-subsetting (saving within a batch) comes later.

Sockets for the full judge (judge_plan.md / Judge v2)
  - rule(features, k) -> BoolTensor[B]      : stop rules and, later, the trained judge
  - kv_transform(k, v, exit_loop, layer)    : transform of the exit-loop K/V (all modes)
  - translator (kv_translator.KVTranslator) : the "note translator" ("full" mode): predicts the K/V an early-stopped
                                              token would have written at each loop it skipped (replaces copy-forward)
  - force={row: {gen_index: token_id}}      : forced-word mode for harm labels
  - per-token logs of per-loop features + exit loop : judge training data
"""
import contextlib, json, os, re, time
from pathlib import Path

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------- token types
TYPE_NAMES = ["other", "number", "operator", "code_kw", "word", "space"]
_CODE_KW = {"def", "return", "if", "else", "elif", "for", "while", "in", "range", "len", "import", "from", "not", "and",
            "or", "True", "False", "None", "lambda", "class", "try", "except", "with", "as", "yield", "break", "continue"}


def token_type(s):
    st = s.strip()
    if st == "":
        return 5
    if re.search(r"\d", st):
        return 1
    if st in _CODE_KW:
        return 3
    if re.fullmatch(r"[+\-*/=<>%^(){}\[\]:,.;!|&~\\]+", st) or st in {"\\frac", "\\cdot", "\\times", "\\sqrt", "\\pm"}:
        return 2
    if re.fullmatch(r"[A-Za-z_']+", st):
        return 4
    return 0


def build_token_types(tok, vocab_size):
    return torch.tensor([token_type(tok.decode([i])) for i in range(vocab_size)], dtype=torch.long)


# ----------------------------------------------------------------------------------------- stop rules
class Always:
    """Fixed number of loops for every token (n=4 reproduces Ouro)."""
    def __init__(self, n): self.n, self.name = n, f"always{n}"
    def __call__(self, f, k): return torch.full_like(f["p1"], k >= self.n - 1, dtype=torch.bool)


class Confidence:
    """Stop after loop k if top-1 probability >= tau (and at least min_loops loops done)."""
    def __init__(self, tau, min_loops=1, tau1=None):
        """tau1: stricter threshold for stopping at loop 1 only (two-threshold rule), e.g. Confidence(0.9, tau1=0.98)."""
        self.tau, self.min_loops, self.tau1 = tau, min_loops, tau1
        self.name = (f"conf{tau}" + (f"min{min_loops}" if min_loops > 1 else "")   # conf0.9min2 = never exits at loop 1
                     + (f"first{tau1}" if tau1 is not None else ""))               # conf0.9first0.98
    def __call__(self, f, k):
        tau = self.tau1 if (k == 0 and self.tau1 is not None) else self.tau
        return (f["p1"] >= tau) & (k >= self.min_loops - 1)


class MemAware:
    """v7 memory-aware exit: like Confidence(tau), but a token may stop after loop 1 only if the NativeWriter's risk head
    (predicted log error of its translated memory, from the loop-1 hidden state) is <= thr; risky tokens run loop 2,
    whose memory is exact. thr = a quantile of the risk among confident held-out tokens (Stage A); tag names it."""
    def __init__(self, tau, thr, tag):
        self.tau, self.thr, self.name = tau, float(thr), f"conf{tau}mem{tag}"
    def __call__(self, f, k):
        ok = f["p1"] >= self.tau
        return ok & (f["risk"] <= self.thr) if k == 0 else ok


class Entropy:
    def __init__(self, thr, min_loops=1): self.thr, self.min_loops, self.name = thr, min_loops, f"ent{thr}"
    def __call__(self, f, k): return (f["ent"] <= self.thr) & (k >= self.min_loops - 1)


class OuroGate:
    """Ouro's learned exit gate: stop once cumulative exit probability >= q (Ouro's exit_threshold)."""
    def __init__(self, q): self.q, self.name = q, f"gate{q}"
    def __call__(self, f, k): return f["cum_exit"] >= self.q


# ----------------------------------------------------------------------------------------- cache
class LoopCache:
    def __init__(self, L, K, mode="shared", kv_transform=None, translator=None):
        assert mode in ("shared", "full")
        assert translator is None or mode == "full", "the note translator needs per-loop memory (cache_mode='full')"
        self.L, self.K, self.mode, self.kv_transform, self.translator = L, K, mode, kv_transform, translator
        self.phase, self.prompt, self.gen, self.cur = "prefill", {}, {}, {}
        self.gen_len = 0
        self.rope_cs, self.h_exit = None, None   # set during decode: RoPE cos/sin of the current token, B x hidden
        # v6 context translator: rolling window (last W tokens, oldest first) of loop-1 context keys/values per layer
        self.ctx_on = translator is not None and getattr(translator, "uses_context", False)
        self.ctx, self.ctx_valid = None, None    # {layer: (ck, cv) B,W,ctx}, B,W bool
        self.prompt_cs, self.prompt_mask, self.e_next = None, None, None   # prompt RoPE cos/sin, B,Tp mask, B,hidden

    def _gkey(self, loop, layer):
        return layer if self.mode == "shared" else (loop, layer)

    def update(self, key, value, idx, cache_kwargs=None):
        loop, layer = divmod(idx, self.L)
        if self.phase == "prefill":
            self.prompt[(loop, layer)] = (key, value)
            if loop == 0 and cache_kwargs is not None and "cos" in cache_kwargs:
                self.prompt_cs = (cache_kwargs["cos"], cache_kwargs["sin"])
            return key, value
        self.cur[(loop, layer)] = (key, value)
        if cache_kwargs is not None and "cos" in cache_kwargs:
            self.rope_cs = (cache_kwargs["cos"], cache_kwargs["sin"])
        pk, pv = self.prompt[(loop, layer)]
        g = self.gen.get(self._gkey(loop, layer))
        if g is None:
            return torch.cat([pk, key], 2), torch.cat([pv, value], 2)
        return torch.cat([pk, g[0], key], 2), torch.cat([pv, g[1], value], 2)

    def _ctx_init(self):
        """Context window from the prompt: loop-1 K/V of its last W positions (left-padded with invalid slots)."""
        tr, W = self.translator, self.translator.window
        cos, sin = self.prompt_cs
        m = self.prompt_mask
        B, Tp = m.shape
        n = min(W, Tp)
        self.ctx = {}
        for layer in range(self.L):
            pk, pv = self.prompt[(0, layer)]                                            # B,H,Tp,D
            ck, cv = tr.ctx_proj(layer, pk[:, :, -n:].transpose(1, 2), pv[:, :, -n:].transpose(1, 2),
                                 cos[:, -n:], sin[:, -n:])
            if n < W:
                ck, cv = F.pad(ck, (0, 0, W - n, 0)), F.pad(cv, (0, 0, W - n, 0))
            self.ctx[layer] = (ck, cv)
        self.ctx_valid = F.pad(m[:, -n:].bool(), (W - n, 0), value=False)

    def commit(self, exit_loop, n_computed):
        """Write the current token's K/V into the generated cache, using each row's exit loop."""
        B = exit_loop.shape[0]
        rows = torch.arange(B, device=exit_loop.device)
        if self.ctx_on:                          # slide the context window by one token (the current one)
            if self.ctx is None:
                self._ctx_init()
            self.ctx_valid = torch.cat([self.ctx_valid[:, 1:], torch.ones(B, 1, dtype=torch.bool, device=rows.device)], 1)
        for layer in range(self.L):
            ks = torch.stack([self.cur[(k, layer)][0] for k in range(n_computed)])   # Kc,B,H,1,D
            vs = torch.stack([self.cur[(k, layer)][1] for k in range(n_computed)])
            ek, ev = ks[exit_loop, rows], vs[exit_loop, rows]                          # B,H,1,D
            if self.kv_transform is not None:
                ek, ev = self.kv_transform(ek, ev, exit_loop, layer)
            if self.ctx_on:
                ck, cv = self.translator.ctx_proj(layer, ks[0].transpose(1, 2), vs[0].transpose(1, 2), *self.rope_cs)
                pk, pv = self.ctx[layer]
                self.ctx[layer] = (torch.cat([pk[:, 1:], ck], 1), torch.cat([pv[:, 1:], cv], 1))
            targets = [(None, ek, ev)] if self.mode == "shared" else []
            if self.mode == "full":
                # rows that stopped before loop k: copy their exit-loop K/V forward, or use the translator's prediction
                fill = {}
                if self.translator is not None and bool((exit_loop < self.K - 1).any()):
                    extra = dict(ctx=(*self.ctx[layer], self.ctx_valid), e_next=self.e_next) if self.ctx_on else {}
                    if getattr(self.translator, "uses_k0", False):              # idea 1b: loop-1 K/V
                        extra.update(k0=ks[0], v0=vs[0])
                    fill = self.translator.translate(ek, ev, self.h_exit, exit_loop, layer, *self.rope_cs, **extra)
                for k in range(self.K):
                    fk, fv = fill.get(k, (ek, ev))
                    if k < n_computed:
                        use = (k <= exit_loop).view(B, 1, 1, 1)
                        targets.append((k, torch.where(use, ks[k], fk), torch.where(use, vs[k], fv)))
                    else:
                        targets.append((k, fk, fv))
            for loop, kk, vv in targets:
                gk = self._gkey(loop if loop is not None else 0, layer)
                old = self.gen.get(gk)
                self.gen[gk] = (kk, vv) if old is None else (torch.cat([old[0], kk], 2), torch.cat([old[1], vv], 2))
        self.gen_len += 1
        self.cur = {}


# ----------------------------------------------------------------------------------------- generation
@torch.no_grad()
def ee_generate(model, tok, prompts, max_new, stops, rule, cache_mode="shared", K=4, kv_transform=None,
                force=None, token_types=None, log_features=True, oracle_kv=False, translator=None, contrast=None):
    """Greedy generation with per-token early exit. Returns one dict per prompt.

    oracle_kv=True (diagnostic, no compute saving): every token still runs all K loops and writes its TRUE K/V
    (all loops in "full" mode, the last loop in "shared" mode); only the emitted word comes from the exit loop.
    Separates damage from stop decisions vs damage from the early-exit K/V left in the cache.
    translator: note translator for skipped loops ("full" mode only; ignored with oracle_kv).
    contrast: LoopCD-style emission (Liu et al. 2026): a token that exits after loop k >= 2 is chosen from
    z_k + contrast * (z_k - z_1), with the loop-1 logits as the weak reference (free: both are already computed).
    Stop decisions and logged features still use the plain logits."""
    dev = model.device
    mm, L = model.model, model.config.num_hidden_layers
    eos = tok.eos_token_id
    enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
    ids, am = enc["input_ids"], enc["attention_mask"].bool()
    B, T = ids.shape
    n_real = am.long().sum(-1)
    pos = (am.long().cumsum(-1) - 1).clamp(min=0)
    tt = token_types.to(dev) if token_types is not None else None

    eye = torch.eye(T, dtype=torch.bool, device=dev)
    mask = (torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev))[None, None] & am[:, None, None, :]) | eye[None, None]
    eager = getattr(model.config, "_attn_implementation", "sdpa") == "eager"
    def prep(m):   # boolean "may attend" mask for SDPA; additive mask for eager attention
        if not eager:
            return m
        return torch.zeros(m.shape, dtype=model.dtype, device=dev).masked_fill(~m, torch.finfo(model.dtype).min)
    if translator is not None and hasattr(translator, "prepare"):
        translator.prepare(model)                        # v7 NativeWriter: bind Ouro's K/V projections, fold its decoder
    rstate = getattr(model, "_reader_state", None)       # v7 deep-loop reader LoRA (adapters of the running loop)
    cache = LoopCache(L, K, cache_mode, kv_transform, None if oracle_kv else translator)
    cache.prompt_mask = am

    def run_loops(h, mask_, pos_, prev_tok, phase):
        """Run up to K loops; after each loop compute features at the last position and ask the rule."""
        pe = mm.rotary_emb(h, pos_)
        stopped = finished.clone()
        exit_loop = torch.full((B,), K - 1, dtype=torch.long, device=dev)
        choice = torch.zeros(B, dtype=torch.long, device=dev)
        cum_keep = torch.ones(B, device=dev)
        prev_h, steps, hks = None, [], []
        n_comp, z_first = 0, None
        for k in range(K):
            if rstate is not None: rstate.loop = k
            for layer in mm.layers[:L]:
                h = layer(h, attention_mask=mask_, position_ids=pos_, past_key_value=cache, use_cache=True,
                          cache_position=None, position_embeddings=pe, current_ut=k)
            if rstate is not None: rstate.loop = -1
            h = mm.norm(h)
            n_comp = k + 1
            hk = h[:, -1]
            hks.append(hk)
            logits = model.lm_head(hk).float()
            logits[:, 3] = float("-inf")                    # never enter Ouro's <think> mode
            logp = logits.log_softmax(-1); p = logp.exp()
            top2 = p.topk(2, -1).values
            lam = torch.sigmoid(mm.early_exit_gate(hk).float().squeeze(-1))
            cum_keep = cum_keep * (1 - lam)
            arg = logits.argmax(-1)
            emit = arg
            if contrast:
                if k == 0:
                    z_first = logits
                else:
                    zc = logits + contrast * (logits - z_first)
                    zc[:, 3] = float("-inf")
                    emit = torch.nan_to_num(zc, nan=float("-inf")).argmax(-1)
            f = {"p1": top2[:, 0], "margin": top2[:, 0] - top2[:, 1],
                 "ent": torch.nan_to_num(-(p * logp).sum(-1)), "gate": lam, "cum_exit": 1 - cum_keep,
                 "cos": F.cosine_similarity(hk.float(), prev_h.float(), -1) if prev_h is not None else torch.zeros(B, device=dev),
                 "arg": arg, "loop": torch.full((B,), k, device=dev)}
            if tt is not None:
                f["type"] = tt[arg]; f["prev_type"] = tt[prev_tok]
            if k == 0 and translator is not None and hasattr(translator, "risk"):
                f["risk"] = translator.risk(hk.float())          # v7 memory-aware exit (MemAware rule)
            prev_h = hk
            stop_now = rule(f, k) if k < K - 1 else torch.ones(B, dtype=torch.bool, device=dev)
            newly = stop_now & ~stopped
            exit_loop[newly] = k; choice[newly] = emit[newly]
            stopped |= newly
            if log_features:
                steps.append({x: f[x].detach().cpu() for x in ("arg", "p1", "ent", "margin", "gate", "cos")})
            if phase == "decode" and bool(stopped.all()) and not oracle_kv:
                break
        return choice, exit_loop, n_comp, steps, hks

    # ---- prefill: all loops for the prompt (cache keeps every loop); rule only picks the logits for token 1
    finished = torch.zeros(B, dtype=torch.bool, device=dev)
    h0 = mm.embed_tokens(ids)
    choice, exit_loop, n_comp, steps, _ = run_loops(h0, prep(mask), pos, ids[:, -1], "prefill")
    cache.phase = "decode"

    out = [[] for _ in range(B)]; exits = [[] for _ in range(B)]; logs = [[] for _ in range(B)]
    loops_computed = []
    cur = choice
    force = force or {}

    def record(tok_ids, ex, st):
        for b in range(B):
            if finished[b]:
                continue
            g = len(out[b])
            t_id = int(tok_ids[b])
            if b in force and g in force[b]:
                t_id = force[b][g]; tok_ids[b] = t_id
            out[b].append(t_id); exits[b].append(int(ex[b]) + 1)
            if log_features:
                logs[b].append({x: [round(float(s[x][b]), 5) if x != "arg" else int(s[x][b]) for s in st] for x in st[0]})
            if t_id == eos:
                finished[b] = True
            elif stops:
                tail = tok.decode(out[b][-16:], skip_special_tokens=True)
                if any(s in tail for s in stops):
                    finished[b] = True
        return tok_ids

    cur = record(cur, exit_loop, steps)
    for t in range(max_new - 1):
        if bool(finished.all()):
            break
        G = cache.gen_len
        pos_t = (n_real + t).view(B, 1)
        mask_t = torch.cat([am, torch.ones(B, G + 1, dtype=torch.bool, device=dev)], -1)[:, None, None, :]
        h = mm.embed_tokens(cur.view(B, 1))
        prev_tok = cur.clone()
        choice, exit_loop, n_comp, steps, hks = run_loops(h, prep(mask_t), pos_t, prev_tok, "decode")
        kv_exit = torch.full_like(exit_loop, n_comp - 1) if oracle_kv else exit_loop.clamp(max=n_comp - 1)
        if cache.translator is not None:
            cache.h_exit = torch.stack(hks)[kv_exit, torch.arange(B, device=dev)]
        if cache.ctx_on:                                     # v6: embedding of the token this step emitted
            cache.e_next = mm.embed_tokens(choice).float()
        cache.commit(kv_exit, n_comp)   # (finished rows may hold the default K-1, hence the clamp)
        loops_computed.append(n_comp)
        cur = record(choice, exit_loop, steps)

    res = []
    for b in range(B):
        ids_b = [i for i in out[b] if i != eos]
        raw = tok.decode(ids_b, skip_special_tokens=True)
        text = raw
        for s in (stops or []):
            j = text.find(s)
            if j != -1:
                text = text[:j]
        res.append(dict(raw=raw, text=text, ids=ids_b, n_new=len(out[b]), exits=exits[b], hit_max=len(out[b]) >= max_new,
                        avg_exit=round(sum(exits[b]) / max(1, len(exits[b])), 3), n_prompt=int(n_real[b]),
                        log=logs[b] if log_features else None))
    return res, loops_computed


# ----------------------------------------------------------------------------------------- benchmark runner
def config_tag(cache_mode, rule, oracle_kv=False, translator=None, contrast=None):
    return (f"{cache_mode}_{rule.name}" + ("_oraclekv" if oracle_kv else "")
            + (f"_{translator.name}" if translator is not None else "") + (f"_cd{contrast}" if contrast else ""))


def run_ee_config(model, tok, bench, rule, out_dir, cache_mode="shared", limit=None, log=print, max_batch=16,
                  token_types=None, kv_transform=None, tag=None, save_features=True, oracle_kv=False, translator=None,
                  contrast=None):
    """Like eval_pipeline.run_config, but generation goes through ee_generate. Resumable."""
    from prompts import BENCHES, build_prompt, code_prefix
    from eval_pipeline import load_items, read_jsonl, score, now, kv_bytes_per_token, SAFETY_MARGIN_GB
    base, _, style = bench.partition("@")
    base, _, split = base.partition("-")          # "gsm8k-dev" -> gsm8k settings on the dev set
    assert split in ("", "dev", "rest"), bench
    cfg = BENCHES[base]
    tag = tag or config_tag(cache_mode, rule, oracle_kv, translator, contrast)
    out_dir = Path(out_dir)
    (out_dir / "generations").mkdir(parents=True, exist_ok=True)
    gen_f = out_dir / "generations" / f"{bench}__{tag}.jsonl"
    feat_f = out_dir / "features" / f"{bench}__{tag}.jsonl"
    if save_features: feat_f.parent.mkdir(parents=True, exist_ok=True)

    items = load_items(base, limit, split or None)
    done = {r["id"] for r in read_jsonl(gen_f)} if gen_f.exists() else set()
    for fpath in (gen_f, feat_f):
        if fpath.exists() and fpath.stat().st_size and not fpath.read_bytes().endswith(b"\n"):
            with open(fpath, "a", encoding="utf-8") as fx: fx.write("\n")
    todo = [it for it in items if it["id"] not in done]
    log(f"[{now()}] EE {bench} [{tag}]: {len(items)} items, {len(done)} done, {len(todo)} to run")
    prompts = {it["id"]: build_prompt(base, it, style or None) for it in todo}
    prefixes = {it["id"]: code_prefix(base, it, style or None) for it in todo} if base in ("humaneval", "mbpp") else {}
    lens = {i: len(tok(p)["input_ids"]) for i, p in prompts.items()}
    todo.sort(key=lambda it: lens[it["id"]])
    K = getattr(model.config, "total_ut_steps", 4)

    def plan(seq_prompt):
        if not torch.cuda.is_available():
            return max_batch
        free, _ = torch.cuda.mem_get_info()
        free += torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        per_tok_loop = kv_bytes_per_token(model, 1)
        gen_copies = 1 if cache_mode == "shared" else K
        per_seq = per_tok_loop * (K * seq_prompt + gen_copies * cfg["max_new"]) * 1.3
        return int(max(1, min(max_batch, (free - SAFETY_MARGIN_GB * 1e9) // per_seq)))

    i, t0, n_done, ceiling = 0, time.time(), 0, max_batch
    while i < len(todo):
        bs = min(plan(lens[todo[min(len(todo), i + ceiling) - 1]["id"]]), ceiling)
        batch = todo[i:i + bs]
        try:
            tb = time.time()
            res, lc = ee_generate(model, tok, [prompts[it["id"]] for it in batch], cfg["max_new"], cfg["stops"], rule,
                                  cache_mode=cache_mode, K=K, kv_transform=kv_transform, token_types=token_types,
                                  log_features=save_features, oracle_kv=oracle_kv, translator=translator, contrast=contrast)
            dt = time.time() - tb
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise
            ceiling = max(1, len(batch) // 2); log(f"  OOM -> max batch {ceiling}"); continue
        with open(gen_f, "a", encoding="utf-8") as f, (open(feat_f, "a", encoding="utf-8") if save_features else contextlib.nullcontext()) as ff:
            for it, r in zip(batch, res):
                ok, pred = score(base, r["text"], it)
                rec = {"id": it["id"], "rule": rule.name, "cache": cache_mode, "oracle_kv": oracle_kv,
                       "translator": getattr(translator, "name", None), "contrast": contrast, "text": r["text"], "raw": r["raw"],
                       "pred": pred, "correct": ok, "n_new": r["n_new"], "n_prompt": r["n_prompt"], "hit_max": r["hit_max"],
                       "avg_exit": r["avg_exit"], "exit_hist": [r["exits"].count(k) for k in range(1, K + 1)],
                       "batch_size": len(batch), "batch_seconds": round(dt, 2),
                       "batch_loops_computed": round(sum(lc) / max(1, len(lc)), 3)}
                if base in ("humaneval", "mbpp"):
                    rec["prompt"] = prefixes[it["id"]]
                f.write(json.dumps(rec) + "\n")
                if save_features:
                    ff.write(json.dumps({"id": it["id"], "exits": r["exits"], "log": r["log"]}) + "\n")
        i += len(batch); n_done += len(batch)
        el = time.time() - t0
        log(f"  [{now()}] EE {bench} [{tag}] {len(done) + n_done}/{len(items)} | batch {len(batch)} {dt:.0f}s | "
            f"avg exit {sum(r['avg_exit'] for r in res) / len(res):.2f} | batch loops {sum(lc) / max(1, len(lc)):.2f} | "
            f"ETA {el / n_done * (len(todo) - n_done) / 60:.0f} min")
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    return summarize_ee(gen_f, base)


def summarize_ee(gen_f, base):
    from eval_pipeline import read_jsonl
    recs = read_jsonl(gen_f)
    toks = sum(r["n_new"] for r in recs)
    s = {"n": len(recs), "gen_tokens": toks,
         "avg_exit_per_token": round(sum(r["avg_exit"] * r["n_new"] for r in recs) / max(1, toks), 3),
         "avg_batch_loops": round(sum(r["batch_loops_computed"] for r in recs) / max(1, len(recs)), 3),
         "hit_max": sum(r["hit_max"] for r in recs), "avg_gen_len": round(toks / max(1, len(recs)), 1),
         "minutes": round(sum(r["batch_seconds"] / r["batch_size"] for r in recs) / 60, 1)}
    if base in ("gsm8k", "math500"):
        s["acc_live"] = round(sum(bool(r["correct"]) for r in recs) / max(1, len(recs)), 4)
    return s


def run_ee_plan(run_id, model, tok, plan, out_root, limit=None, max_batch=16, token_types=None):
    """plan: list of (bench, rule, cache_mode) or (bench, rule, cache_mode, opts) with opts e.g. {"oracle_kv": True}.
    Stops cleanly on a fatal GPU error (restart kernel + rerun to resume)."""
    from eval_pipeline import now
    out_dir = Path(out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "progress.log", "a", encoding="utf-8")
    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()
    sum_f = out_dir / "summary.json"
    summary = json.loads(sum_f.read_text()) if sum_f.exists() else {}
    log(f"===== {run_id} start {now()} | plan {[(p[0], p[1].name) + tuple(p[2:]) for p in plan]} | limit {limit}")
    for entry in plan:
        bench, rule, cmode = entry[:3]
        opts = entry[3] if len(entry) > 3 else {}
        tag = config_tag(cmode, rule, opts.get("oracle_kv", False), opts.get("translator"), opts.get("contrast"))
        try:
            s = run_ee_config(model, tok, bench, rule, out_dir, cache_mode=cmode, limit=limit, log=log,
                              max_batch=max_batch, token_types=token_types, **opts)
        except Exception as e:
            import traceback
            log(f"!! {bench} {tag} failed: {e!r}\n{traceback.format_exc()}")
            if type(e).__name__ == "AcceleratorError" or "CUDA error" in str(e):
                log("!!!! FATAL GPU ERROR - restart the kernel and run the same cell again to resume"); logf.close()
                raise RuntimeError("GPU crashed (CUDA error). Restart the kernel and re-run this cell.") from e
            continue
        # re-read before writing so parallel jobs on the same run folder never erase each other's entries
        summary = json.loads(sum_f.read_text()) if sum_f.exists() else {}
        summary[f"{bench}__{tag}"] = s
        tmp = sum_f.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(summary, indent=2)); os.replace(tmp, sum_f)
        log(f"== done {bench} [{tag}]: {json.dumps(s)}")
    log(f"===== {run_id} finished {now()}"); logf.close()
    return summary
