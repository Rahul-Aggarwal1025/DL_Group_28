"""Note translator: predicts the memory (K/V) a token WOULD have written at the loops it skipped.

Why (Run 008): with per-token early exit the stop decisions are mostly fine; the damage comes from the memory an
early-stopped token leaves for later tokens. Copy-forward (its exit-loop K/V reused at deeper loops) loses ~17 pts on
GSM8K vs the true per-loop K/V (oracle). Each deeper loop needs its own K/V (one shared K/V still loses ~8 pts).

What it learns (Ouro frozen): for every layer l and every pair (exit loop e -> skipped loop k > e)
    delta_K, delta_V = f_{l,e,k}( K_e (RoPE removed), V_e, h_e )        K_k ~= K_e + delta_K,  V_k ~= V_e + delta_V
  h_e = the token's hidden state after loop e (what the stop rule looked at). f = low-rank MLP with zero-initialised
  output, so an untrained translator == copy-forward exactly. Deltas are predicted in un-rotated key space (RoPE is
  linear, so rope(K_e_raw + d) = K_e + rope(d)); inputs are RMS-normalised and deltas are scaled by the input RMS.

Training data = teacher forcing: the model's own 4-loop generations on held-out training prompts (GSM8K train, MBPP
tasks not in MBPP+), one full-sequence 4-loop forward gives the true K/V at every loop for every position.
Loss = error relative to copy-forward, per layer, separately for K and V:  ||pred - d||^2 / ||d||^2  (1.0 = no better
than copy-forward, 0.0 = perfect).
"""
import io, json, math, os, random, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------- RoPE helpers
def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def unrope(k, cos, sin):
    """Inverse of Ouro's apply_rotary_pos_emb for keys. k: B,H,T,D ; cos/sin: B,T,D."""
    c, s = cos.unsqueeze(1).to(k.dtype), sin.unsqueeze(1).to(k.dtype)
    return k * c - rotate_half(k) * s


def rope(k, cos, sin):
    c, s = cos.unsqueeze(1).to(k.dtype), sin.unsqueeze(1).to(k.dtype)
    return k * c + rotate_half(k) * s


def _rms(x, eps=1e-6):
    return x.pow(2).mean(-1, keepdim=True).add(eps).sqrt()


# ----------------------------------------------------------------------------------------- model
class KVTranslator(nn.Module):
    def __init__(self, L, K, hidden, kv_dim, rank=128, use_h=True, name="tr"):
        super().__init__()
        self.L, self.K, self.hidden, self.kv_dim, self.rank, self.use_h, self.name = L, K, hidden, kv_dim, rank, use_h, name
        self.pairs = [(e, k) for e in range(K - 1) for k in range(e + 1, K)]
        self.pidx = {p: i for i, p in enumerate(self.pairs)}
        P, din = len(self.pairs), 2 * kv_dim + (hidden if use_h else 0)
        self.down = nn.Parameter(torch.randn(L, P, din, rank) / math.sqrt(din))
        self.b1 = nn.Parameter(torch.zeros(L, P, rank))
        self.up = nn.Parameter(torch.zeros(L, P, rank, 2 * kv_dim))      # zero init -> starts as copy-forward
        self.b2 = nn.Parameter(torch.zeros(L, P, 2 * kv_dim))

    def config(self):
        return dict(L=self.L, K=self.K, hidden=self.hidden, kv_dim=self.kv_dim, rank=self.rank, use_h=self.use_h, name=self.name)

    def __repr__(self):
        return f"KVTranslator({self.name}, rank={self.rank}, pairs={len(self.pairs)})"

    def _x(self, kr, vr, h):
        rk, rv = _rms(kr), _rms(vr)
        parts = [kr / rk, vr / rv] + ([h / _rms(h)] if self.use_h else [])
        return torch.cat(parts, -1), rk, rv

    def deltas(self, p, kr, vr, h, layers=None):
        """Training form. kr, vr: [L', N, kv] (RoPE removed), h: [N, hidden]. Returns predicted (dK, dV): [L', N, kv]."""
        ls = slice(None) if layers is None else layers
        x, rk, rv = self._x(kr, vr, h.unsqueeze(0).expand(kr.shape[0], -1, -1))
        z = F.gelu(torch.einsum("lnd,ldr->lnr", x, self.down[ls, p]) + self.b1[ls, p].unsqueeze(1))
        out = torch.einsum("lnr,lro->lno", z, self.up[ls, p]) + self.b2[ls, p].unsqueeze(1)
        dk, dv = out.split(self.kv_dim, -1)
        return dk * rk, dv * rv

    def _delta_one(self, layer, p, kr, vr, h, c=None):
        """c: context vector [N, ctx_dim] (ContextKVTranslator only; None = the plain per-token translator)."""
        x, rk, rv = self._x(kr, vr, h)
        pre = x @ self.down[layer, p] + self.b1[layer, p]
        if c is not None:
            pre = pre + c @ self.ctx_out[layer, p]
        z = F.gelu(pre)
        dk, dv = (z @ self.up[layer, p] + self.b2[layer, p]).split(self.kv_dim, -1)
        return dk * rk, dv * rv

    @torch.no_grad()
    def translate(self, ek, ev, h, exit_loop, layer, cos, sin, ctx=None, e_next=None):
        """Inference form (called by early_exit.LoopCache.commit for one layer, one decode step).
        ek, ev: B,H,1,D (ek has RoPE applied, as in the cache); h: B,hidden (hidden state at each row's exit loop);
        exit_loop: B (long). Returns {k: (K_k, V_k)} for k = 1..K-1, each B,H,1,D; rows with exit_loop >= k are
        returned unchanged (the caller uses their true K/V there).
        ctx = (ck, cv, valid) [B, W, ctx_dim] x2 + [B, W] and e_next [B, hidden]: only for ContextKVTranslator."""
        B, H, _, D = ek.shape
        kr = unrope(ek.float(), cos.float(), sin.float()).permute(0, 2, 1, 3).reshape(B, H * D)
        vr = ev.float().permute(0, 2, 1, 3).reshape(B, H * D)
        hf = h.float()
        c = None
        if getattr(self, "uses_context", False):
            c = self.context(layer, kr, vr, hf, e_next.float(), ctx[0], ctx[1], ctx[2])
        out = {}
        for k in range(1, self.K):
            dk = torch.zeros_like(kr); dv = torch.zeros_like(vr)
            for e in range(k):
                rows = exit_loop == e
                if bool(rows.any()):
                    a, b = self._delta_one(layer, self.pidx[(e, k)], kr[rows], vr[rows], hf[rows],
                                           None if c is None else c[rows])
                    dk[rows], dv[rows] = a, b
            dk = dk.view(B, 1, H, D).permute(0, 2, 1, 3)
            dv = dv.view(B, 1, H, D).permute(0, 2, 1, 3)
            out[k] = ((ek.float() + rope(dk, cos.float(), sin.float())).to(ek.dtype), (ev.float() + dv).to(ev.dtype))
        return out


class ContextKVTranslator(KVTranslator):
    """v6 (Run 016): the per-token translator + a CONTEXT branch.

    Why (C089): the remaining errors start at hard tokens that read the translated deep memory of easy NEIGHBOURS; the
    per-token MLP cannot see context. Design (EAGLE-style tiny attention on frozen features, C095):
      context features of every token s (per layer): f_s = [K_s / rms, V_s / rms] at LOOP 1 (RoPE removed) - loop 1 is
          always computed, for prompt and generated tokens alike; projected once per token to ck_s, cv_s (ctx_dim each).
      query of the translated token t: [x_t (its exit-loop K, V, h as in the base translator), e_{t+1}/rms] @ ctx_q,
          e_{t+1} = input embedding of the token t emitted (known at exit time; EAGLE's 'one step ahead' token).
      c_t = softmax(q.ck/sqrt(d) + learned relative-position bias) over the last `window` tokens (incl. t) @ cv
            + e_{t+1}/rms @ ctx_e
      the base MLP's hidden pre-activation for pair (e -> k) gets + c_t @ ctx_out[l, pair]; ctx_out is zero-initialised,
          so a fresh v6 built from v5 computes EXACTLY v5's output (make_context_translator).
    Extra cost per token per layer ~ (din+hidden)*ctx + 2*kv*2*ctx MACs (~0.02 Ouro loop at ctx_dim 64)."""
    uses_context = True

    def __init__(self, L, K, hidden, kv_dim, rank=128, use_h=True, name="tr", ctx_dim=64, window=64):
        super().__init__(L, K, hidden, kv_dim, rank, use_h, name)
        self.ctx_dim, self.window = ctx_dim, window
        P, din = len(self.pairs), 2 * kv_dim + (hidden if use_h else 0)
        self.ctx_q = nn.Parameter(torch.randn(L, din + hidden, ctx_dim) / math.sqrt(din + hidden))
        self.ctx_k = nn.Parameter(torch.randn(L, 2 * kv_dim, ctx_dim) / math.sqrt(2 * kv_dim))
        self.ctx_v = nn.Parameter(torch.randn(L, 2 * kv_dim, ctx_dim) / math.sqrt(2 * kv_dim))
        self.ctx_e = nn.Parameter(torch.randn(L, hidden, ctx_dim) / math.sqrt(hidden))
        self.ctx_pos = nn.Parameter(torch.zeros(L, window))                        # index window-1 = the token itself
        self.ctx_out = nn.Parameter(torch.zeros(L, P, ctx_dim, rank))              # zero init -> == base translator

    def config(self):
        d = super().config(); d.update(ctx_dim=self.ctx_dim, window=self.window)
        return d

    def __repr__(self):
        return f"ContextKVTranslator({self.name}, rank={self.rank}, ctx_dim={self.ctx_dim}, window={self.window})"

    def ctx_proj(self, layer, k, v, cos, sin):
        """Context keys/values of tokens from their LOOP-1 K (RoPE applied, as in the cache) and V: k, v [B, T, H, D],
        cos/sin [B, T, D]. Returns (ck, cv) [B, T, ctx_dim] float32."""
        B, T, H, D = k.shape
        kr = unrope(k.float().transpose(1, 2), cos.float(), sin.float()).transpose(1, 2).reshape(B, T, H * D)
        vr = v.float().reshape(B, T, H * D)
        f = torch.cat([kr / _rms(kr), vr / _rms(vr)], -1)
        return f @ self.ctx_k[layer], f @ self.ctx_v[layer]

    def context(self, layer, kr, vr, h, e, ck, cv, valid):
        """kr, vr [N, kv] (exit loop, RoPE removed), h [N, hidden], e [N, hidden] (embedding of the emitted next token),
        ck, cv [N, W, ctx_dim] (oldest first, last = the token itself), valid [N, W] bool. Returns c [N, ctx_dim]."""
        x, _, _ = self._x(kr, vr, h)
        en = e / _rms(e)
        q = torch.cat([x, en], -1) @ self.ctx_q[layer]
        s = torch.einsum("nd,nwd->nw", q, ck) / math.sqrt(self.ctx_dim) + self.ctx_pos[layer]
        a = torch.softmax(s.masked_fill(~valid, float("-inf")), -1)
        return torch.einsum("nw,nwd->nd", torch.nan_to_num(a), cv) + en @ self.ctx_e[layer]


def make_context_translator(base_ckpt, out_path, name, ctx_dim=64, window=64, seed=0):
    """v6 init: copy a trained per-token translator (e.g. v5) into a ContextKVTranslator; new context weights random,
    ctx_out zero -> outputs identical to the base translator. Saved like any translator (load_translator reads it)."""
    base, extra = load_translator(base_ckpt)
    cfg = base.config(); cfg.update(name=name, ctx_dim=ctx_dim, window=window)
    torch.manual_seed(seed)
    tr = ContextKVTranslator(**cfg)
    missing, unexpected = tr.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(m.startswith("ctx_") for m in missing), (missing, unexpected)
    save_translator(tr, out_path, extra={"init_from": base.name, "ctx_dim": ctx_dim, "window": window})
    return tr


class EvoKVTranslator(KVTranslator):
    """Idea 1b (professor's feedback, 22 Nov; Run 022): learn from the KV EVOLUTION across loops.
    For a token that stopped at loop e >= 2, the translator also sees its LOOP-1 K/V (RoPE removed, RMS-normed) next to
    its exit-loop K/V/h, so it can extrapolate how this token's memory moves from loop to loop (loop 1 -> e -> deeper).
    Extra input enters the hidden pre-activation of the pairs with e >= 1 (0-based) through ctx_evo[l, pair] (2*kv x rank),
    ZERO-initialised -> a fresh EvoKVTranslator built from a trained translator computes exactly its output.
    Named ctx_* so train_translator_e2e(freeze_old=True) trains ONLY the new branch. Loop-1 exits are unchanged.
    Extra cost: 2*kv*rank MACs per (layer, evo pair) of a token that stopped at loop 2 or 3."""
    uses_k0 = True

    def __init__(self, L, K, hidden, kv_dim, rank=128, use_h=True, name="tr", evo=True):
        super().__init__(L, K, hidden, kv_dim, rank, use_h, name)
        self.evo_pairs = [i for i, (e, k) in enumerate(self.pairs) if e >= 1]
        self.evo_idx = {p: j for j, p in enumerate(self.evo_pairs)}
        self.ctx_evo = nn.Parameter(torch.zeros(L, len(self.evo_pairs), 2 * kv_dim, rank))

    def config(self):
        d = super().config(); d["evo"] = True
        return d

    def __repr__(self):
        return f"EvoKVTranslator({self.name}, rank={self.rank}, use_h={self.use_h}, evo pairs={len(self.evo_pairs)})"

    def _delta_one(self, layer, p, kr, vr, h, c=None, kv0=None):
        x, rk, rv = self._x(kr, vr, h)
        pre = x @ self.down[layer, p] + self.b1[layer, p]
        if kv0 is not None and p in self.evo_idx:
            k0, v0 = kv0
            pre = pre + torch.cat([k0 / _rms(k0), v0 / _rms(v0)], -1) @ self.ctx_evo[layer, self.evo_idx[p]]
        z = F.gelu(pre)
        dk, dv = (z @ self.up[layer, p] + self.b2[layer, p]).split(self.kv_dim, -1)
        return dk * rk, dv * rv

    @torch.no_grad()
    def translate(self, ek, ev, h, exit_loop, layer, cos, sin, ctx=None, e_next=None, k0=None, v0=None):
        """As KVTranslator.translate; k0, v0: B,H,1,D = the token's LOOP-1 K (RoPE applied) and V (engine passes them)."""
        B, H, _, D = ek.shape
        kr = unrope(ek.float(), cos.float(), sin.float()).permute(0, 2, 1, 3).reshape(B, H * D)
        vr = ev.float().permute(0, 2, 1, 3).reshape(B, H * D)
        k0r = unrope(k0.float(), cos.float(), sin.float()).permute(0, 2, 1, 3).reshape(B, H * D)
        v0r = v0.float().permute(0, 2, 1, 3).reshape(B, H * D)
        hf = h.float()
        out = {}
        for k in range(1, self.K):
            dk = torch.zeros_like(kr); dv = torch.zeros_like(vr)
            for e in range(k):
                rows = exit_loop == e
                if bool(rows.any()):
                    a, b = self._delta_one(layer, self.pidx[(e, k)], kr[rows], vr[rows], hf[rows], None,
                                           (k0r[rows], v0r[rows]) if e >= 1 else None)
                    dk[rows], dv[rows] = a, b
            dk = dk.view(B, 1, H, D).permute(0, 2, 1, 3)
            dv = dv.view(B, 1, H, D).permute(0, 2, 1, 3)
            out[k] = ((ek.float() + rope(dk, cos.float(), sin.float())).to(ek.dtype), (ev.float() + dv).to(ev.dtype))
        return out


def make_evo_translator(base_ckpt, out_path, name):
    """Idea 1b init: copy a trained plain translator (e.g. tiny) into an EvoKVTranslator with ctx_evo = 0 (== base)."""
    base, extra = load_translator(base_ckpt)
    assert type(base) is KVTranslator, "build from a plain KVTranslator"
    cfg = base.config(); cfg.update(name=name, evo=True)
    tr = EvoKVTranslator(**cfg)
    missing, unexpected = tr.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and missing == ["ctx_evo"], (missing, unexpected)
    save_translator(tr, out_path, extra={"init_from": base.name})
    return tr


def shrink_translator(base_ckpt, out_path, name, rank=None, use_h=None):
    """Cheaper translator initialised from a trained one (Run 018 architecture ablations).
    rank < base rank: keep, per (layer, pair), the hidden units with the largest |down column| * |up row| (weight-based
        importance); use_h=False: drop the hidden-state input (the h rows of `down`). Biases/rows of kept units are
        copied, so with rank = base rank and use_h unchanged the output is identical to the base translator. Fine-tune
        afterwards (train_translator_e2e with init_ckpt=out_path) to recover from the cut."""
    base, extra = load_translator(base_ckpt)
    assert not getattr(base, "uses_context", False), "shrink a plain KVTranslator"
    rank = rank or base.rank
    use_h = base.use_h if use_h is None else use_h
    assert rank <= base.rank and (base.use_h or not use_h)
    cfg = base.config(); cfg.update(name=name, rank=rank, use_h=use_h)
    tr = KVTranslator(**cfg)
    din = 2 * base.kv_dim + (base.hidden if use_h else 0)
    with torch.no_grad():
        imp = base.down.norm(dim=2) * base.up.norm(dim=3)                       # L,P,rank_base
        keep = imp.topk(rank, dim=-1).indices.sort(-1).values                   # L,P,rank
        idx_d = keep[:, :, None, :].expand(-1, -1, base.down.shape[2], -1)
        tr.down.copy_(torch.gather(base.down, 3, idx_d)[:, :, :din])
        tr.b1.copy_(torch.gather(base.b1, 2, keep))
        tr.up.copy_(torch.gather(base.up, 2, keep[..., None].expand(-1, -1, -1, base.up.shape[3])))
        tr.b2.copy_(base.b2)
    save_translator(tr, out_path, extra={"init_from": base.name, "rank": rank, "use_h": use_h})
    return tr


# ----------------------------------------------------------------------------------------- save / load
def _write_chunked(data: bytes, path, chunk=4 << 20):
    """HPC home (Lustre) rejects single huge writes (Errno 14); 4 MB chunks are fine (see hpc_context.md)."""
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        for i in range(0, len(data), chunk):
            f.write(data[i:i + chunk]); f.flush()
    os.replace(tmp, path)


def save_translator(tr, path, extra=None):
    buf = io.BytesIO()
    torch.save({"config": tr.config(), "state": {k: v.detach().to(torch.bfloat16).cpu() for k, v in tr.state_dict().items()},
                "extra": extra or {}}, buf)
    _write_chunked(buf.getvalue(), path)


def load_translator(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["config"].get("kind") == "native":                       # v7 NativeMem writer (Run 019)
        from native_mem import NativeWriter
        tr = NativeWriter(**{k: v for k, v in ck["config"].items() if k != "kind"})
        tr.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        return tr.to(device).eval(), ck.get("extra", {})
    cls = ContextKVTranslator if "ctx_dim" in ck["config"] else EvoKVTranslator if ck["config"].get("evo") else KVTranslator
    tr = cls(**ck["config"])
    tr.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    return tr.to(device).eval(), ck.get("extra", {})


# ----------------------------------------------------------------------------------------- capture true per-loop K/V
class _CaptureCache:
    """Stands in for the KV cache during one full-sequence forward; keeps (RoPE-removed) K and V at selected positions."""
    def __init__(self, L, K, sel_b, sel_t):
        self.L, self.sel_b, self.sel_t = L, sel_b, sel_t
        self.Kc = [[None] * L for _ in range(K)]
        self.Vc = [[None] * L for _ in range(K)]

    def update(self, key, value, idx, cache_kwargs=None):
        loop, layer = divmod(idx, self.L)
        kr = unrope(key[self.sel_b, :, self.sel_t].float().unsqueeze(2),                # n,H,1,D (float, as at inference)
                    cache_kwargs["cos"][self.sel_b, self.sel_t].float().unsqueeze(1), cache_kwargs["sin"][self.sel_b, self.sel_t].float().unsqueeze(1))
        self.Kc[loop][layer] = kr.squeeze(2).flatten(1).to(key.dtype)                   # n, H*D
        self.Vc[loop][layer] = value[self.sel_b, :, self.sel_t].flatten(1)
        return key, value


@torch.no_grad()
def capture_loop_kv(model, ids, am, sel_b, sel_t):
    """Full 4-loop forward over left-padded sequences. Returns Kc, Vc: [K, L, n, kv] and Hc: [K, n, hidden]
    for the n selected (row, position) pairs. Same mask / positions as early_exit.ee_generate's prefill."""
    mm, L = model.model, model.config.num_hidden_layers
    K = getattr(model.config, "total_ut_steps", 4)
    dev = ids.device
    B, T = ids.shape
    pos = (am.long().cumsum(-1) - 1).clamp(min=0)
    eye = torch.eye(T, dtype=torch.bool, device=dev)
    mask = (torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev))[None, None] & am[:, None, None, :]) | eye[None, None]
    if getattr(model.config, "_attn_implementation", "sdpa") == "eager":
        mask = torch.zeros(mask.shape, dtype=model.dtype, device=dev).masked_fill(~mask, torch.finfo(model.dtype).min)
    cache = _CaptureCache(L, K, sel_b, sel_t)
    h = mm.embed_tokens(ids)
    pe = mm.rotary_emb(h, pos)
    Hc = []
    for k in range(K):
        for layer in mm.layers[:L]:
            h = layer(h, attention_mask=mask, position_ids=pos, past_key_value=cache, use_cache=True,
                      cache_position=None, position_embeddings=pe, current_ut=k)
        h = mm.norm(h)
        Hc.append(h[sel_b, sel_t])
    Kc = torch.stack([torch.stack(x) for x in cache.Kc])
    Vc = torch.stack([torch.stack(x) for x in cache.Vc])
    return Kc, Vc, torch.stack(Hc)


# ----------------------------------------------------------------------------------------- training data (generation)
@torch.no_grad()
def generate_train_data(model, tok, rows, out_f, max_batch=16, log=print):
    """Normal 4-loop Ouro (HF generate) on training prompts; stores token ids. Resumable (append-only jsonl)."""
    from prompts import BENCHES, build_prompt
    out_f = Path(out_f); out_f.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_f.exists():
        for l in open(out_f, encoding="utf-8"):
            try: done.add(json.loads(l)["id"])
            except Exception: pass
    todo = [r for r in rows if r["id"] not in done]
    log(f"train-data generation: {len(rows)} prompts, {len(done)} done, {len(todo)} to run")
    for r in todo:
        base, _, style = r["bench"].partition("@")     # e.g. "humaneval@instruct" (Run 015 code prompts)
        r["_prompt"] = build_prompt(base, r, style or None)
        r["_ids"] = tok(r["_prompt"])["input_ids"]
    todo.sort(key=lambda r: (r["bench"], len(r["_ids"])))
    t0, n, nb = time.time(), 0, 0
    i = 0
    while i < len(todo):
        bench = todo[i]["bench"]
        batch = [r for r in todo[i:i + max_batch] if r["bench"] == bench]
        cfg = BENCHES[bench.partition("@")[0]]
        enc = tok([r["_prompt"] for r in batch], return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=cfg["max_new"], do_sample=False, suppress_tokens=[3],
                             pad_token_id=tok.pad_token_id, stop_strings=cfg["stops"], tokenizer=tok)
        new = out[:, enc["input_ids"].shape[1]:].cpu()
        with open(out_f, "a", encoding="utf-8") as f:
            for b, r in enumerate(batch):
                ids = new[b].tolist()
                nn_ = int((new[b] != tok.pad_token_id).sum())
                f.write(json.dumps({"id": r["id"], "bench": bench, "prompt_ids": r["_ids"], "gen_ids": ids[:nn_]}) + "\n")
        i += len(batch); n += len(batch); nb += 1
        if nb % 10 == 0 or i == len(todo):
            el = time.time() - t0
            log(f"  gen {len(done) + n}/{len(rows)} | {el / 60:.1f} min | ETA {el / n * (len(todo) - n) / 60:.0f} min")
        if torch.cuda.is_available(): torch.cuda.empty_cache()


@torch.no_grad()
def generate_onpolicy_data(model, tok, rows, out_f, rule, translator, max_batch=16, log=print, prefix="op/"):
    """ON-POLICY training text (Run 015): generation by the early-exit system itself (per-loop memory, `translator` for the
    skipped loops, stop rule `rule`) instead of normal 4-loop Ouro, so the translator also trains on the kind of text it
    reads at test time. Same row format as generate_train_data; ids get `prefix`. Resumable (append-only jsonl)."""
    from prompts import BENCHES, build_prompt
    from early_exit import ee_generate
    out_f = Path(out_f); out_f.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_f.exists():
        for l in open(out_f, encoding="utf-8"):
            try: done.add(json.loads(l)["id"])
            except Exception: pass
    todo = [dict(r) for r in rows if prefix + r["id"] not in done]
    log(f"on-policy generation ({rule.name}, {getattr(translator, 'name', None)}): {len(rows)} prompts, {len(done)} done, "
        f"{len(todo)} to run")
    for r in todo:
        base, _, style = r["bench"].partition("@")
        r["_base"], r["_prompt"] = base, build_prompt(base, r, style or None)
        r["_ids"] = tok(r["_prompt"])["input_ids"]
    todo.sort(key=lambda r: (r["bench"], len(r["_ids"])))
    K = getattr(model.config, "total_ut_steps", 4)
    t0, n, nb, i, cap = time.time(), 0, 0, 0, max_batch
    while i < len(todo):
        bench = todo[i]["bench"]
        batch = [r for r in todo[i:i + cap] if r["bench"] == bench]
        cfg = BENCHES[todo[i]["_base"]]
        try:
            res, _ = ee_generate(model, tok, [r["_prompt"] for r in batch], cfg["max_new"], cfg["stops"], rule,
                                 cache_mode="full", K=K, log_features=False, translator=translator)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1: raise
            cap = max(1, len(batch) // 2); log(f"  OOM -> max batch {cap}"); continue
        with open(out_f, "a", encoding="utf-8") as f:
            for r, x in zip(batch, res):
                f.write(json.dumps({"id": prefix + r["id"], "bench": bench, "prompt_ids": r["_ids"], "gen_ids": x["ids"],
                                    "avg_exit": x["avg_exit"]}) + "\n")
        i += len(batch); n += len(batch); nb += 1
        if nb % 5 == 0 or i == len(todo):
            el = time.time() - t0
            log(f"  on-policy {len(done) + n}/{len(rows)} | {el / 60:.1f} min | ETA {el / n * (len(todo) - n) / 60:.0f} min")
        if torch.cuda.is_available(): torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------- training
def _batch_tensors(seqs, pad_id, dev, tokens_per_step, rng):
    """Left-pad prompt+gen ids; sample up to tokens_per_step generated positions (gen positions only)."""
    full = [s["prompt_ids"] + s["gen_ids"] for s in seqs]
    T = max(len(x) for x in full)
    ids = torch.full((len(full), T), pad_id, dtype=torch.long)
    am = torch.zeros((len(full), T), dtype=torch.bool)
    cand = []
    for b, (s, x) in enumerate(zip(seqs, full)):
        off = T - len(x)
        ids[b, off:] = torch.tensor(x); am[b, off:] = True
        g0 = off + len(s["prompt_ids"])
        cand += [(b, t) for t in range(g0, T)]
    if len(cand) > tokens_per_step:
        cand = rng.sample(cand, tokens_per_step)
    sb = torch.tensor([c[0] for c in cand], dtype=torch.long, device=dev)
    st = torch.tensor([c[1] for c in cand], dtype=torch.long, device=dev)
    return ids.to(dev), am.to(dev), sb, st


@torch.no_grad()
def importance_weights(model, batches):
    """v2 loss weights = what later tokens actually read from an early-stopped token's memory.
    K: for loop k, layer l, each key dim gets the mean energy |q_pair|^2 of its RoPE pair in the loop-k QUERIES
       (real tokens only). RoPE rotates pairs, so pair norms are the same before/after it and the pre-RoPE q_proj output
       suffices. With a random relative angle the attention-logit error is sum_pairs |q_pair|^2 |err_pair|^2 / 2,
       i.e. key MSE weighted by this energy.
    V: for layer l, each value dim gets the squared norm of its o_proj column (how strongly it reaches the residual).
    Each vector normalised to mean 1. batches: list of (ids, am). Returns wK [K, L, kv], wV [L, kv] float32 on device."""
    mm, c = model.model, model.config
    L, K = c.num_hidden_layers, getattr(c, "total_ut_steps", 4)
    Hq, Hkv = c.num_attention_heads, c.num_key_value_heads
    D = getattr(c, "head_dim", c.hidden_size // Hq)
    G = Hq // Hkv
    dev = next(model.parameters()).device
    acc = torch.zeros(K, L, Hkv, D // 2, device=dev)
    calls, state = [0] * L, {"am": None, "n": 0}

    def make_hook(l):
        def hook(mod, inp, out):
            k = calls[l]; calls[l] += 1
            q = out.float()[state["am"]]                                  # n_real, Hq*D
            q = q.view(q.shape[0], Hkv, G, D)
            e = (q[..., : D // 2] ** 2 + q[..., D // 2:] ** 2).sum(2)      # n_real, Hkv, D/2 (summed over query group)
            acc[k, l] += e.sum(0)
        return hook

    hooks = [mm.layers[l].self_attn.q_proj.register_forward_hook(make_hook(l)) for l in range(L)]
    try:
        for ids, am in batches:
            for l in range(L): calls[l] = 0
            state["am"] = am
            state["n"] += int(am.sum())
            one = torch.zeros(1, dtype=torch.long, device=ids.device)
            capture_loop_kv(model, ids, am, one, one + ids.shape[1] - 1)
    finally:
        for h in hooks: h.remove()
    wK = torch.cat([acc, acc], -1).reshape(K, L, Hkv * D) / max(1, state["n"])
    wK = wK / wK.mean(-1, keepdim=True)
    wV = []
    for l in range(L):
        col = (mm.layers[l].self_attn.o_proj.weight.float() ** 2).sum(0)  # Hq*D
        wV.append(col.view(Hkv, G, D).sum(1).reshape(-1))
    wV = torch.stack(wV)
    wV = wV / wV.mean(-1, keepdim=True)
    return wK.float(), wV.float()


def rel_errors(tr, Kc, Vc, Hc, grad=False, wK=None, wV=None):
    """Per pair: (rel err K, rel err V) averaged over layers, and the loss (mean over pairs, layers, K and V).
    wK [K, L, kv] / wV [L, kv] (from importance_weights): weighted errors (v2); None = plain MSE (v1).
    Either way 1.0 = no better than copy-forward."""
    res, total = {}, 0.0
    for p, (e, k) in enumerate(tr.pairs):
        kr, vr, h = Kc[e].float(), Vc[e].float(), Hc[e].float()
        tk, tv = Kc[k].float() - kr, Vc[k].float() - vr
        wk = wK[k].unsqueeze(1) if wK is not None else 1.0                    # L, 1, kv
        wv = wV.unsqueeze(1) if wV is not None else 1.0
        with torch.set_grad_enabled(grad):
            dk, dv = tr.deltas(p, kr, vr, h)
            ek = (wk * (dk - tk).pow(2)).sum((1, 2)) / (wk * tk.pow(2)).sum((1, 2)).clamp(min=1e-12)     # per layer
            ev = (wv * (dv - tv).pow(2)).sum((1, 2)) / (wv * tv.pow(2)).sum((1, 2)).clamp(min=1e-12)
            loss = (ek.mean() + ev.mean()) / 2 / len(tr.pairs)
            if grad:
                loss.backward()
        res[f"{e + 1}->{k + 1}"] = (round(float(ek.mean()), 4), round(float(ev.mean()), 4))
        total += float(loss)
    return res, total


def train_translator(model, tok, train_f, out_path, rank=128, epochs=4, seqs_per_step=8, tokens_per_step=1024,
                     lr=1e-3, val_frac=0.05, seed=0, log=print, max_steps=None, eval_every=200,
                     loss="mse", name=None, n_weight_batches=24):
    """loss="mse": v1 (plain K/V error). loss="weighted": v2 (errors weighted by what later tokens read, see
    importance_weights). Validation always reports both, so v1 and v2 are comparable."""
    assert loss in ("mse", "weighted")
    dev = model.device
    rows = [json.loads(l) for l in open(train_f, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if len(r["gen_ids"]) >= 2]
    rng = random.Random(seed); torch.manual_seed(seed)
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * val_frac))
    val, tr_rows = rows[:n_val], rows[n_val:]
    c = model.config
    hd = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
    tr = KVTranslator(c.num_hidden_layers, getattr(c, "total_ut_steps", 4), c.hidden_size, c.num_key_value_heads * hd,
                      rank=rank, name=name or (f"tr_r{rank}" if loss == "mse" else f"tr2_r{rank}w")).to(dev)
    n_params = sum(p.numel() for p in tr.parameters())
    steps_per_epoch = math.ceil(len(tr_rows) / seqs_per_step)
    total = steps_per_epoch * epochs if max_steps is None else max_steps
    opt = torch.optim.AdamW(tr.parameters(), lr=lr, weight_decay=0.0)
    warm = min(50, max(1, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    log(f"translator {tr} | {n_params / 1e6:.1f}M params | train seqs {len(tr_rows)} val {len(val)} | "
        f"{steps_per_epoch} steps/epoch x {epochs} = {total} steps")
    vrng = random.Random(seed + 1)
    val_batches = [_batch_tensors(val[i:i + seqs_per_step], tok.pad_token_id, dev, tokens_per_step, vrng)
                   for i in range(0, len(val), seqs_per_step)]
    # importance weights from training sequences only (fixed for the whole run); computed for both modes so the
    # validation can always report the weighted error too
    wrng = random.Random(seed + 2)
    wb = [_batch_tensors(tr_rows[i:i + seqs_per_step], tok.pad_token_id, dev, 1, wrng)[:2]
          for i in range(0, min(len(tr_rows), n_weight_batches * seqs_per_step), seqs_per_step)]
    wK, wV = importance_weights(model, wb)
    log(f"importance weights from {len(wb)} batches | K weight spread (max/mean) {float(wK.max()):.1f} | "
        f"V weight spread {float(wV.max()):.1f} | training loss = {loss}")
    tw = (wK, wV) if loss == "weighted" else (None, None)

    def evaluate():
        tr.eval(); agg, aggw, n = {}, {}, 0
        for ids, am, sb, st in val_batches:
            Kc, Vc, Hc = capture_loop_kv(model, ids, am, sb, st)
            r, _ = rel_errors(tr, Kc, Vc, Hc)
            rw, _ = rel_errors(tr, Kc, Vc, Hc, wK=wK, wV=wV)
            for src, dst in ((r, agg), (rw, aggw)):
                for key, (a, b) in src.items():
                    x = dst.setdefault(key, [0.0, 0.0]); x[0] += a; x[1] += b
            n += 1
        tr.train()
        f = lambda d: {key: (round(a / n, 4), round(b / n, 4)) for key, (a, b) in d.items()}
        return {"mse": f(agg), "weighted": f(aggw)}

    hist = {"val": [], "train": [], "loss": loss}
    v0 = evaluate(); hist["val"].append({"step": 0, **v0})
    log(f"  val step 0 (copy-forward = 1.0): {v0}")
    step, t0 = 0, time.time()
    for ep in range(epochs):
        rng.shuffle(tr_rows)
        for i in range(0, len(tr_rows), seqs_per_step):
            if step >= total: break
            ids, am, sb, st = _batch_tensors(tr_rows[i:i + seqs_per_step], tok.pad_token_id, dev, tokens_per_step, rng)
            Kc, Vc, Hc = capture_loop_kv(model, ids, am, sb, st)
            opt.zero_grad(set_to_none=True)
            r, lval = rel_errors(tr, Kc, Vc, Hc, grad=True, wK=tw[0], wV=tw[1])
            torch.nn.utils.clip_grad_norm_([p for p in tr.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); step += 1
            if step % 25 == 0 or step == 1:
                hist["train"].append({"step": step, "loss": round(lval, 4)})
                el = time.time() - t0
                log(f"  step {step}/{total} ep {ep + 1} | loss {lval:.4f} | {r} | {el / 60:.1f} min | ETA {el / step * (total - step) / 60:.0f} min")
            if step % eval_every == 0:
                v = evaluate(); hist["val"].append({"step": step, **v})
                log(f"  val step {step}: {v}")
            del Kc, Vc, Hc
    v = evaluate(); hist["val"].append({"step": step, **v})
    log(f"  val final (step {step}): {v}")
    save_translator(tr, out_path, extra={"history": hist, "n_train": len(tr_rows), "n_val": len(val), "steps": step,
                                         "loss": loss})
    log(f"saved {out_path}")
    return tr, hist


# ----------------------------------------------------------------------------------------- v3: end-to-end training
# v1/v2 train the translator to REPRODUCE the true deeper-loop K/V. v2 showed that a lower reconstruction error does not
# buy accuracy. v3 trains it on what matters: with Ouro frozen, run the real early-exit computation on a teacher-forced
# sequence (later tokens read the translator's K/V for every earlier token that stopped early) and make each token's
# prediction at its exit loop match the full-depth (4-loop, true-memory) prediction. Gradients flow through the frozen
# model into the translator only.
class _PassCache:
    def update(self, key, value, idx, cache_kwargs=None):
        return key, value


class _StudentCache:
    """Full-sequence cache that shows every position exactly what it would see at inference (early_exit.LoopCache,
    "full" mode): for an earlier position that stopped at loop e, its K/V at loops k > e are the translator's output
    (translator=None: its exit-loop K/V = copy-forward). Differentiable w.r.t. the translator."""
    def __init__(self, tr, L, K, B, T, dev, am=None, e_next=None, oracle=False, anchor=None):
        self.tr, self.L, self.K = tr, L, K
        self.oracle = oracle                     # True: exited positions keep their TRUE K/V (decision-only floor)
        self.anchor = anchor                     # v7: {"wK","wV","tgt": {(loop, layer): (K_raw, V)}} -> self.anchor_terms
        self.anchor_terms = []
        self.exit_loop = torch.full((B, T), K - 1, dtype=torch.long, device=dev)      # K-1 = runs every loop
        self.h_exit = None                       # B,T,hidden (float): hidden state after each position's exit loop
        self.src = [None] * L                    # per layer (K with RoPE, V), B,T,H,D: K/V at each position's exit loop
        self.cur = [None] * L                    # this loop's own K/V per layer
        self.rows, self.any_exited = [], False
        # v6 context branch: loop-1 K/V of every position (+ RoPE cos/sin), projected lazily per layer (with grad)
        self.ctx_on = tr is not None and getattr(tr, "uses_context", False)
        self.k0_on = tr is not None and getattr(tr, "uses_k0", False)       # idea 1b: loop-1 K/V input
        self.am, self.e_next = am, e_next        # B,T bool; B,T,hidden embedding of the NEXT input token (= emitted token)
        self.k0, self.cs, self.ctxp, self.cq = [None] * L, None, [None] * L, {}

    def _context(self, layer, e, b, t, kr, vr, h):
        """Context vector for the positions (b, t) that stopped at loop e (cached until the next advance)."""
        if (layer, e) in self.cq:
            return self.cq[(layer, e)]
        W = self.tr.window
        if self.ctxp[layer] is None:
            ck, cv = self.tr.ctx_proj(layer, *self.k0[layer], *self.cs)                 # B,T,ctx
            pad = lambda x: F.pad(x, (0, 0, W - 1, 0))
            self.ctxp[layer] = (pad(ck), pad(cv), F.pad(self.am, (W - 1, 0), value=False))
        ckp, cvp, amp = self.ctxp[layer]
        idx = t[:, None] + torch.arange(W, device=t.device)[None]                       # window t-W+1..t (padded coords)
        bb = b[:, None]
        c = self.tr.context(layer, kr, vr, h, self.e_next[b, t], ckp[bb, idx], cvp[bb, idx], amp[bb, idx])
        self.cq[(layer, e)] = c
        return c

    def update(self, key, value, idx, cache_kwargs=None):
        loop, layer = divmod(idx, self.L)
        kt, vt = key.permute(0, 2, 1, 3), value.permute(0, 2, 1, 3)                    # B,T,H,D
        self.cur[layer] = (kt, vt)
        if loop == 0 and (self.ctx_on or self.k0_on):
            self.k0[layer] = (kt, vt)
            self.cs = (cache_kwargs["cos"], cache_kwargs["sin"])
        if loop == 0 or not self.any_exited or self.oracle:
            return key, value
        cos, sin = cache_kwargs["cos"], cache_kwargs["sin"]                            # B,T,D
        sk, sv = self.src[layer]
        newk, newv = kt, vt
        for e in range(loop):
            b, t = self.rows[e]
            if b.numel() == 0:
                continue
            if self.tr is not None and getattr(self.tr, "is_exact", None) and self.tr.is_exact(layer, e, loop):
                continue                         # v7: this slot is computed exactly by the parallel pass itself
            ks, vs = sk[b, t], sv[b, t]                                                # N,H,D
            if self.tr is not None:
                N, H, D = ks.shape
                c, s = cos[b, t].float(), sin[b, t].float()
                kr = unrope(ks.float(), c, s).reshape(N, H * D)
                vrf = vs.float().reshape(N, H * D)
                ctx = self._context(layer, e, b, t, kr, vrf, self.h_exit[b, t]) if self.ctx_on else None
                ev0 = {}
                if self.k0_on and e >= 1:                                               # idea 1b
                    k0s, v0s = self.k0[layer][0][b, t], self.k0[layer][1][b, t]
                    ev0 = {"kv0": (unrope(k0s.float(), c, s).reshape(N, H * D), v0s.float().reshape(N, H * D))}
                dk, dv = self.tr._delta_one(layer, self.tr.pidx[(e, loop)], kr, vrf, self.h_exit[b, t], ctx, **ev0)
                if self.anchor is not None and e == 0 and (loop, layer) in self.anchor["tgt"]:
                    tk, tv = self.anchor["tgt"][(loop, layer)]                          # true K (RoPE removed), V
                    tk, tv = tk.float() - kr, tv.float() - vrf                          # true deltas
                    wk, wv = self.anchor["wK"][loop, layer], self.anchor["wV"][layer]
                    self.anchor_terms.append(((wk * (dk - tk).pow(2)).sum() / (wk * tk.pow(2)).sum().clamp(min=1e-12)
                                              + (wv * (dv - tv).pow(2)).sum() / (wv * tv.pow(2)).sum().clamp(min=1e-12)) / 2)
                ks = ks.float() + rope(dk.view(N, H, D), c, s)
                vs = vs.float() + dv.view(N, H, D)
            newk = newk.index_put((b, t), ks.to(kt.dtype)); newv = newv.index_put((b, t), vs.to(vt.dtype))
        return newk.permute(0, 2, 1, 3), newv.permute(0, 2, 1, 3)

    def advance(self, k, newly, h_k):
        """newly: B,T bool = positions that stop after loop k (k < K-1). h_k: B,T,hidden after loop k."""
        self.exit_loop = torch.where(newly, torch.full_like(self.exit_loop, k), self.exit_loop)
        hk = h_k.float()
        self.h_exit = hk if self.h_exit is None else torch.where(newly[..., None], hk, self.h_exit)
        m = newly[:, :, None, None]
        for l in range(self.L):
            kt, vt = self.cur[l]
            self.src[l] = (kt, vt) if self.src[l] is None else (torch.where(m, kt, self.src[l][0]),
                                                                torch.where(m, vt, self.src[l][1]))
        self.rows = [torch.nonzero(self.exit_loop == e, as_tuple=True) for e in range(self.K - 1)]
        self.any_exited = any(r[0].numel() > 0 for r in self.rows)
        self.cq = {}


class _AnchorCache:
    """Teacher pass (v7): passes K/V through, keeps the TRUE K (RoPE removed) / V of the loop-1 exits at loops >= 2."""
    def __init__(self, L, b, t):
        self.L, self.b, self.t, self.tgt = L, b, t, {}

    def update(self, key, value, idx, cache_kwargs=None):
        loop, layer = divmod(idx, self.L)
        if loop >= 1 and self.b.numel():
            k = key.permute(0, 2, 1, 3)[self.b, self.t]                                  # N,H,D
            c, s = cache_kwargs["cos"][self.b, self.t].float(), cache_kwargs["sin"][self.b, self.t].float()
            kr = unrope(k.float(), c, s).reshape(k.shape[0], -1)
            self.tgt[(loop, layer)] = (kr.to(key.dtype), value.permute(0, 2, 1, 3)[self.b, self.t].reshape(k.shape[0], -1))
        return key, value


def _set_reader_loop(model, k):
    """v7 deep-loop reader LoRA (native_mem.install_reader): which loop's adapters are active (-1 = none)."""
    st = getattr(model, "_reader_state", None)
    if st is not None:
        st.loop = k


def ee_teacher_forced(model, ids, am, gb, gt, rule, translator=None, grad=False, teacher=True, oracle=False,
                      align=False, anchor=None):
    """(v7 options, all off by default) oracle=True: exited positions keep their true K/V (stop decisions only ->
    the KL floor). align=True: also returns out["align"] = per-layer attention-output alignment loss (deep loops, deep
    positions, student vs teacher, normalised). anchor={"wK","wV"}: also returns out["anchor"] = importance-weighted
    error of the translated K/V of loop-1 exits vs the teacher's true K/V. If the model has the v7 reader LoRA, the
    teacher runs with it OFF and the student with the adapters of the current loop."""
    return _ee_teacher_forced(model, ids, am, gb, gt, rule, translator, grad, teacher, oracle, align, anchor)


def _ee_teacher_forced(model, ids, am, gb, gt, rule, translator=None, grad=False, teacher=True, oracle=False,
                       align=False, anchor=None):
    """Teacher-forced early exit over whole sequences, equivalent to early_exit.ee_generate ("full" cache) fed the
    same tokens. (gb, gt): the generated positions (as inputs); only these may stop early, prompt positions always run
    all loops (as in prefill). rule(f, k) sees f = {"p1", "arg"} for the generated positions.
    Returns dict: s_logits [n, V] logits at each position's exit loop (differentiable if grad), exit_loop [n] (0-based),
    t_logits [n, V] full-depth true-memory logits (if teacher)."""
    mm, L = model.model, model.config.num_hidden_layers
    K = getattr(model.config, "total_ut_steps", 4)
    dev = ids.device
    B, T = ids.shape
    pos = (am.long().cumsum(-1) - 1).clamp(min=0)
    eye = torch.eye(T, dtype=torch.bool, device=dev)
    mask = (torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev))[None, None] & am[:, None, None, :]) | eye[None, None]
    if getattr(model.config, "_attn_implementation", "sdpa") == "eager":
        mask = torch.zeros(mask.shape, dtype=model.dtype, device=dev).masked_fill(~mask, torch.finfo(model.dtype).min)

    def loop_pass(h, cache, k):
        for layer in mm.layers[:L]:
            h = layer(h, attention_mask=mask, position_ids=pos, past_key_value=cache, use_cache=True,
                      cache_position=None, position_embeddings=pe, current_ut=k)
        return mm.norm(h)

    def head(h):
        z = model.lm_head(h[gb, gt]).float()
        ban = torch.zeros(z.shape[-1], dtype=torch.bool, device=dev); ban[3] = True       # never <think>
        return z.masked_fill(ban, float("-inf"))

    e_next = None
    if translator is not None and getattr(translator, "uses_context", False):
        with torch.no_grad():                               # embedding of the next input token (= the emitted token)
            e = mm.embed_tokens(ids).float()
            e_next = torch.cat([e[:, 1:], torch.zeros_like(e[:, :1])], 1)
    cache = _StudentCache(translator, L, K, B, T, dev, am=am, e_next=e_next, oracle=oracle)
    n = gb.numel()
    stopped = torch.zeros(n, dtype=torch.bool, device=dev)
    exit_loop = torch.full((n,), K - 1, dtype=torch.long, device=dev)
    use_risk = translator is not None and hasattr(translator, "risk")

    def decide(z, k, h=None):
        with torch.no_grad():
            p = z.softmax(-1)
            f = {"p1": p.max(-1).values, "arg": z.argmax(-1)}
            if use_risk and k == 0 and h is not None:
                f["risk"] = translator.risk(h[gb, gt].float())
            stop = rule(f, k) if k < K - 1 else torch.ones(n, dtype=torch.bool, device=dev)
            return stop & ~stopped

    # v7 attention-output alignment: hooks on input_layernorm_2 (= what attention adds to the residual stream)
    st = {"mode": None, "k": 0, "active": None}
    tstore, aterms, hooks = {}, [], []
    if align:
        def make_hook(l):
            def hook(mod, inp, out):
                k = st["k"]
                if st["mode"] == "teacher" and k >= 1:
                    tstore[(k, l)] = out[gb, gt].detach()
                elif st["mode"] == "student" and k >= 1 and (k, l) in tstore:
                    a = st["active"]
                    if bool(a.any()):
                        u, v = out[gb, gt][a].float(), tstore[(k, l)][a].float()
                        aterms.append((u - v).pow(2).sum() / v.pow(2).sum().clamp(min=1e-12))
            return hook
        hooks = [mm.layers[l].input_layernorm_2.register_forward_hook(make_hook(l)) for l in range(L)]
    try:
        with torch.no_grad():                               # loop 1 never depends on the translator
            _set_reader_loop(model, 0)
            h0 = mm.embed_tokens(ids)
            pe = mm.rotary_emb(h0, pos)
            h1 = loop_pass(h0, cache, 0)
            z = head(h1)
            newly = decide(z, 0, h1)
            S = z
            exit_loop[newly] = 0; stopped |= newly
            nb = torch.zeros(B, T, dtype=torch.bool, device=dev); nb[gb[newly], gt[newly]] = True
            cache.advance(0, nb, h1)
            t_logits = None
            if teacher or anchor is not None:
                _set_reader_loop(model, -1)                 # the teacher is the ORIGINAL model
                tc = _AnchorCache(L, *cache.rows[0]) if anchor is not None else _PassCache()
                ht = h1
                st["mode"] = "teacher"
                for k in range(1, K):
                    st["k"] = k
                    ht = loop_pass(ht, tc, k)
                st["mode"] = None
                t_logits = head(ht)
                if anchor is not None:
                    cache.anchor = {"wK": anchor["wK"], "wV": anchor["wV"], "tgt": tc.tgt}
        with torch.set_grad_enabled(grad):
            h = h1
            for k in range(1, K):
                if bool(stopped.all()):
                    break
                _set_reader_loop(model, k)
                st.update(mode="student", k=k, active=~stopped)
                h = loop_pass(h, cache, k)
                st["mode"] = None
                z = head(h)
                newly = decide(z, k)
                S = torch.where(newly[:, None], z, S)
                exit_loop[newly] = k; stopped |= newly
                if k < K - 1:
                    nb = torch.zeros(B, T, dtype=torch.bool, device=dev); nb[gb[newly], gt[newly]] = True
                    cache.advance(k, nb, h)
    finally:
        for hk in hooks: hk.remove()
        _set_reader_loop(model, -1)
    out = {"s_logits": S, "exit_loop": exit_loop, "t_logits": t_logits}
    if align:
        out["align"] = torch.stack(aterms).mean() if aterms else S.sum() * 0
    if anchor is not None:
        out["anchor"] = torch.stack(cache.anchor_terms).mean() if cache.anchor_terms else S.sum() * 0
    return out


def e2e_loss(out):
    """KL(full-depth prediction || early-exit prediction) over positions that ran past loop 1 (only these can read
    translated memory). Also returns agreement / depth metrics."""
    S, Tl, ex = out["s_logits"], out["t_logits"], out["exit_loop"]
    deep = ex >= 1
    logps, logpt = S.log_softmax(-1), Tl.log_softmax(-1)
    kl = torch.nan_to_num(logpt.exp() * (logpt - logps), nan=0.0, posinf=0.0, neginf=0.0).sum(-1)
    loss = kl[deep].mean() if bool(deep.any()) else kl.sum() * 0
    with torch.no_grad():
        agree = (S.argmax(-1) == Tl.argmax(-1)).float()
        m = {"kl_deep": float(loss), "agree_all": float(agree.mean()),
             "agree_deep": float(agree[deep].mean()) if bool(deep.any()) else 1.0,
             "avg_loops": float((ex + 1).float().mean()), "n": int(ex.numel()), "n_deep": int(deep.sum())}
    return loss, m


def _e2e_batches(rows, seqs_per_step, max_tokens, rng):
    """Length-bucketed batches (less padding, steadier memory); a batch is cut so that rows x longest <= max_tokens."""
    rows = rows[:]; rng.shuffle(rows)
    out = []
    for i in range(0, len(rows), seqs_per_step * 16):
        chunk = sorted(rows[i:i + seqs_per_step * 16], key=lambda r: len(r["prompt_ids"]) + len(r["gen_ids"]))
        for j in range(0, len(chunk), seqs_per_step):
            b = chunk[j:j + seqs_per_step]
            while len(b) > 1 and len(b) * max(len(r["prompt_ids"]) + len(r["gen_ids"]) for r in b) > max_tokens:
                b = b[:-1]
            out.append(b)
    rng.shuffle(out)
    return out


def _split_rows(train_f, val_frac, seed):
    """Per-file train/val split. For one file this is exactly the split used by train_translator and v3 (same seed)."""
    files = train_f if isinstance(train_f, (list, tuple)) else [train_f]
    val, tr_rows = [], []
    for fi, f in enumerate(files):
        rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        rows = [r for r in rows if len(r["gen_ids"]) >= 2]
        random.Random(seed).shuffle(rows)
        n_val = max(1, int(len(rows) * val_frac))
        for r in rows: r["_src"] = fi
        val += rows[:n_val]; tr_rows += rows[n_val:]
    return files, val, tr_rows


def train_translator_e2e(model, tok, train_f, init_ckpt, out_path, name, rules, epochs=2, seqs_per_step=4,
                         max_tokens=1600, lr=1e-4, val_frac=0.05, seed=0, log=print, max_steps=None, eval_every=150,
                         ckpt_every=300, resume=True, _stop_after=None, new_lr_mult=1.0, freeze_old=False,
                         lam_kv=0.0, kv_weights=None):
    """Fine-tune a translator end to end. train_f: one jsonl or a list (split per file). rules: stop rules sampled per
    step (rules[0] is used for validation). The best translator so far (by val KL, the initial one included) is always on
    disk at out_path; every ckpt_every steps a resume file (out_path + '.resume') is written, and a restarted job continues
    from it (fresh optimizer, short re-warmup). new_lr_mult: learning-rate multiplier for the new v6 context weights
    (parameters named ctx_*); the inherited translator weights keep lr. freeze_old=True trains ONLY the ctx_* weights
    (the inherited translator stays exactly as it was: a clean test of the architecture change).
    lam_kv > 0 (idea 1a, Run 022): training loss = KL + lam_kv * importance-weighted K/V reconstruction error of the
    loop-1 exits' translated memory vs the teacher's TRUE deeper-loop K/V (kv_weights = (wK, wV) from
    importance_weights). Validation stays pure KL, so val numbers remain comparable."""
    dev = model.device
    out_path = Path(out_path); resume_f = Path(str(out_path) + ".resume")
    files, val, tr_rows = _split_rows(train_f, val_frac, seed)
    by_id = {r["id"]: r for r in tr_rows}
    assert len(by_id) == len(tr_rows), "row ids must be unique across files"
    rng = random.Random(seed); torch.manual_seed(seed)
    tr, extra0 = load_translator(init_ckpt, device=dev)
    init_name = tr.name
    tr.name = name
    tr.train()
    for n_, p in tr.named_parameters(): p.requires_grad_(not freeze_old or n_.startswith("ctx_"))
    assert any(p.requires_grad for p in tr.parameters()), "freeze_old needs a translator with ctx_* weights"
    BIG = 10 ** 9
    mk = lambda seqs: _batch_tensors(seqs, tok.pad_token_id, dev, BIG, rng)
    val_batches = [(b[0]["_src"], mk(b)) for fi in range(len(files))
                   for b in _e2e_batches([r for r in val if r["_src"] == fi], seqs_per_step, max_tokens, random.Random(seed + 1))]
    steps_per_epoch = len(_e2e_batches(tr_rows, seqs_per_step, max_tokens, random.Random(0)))
    total = steps_per_epoch * epochs if max_steps is None else max_steps

    @torch.no_grad()
    def evaluate(translator):
        if translator is not None: translator.eval()
        acc = {}
        for src, (ids, am, gb, gt) in val_batches:
            _, m = e2e_loss(ee_teacher_forced(model, ids, am, gb, gt, rules[0], translator))
            for key in ("all", src):
                a = acc.setdefault(key, [0.0] * 6)
                a[0] += m["kl_deep"] * m["n_deep"]; a[1] += m["agree_deep"] * m["n_deep"]; a[2] += m["n_deep"]
                a[3] += m["agree_all"] * m["n"]; a[4] += m["avg_loops"] * m["n"]; a[5] += m["n"]
        if translator is not None: translator.train()
        f = lambda a: {"kl_deep": round(a[0] / max(1, a[2]), 4), "agree_deep": round(a[1] / max(1, a[2]), 4),
                       "agree_all": round(a[3] / max(1, a[5]), 4), "avg_loops": round(a[4] / max(1, a[5]), 3)}
        out = f(acc["all"])
        if len(files) > 1: out["by_file"] = {Path(files[k]).stem: f(acc[k]) for k in range(len(files)) if k in acc}
        return out

    step, skipped, cur_max, ep0, pos0, ep_batches = 0, 0, max_tokens, 0, 0, None
    if resume and resume_f.exists():
        ck = torch.load(resume_f, map_location="cpu", weights_only=False)
        tr.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        hist, best = ck["hist"], ck["best"]
        step, skipped, cur_max, ep0, pos0, ep_batches = ck["step"], ck["skipped"], ck["cur_max"], ck["ep"], ck["pos"], ck["ep_batches"]
        rng.setstate(ck["rng"])
        log(f"e2e translator {name}: RESUMED from {resume_f.name} at step {step} (epoch {ep0 + 1}, batch {pos0}); best so far {best}")
    else:
        hist = {"files": [str(Path(f).name) for f in files], "val": [], "train": [], "val_copy_forward": evaluate(None)}
        log(f"e2e translator {name} (init {init_name}) | {sum(p.numel() for p in tr.parameters()) / 1e6:.1f}M params | "
            f"files {hist['files']} | train seqs {len(tr_rows)} val {len(val)} | {steps_per_epoch} steps/epoch x {epochs} = "
            f"{total} steps | rules {[r.name for r in rules]} | lr {lr}")
        log(f"  val, copy-forward memory (rule {rules[0].name}): {hist['val_copy_forward']}")
        v = evaluate(tr); hist["val"].append({"step": 0, **v})
        log(f"  val step 0 (init = {init_name}): {v}")
        best = {"step": 0, "kl_deep": v["kl_deep"]}
        save_translator(tr, out_path, extra={"partial": True, "best": best, "init": init_name})
    s0 = step
    new_p = [p for n_, p in tr.named_parameters() if n_.startswith("ctx_")]
    old_p = [p for n_, p in tr.named_parameters() if not n_.startswith("ctx_")]
    groups = ([] if freeze_old else [{"params": old_p, "lr": lr}]) + ([{"params": new_p, "lr": lr * new_lr_mult}] if new_p else [])
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.0)
    warm = min(50, max(1, total // 10)) if s0 == 0 else 20
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, (s + s0) / total))))

    def keep_best(v, step):
        if v["kl_deep"] < best["kl_deep"]:
            best.update(step=step, kl_deep=v["kl_deep"])
            save_translator(tr, out_path, extra={"partial": True, "best": dict(best), "init": init_name})

    def save_resume(ep, pos, batches):
        buf = io.BytesIO()
        torch.save({"state": {k: v.detach().float().cpu() for k, v in tr.state_dict().items()}, "hist": hist, "best": best,
                    "step": step, "skipped": skipped, "cur_max": cur_max, "ep": ep, "pos": pos, "ep_batches": batches,
                    "rng": rng.getstate()}, buf)
        _write_chunked(buf.getvalue(), resume_f)
        log(f"  resume point saved (step {step})")

    t0 = time.time()
    for ep in range(ep0, epochs):
        if ep_batches is None:
            ep_batches = [[r["id"] for r in b] for b in _e2e_batches(tr_rows, seqs_per_step, max_tokens, rng)]
        for pos in range(pos0, len(ep_batches)):
            if step >= total: break
            seqs = [by_id[i] for i in ep_batches[pos]]
            rule = rng.choice(rules)
            while len(seqs) > 1 and len(seqs) * max(len(r["prompt_ids"]) + len(r["gen_ids"]) for r in seqs) > cur_max:
                seqs = seqs[:-1]
            done = False
            while not done:
                ids, am, gb, gt = mk(seqs)
                try:
                    opt.zero_grad(set_to_none=True)
                    out = ee_teacher_forced(model, ids, am, gb, gt, rule, tr, grad=True,
                                            anchor={"wK": kv_weights[0], "wV": kv_weights[1]} if lam_kv > 0 else None)
                    loss, m = e2e_loss(out)
                    if lam_kv > 0:
                        m["kv"] = float(out["anchor"]); loss = loss + lam_kv * out["anchor"]
                    if loss.requires_grad:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_([p for p in tr.parameters() if p.requires_grad], 1.0)
                        opt.step()
                    done = True
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True); loss = None; torch.cuda.empty_cache()
                    cur_max = max(256, int(len(seqs) * ids.shape[1] * 0.75))       # smaller batches from now on
                    log(f"  OOM at step {step} ({len(seqs)} seqs x {ids.shape[1]} tokens) -> token budget {cur_max}")
                    if len(seqs) == 1:
                        skipped += 1; break
                    seqs = seqs[:max(1, len(seqs) // 2)]
            if not done:
                continue
            sched.step(); step += 1
            if step % 25 == 0 or step == s0 + 1:
                hist["train"].append({"step": step, "rule": rule.name, **m})
                el = time.time() - t0
                log(f"  step {step}/{total} ep {ep + 1} | {rule.name} | kl {m['kl_deep']:.4f}" + (f" kv {m['kv']:.4f}" if 'kv' in m else '')
                    + f" | agree deep {m['agree_deep']:.3f} "
                    f"all {m['agree_all']:.3f} | loops {m['avg_loops']:.2f} | {el / 60:.1f} min | "
                    f"ETA {el / (step - s0) * (total - step) / 60:.0f} min")
            if step % eval_every == 0:
                v = evaluate(tr); hist["val"].append({"step": step, **v}); log(f"  val step {step}: {v}")
                keep_best(v, step)
            if ckpt_every and step % ckpt_every == 0:
                save_resume(ep, pos + 1, ep_batches)
            if _stop_after is not None and step >= _stop_after:
                raise RuntimeError(f"test stop at step {step}")
        ep_batches, pos0 = None, 0
    v = evaluate(tr); hist["val"].append({"step": step, **v}); keep_best(v, step)
    log(f"  val final (step {step}): {v} | copy-forward: {hist['val_copy_forward']} | skipped batches {skipped}")
    hist["best"] = dict(best)
    tr, _ = load_translator(out_path, device=dev)                       # the best one (possibly the initial translator)
    tr.name = name
    if best["step"] != step:
        log(f"  using the best checkpoint: step {best['step']} (val KL {best['kl_deep']})")
    save_translator(tr, out_path, extra={"history": hist, "steps": step, "loss": "e2e", "init": init_name,
                                         "rules": [r.name for r in rules]})
    if resume_f.exists(): os.remove(resume_f)
    log(f"saved {out_path}")
    return tr, hist
