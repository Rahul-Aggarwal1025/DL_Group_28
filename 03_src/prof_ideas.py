"""Run 022: the professor's three suggestions (feedback 22 Nov 2026), built on the tiny translator (Run 018).

Idea 1a (KL + KV reconstruction loss)  -> kv_translator.train_translator_e2e(lam_kv=..., kv_weights=...)
Idea 1b (KV evolution across loops)    -> kv_translator.EvoKVTranslator / make_evo_translator
Idea 3  (KV-aware exit gate)           -> this file: fit_risk_head / attach_risk (+ early_exit.MemAware) and RandomVeto
Idea 2  (early exit vs late entry)     -> this file: late-entry diagnostic (teacher forcing, Ouro frozen)

Idea 3. A token may stop after loop 1 only if (a) it is confident (p1 >= 0.9, as before) AND (b) the translator can
rebuild the K/V it skips. (b) is predicted from what is available at loop 1 (its normalised loop-1 hidden state h_1)
by a linear "risk" head, fitted in closed form (ridge) to the log of the token's importance-weighted K/V error under
the translator (all skipped loops 2-4, all layers; weights = what later queries actually read, kv_translator.
importance_weights). Fitted on confident loop-1 tokens of the training texts (the tokens the gate decides about).
MemAware(0.9, thr_q, tag) vetoes the riskiest (100-q)% of confident loop-1 exits (they run loop 2, whose memory is
exact). RandomVeto(0.9, rate) vetoes the SAME share at random = control (more compute alone vs choosing the right tokens).

Idea 2. Late entry: a token skips loops 1-2 and enters at loop 3 from an entry adapter A(embedding) (Ouro frozen),
then runs loops 3-4. Measured per generated token under teacher forcing with ORACLE context (all earlier tokens have
their full-depth K/V, as in the late-entry paper), against early exit after loop 2 (same 2 loops) on the same context:
which tokens get the full-depth (4-loop) prediction right under which configuration? -> do different tokens benefit
from different loop configurations, and what would a perfect per-token chooser gain?
Adapters: closed-form linear (ridge, embedding -> true loop-3 input h_2) and a small MLP on top of it trained end to end
(KL to the full-depth prediction through frozen loops 3-4).
"""
import io, json, math, random, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from kv_translator import (_batch_tensors, _e2e_batches, _split_rows, _write_chunked, _rms, capture_loop_kv,
                           importance_weights)


# ============================================================================== idea 3: KV-aware exit gate
def kv_weights(model, tok, files, val_frac=0.05, seed=0, n_batches=24, seqs=8):
    """Importance weights (wK [K, L, kv], wV [L, kv]) from the first training rows (same recipe as Run 019 stage A)."""
    _, _, tr_rows = _split_rows(files, val_frac, seed)
    rng = random.Random(seed + 2)
    wb = [_batch_tensors(tr_rows[i:i + seqs], tok.pad_token_id, model.device, 1, rng)[:2]
          for i in range(0, min(len(tr_rows), n_batches * seqs), seqs)]
    return importance_weights(model, wb)


@torch.no_grad()
def _risk_batch(model, tr, ids, am, sb, st, wK, wV):
    """Features (normalised h_1), label (log importance-weighted K/V error of the translator for a loop-1 exit, summed
    over skipped loops 2-4 and layers) and loop-1 confidence for the sampled positions."""
    Kc, Vc, Hc = capture_loop_kv(model, ids, am, sb, st)
    kr, vr, h = Kc[0].float(), Vc[0].float(), Hc[0].float()
    err = torch.zeros(h.shape[0], device=h.device)
    for k in range(1, tr.K):
        dk, dv = tr.deltas(tr.pidx[(0, k)], kr, vr, h)
        tk, tv = Kc[k].float() - kr, Vc[k].float() - vr
        err += (wK[k].unsqueeze(1) * (dk - tk).pow(2)).sum((0, 2)) + (wV.unsqueeze(1) * (dv - tv).pow(2)).sum((0, 2))
    z = model.lm_head(Hc[0]).float(); z[:, 3] = float("-inf")
    p1 = z.softmax(-1).max(-1).values
    return h / _rms(h), err.clamp(min=1e-8).log(), p1


@torch.no_grad()
def fit_risk_head(model, tok, tr, files, wK, wV, val_frac=0.05, seed=0, n_train_batches=300, seqs=8,
                  tokens_per_batch=1024, ridge=1e-3, conf=0.9, log=print):
    """Closed-form ridge fit of risk(h_1) = x @ w + b on confident loop-1 tokens of the training texts; evaluated on the
    held-out texts (same split as v5/tiny). Returns dict(w, b, stats) with risk quantiles among confident held-out
    tokens (MemAware thresholds) and correlations (risk vs label; -p1 vs label = what confidence alone knows)."""
    dev = model.device
    _, val, tr_rows = _split_rows(files, val_frac, seed)
    rng = random.Random(seed + 3); rng.shuffle(tr_rows)
    tr.eval()
    D = tr.hidden + 1
    XtX = torch.zeros(D, D, dtype=torch.float64, device=dev); Xty = torch.zeros(D, dtype=torch.float64, device=dev)
    n, t0 = 0, time.time()
    nb = min(n_train_batches, len(tr_rows) // seqs)
    for i in range(nb):
        ids, am, sb, st = _batch_tensors(tr_rows[i * seqs:(i + 1) * seqs], tok.pad_token_id, dev, tokens_per_batch, rng)
        x, y, p1 = _risk_batch(model, tr, ids, am, sb, st, wK, wV)
        m = p1 >= conf
        X = torch.cat([x[m], torch.ones(int(m.sum()), 1, device=dev)], 1).double()
        XtX += X.T @ X; Xty += X.T @ y[m].double(); n += int(m.sum())
        if (i + 1) % 50 == 0 or i == 0:
            log(f"  risk fit: batch {i + 1}/{nb} | {n} confident tokens | {(time.time() - t0) / 60:.1f} min")
    lam = ridge * float(XtX.diagonal()[:-1].mean())
    reg = torch.eye(D, dtype=torch.float64, device=dev) * lam; reg[-1, -1] = 0
    sol = torch.linalg.solve(XtX + reg, Xty).float()
    w, b = sol[:-1], sol[-1]
    vrng = random.Random(seed + 1)
    P, Y, C = [], [], []
    for i in range(0, len(val), seqs):
        ids, am, sb, st = _batch_tensors(val[i:i + seqs], tok.pad_token_id, dev, tokens_per_batch, vrng)
        x, y, p1 = _risk_batch(model, tr, ids, am, sb, st, wK, wV)
        P.append(x @ w + b); Y.append(y); C.append(p1)
    P, Y, C = torch.cat(P), torch.cat(Y), torch.cat(C)
    cm = C >= conf
    corr = lambda a, b_: float(torch.corrcoef(torch.stack([a, b_]))[0, 1])
    stats = {"n_train_conf_tokens": n, "n_val_tokens": int(Y.numel()), "n_val_conf_tokens": int(cm.sum()),
             "frac_conf_val": round(float(cm.float().mean()), 4),
             "corr_all": round(corr(P, Y), 3), "corr_conf": round(corr(P[cm], Y[cm]), 3),
             "corr_negp1_conf": round(corr(-C[cm], Y[cm]), 3),
             "risk_q": {str(q): float(torch.quantile(P[cm], q / 100)) for q in (50, 60, 70, 75, 80, 90)}}
    # how much of the K/V error the vetoed tokens carry (risk head vs random), at each veto share
    e = Y[cm].exp(); tot = float(e.sum())
    order = torch.argsort(P[cm], descending=True)
    stats["error_share_vetoed"] = {str(v): round(float(e[order[:int(len(e) * v / 100)]].sum()) / tot, 3) for v in (10, 25, 50)}
    log(f"  risk head: {stats}")
    return {"w": w.cpu(), "b": b.cpu(), "stats": stats}


def attach_risk(tr, head):
    """Give a translator the .risk(h) method the engine / MemAware rule use (early_exit, at loop 1)."""
    w, b = head["w"].to(tr.down.device), head["b"].to(tr.down.device)
    tr.risk = lambda h: (h.float() / _rms(h.float())) @ w + b
    return tr


def save_small(obj, path):
    buf = io.BytesIO(); torch.save(obj, buf); _write_chunked(buf.getvalue(), path)


class RandomVeto:
    """Control for idea 3: like Confidence(tau), but a confident token is refused the loop-1 exit with probability
    `rate`, at random (fixed seed) -> same extra compute as a risk veto of that share, without choosing the tokens."""
    def __init__(self, tau, rate, seed=0):
        self.tau, self.rate, self.name = tau, rate, f"conf{tau}rv{int(round(rate * 100))}"
        self.g = torch.Generator().manual_seed(seed)

    def __call__(self, f, k):
        ok = f["p1"] >= self.tau
        if k == 0:
            u = torch.rand(ok.shape[0], generator=self.g).to(ok.device)
            ok = ok & (u >= self.rate)
        return ok


# ============================================================================== idea 2: late entry (diagnostic)
class EntryAdapter(nn.Module):
    """Embedding of the token -> stand-in for its loop-3 input (the normalised output of loop 2).
    lin: closed-form ridge init; MLP branch zero-initialised (starts == the linear map)."""
    def __init__(self, hidden, r=512):
        super().__init__()
        self.lin = nn.Linear(hidden, hidden)
        self.down = nn.Linear(hidden, r)
        self.up = nn.Linear(r, hidden)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, e):
        x = e.float()
        return self.lin(x) + self.up(F.gelu(self.down(x / _rms(x))))


class _StoreCache:
    """Teacher pass: passes K/V through, keeps them for the loops in `keep` (0-based)."""
    def __init__(self, L, keep):
        self.L, self.keep, self.kv = L, set(keep), {}

    def update(self, key, value, idx, cache_kwargs=None):
        loop, layer = divmod(idx, self.L)
        if loop in self.keep:
            self.kv[(loop, layer)] = (key, value)
        return key, value


class _MixCache:
    """Late-entry pass: every position attends to the TRUE full-depth K/V of the earlier positions (oracle context)
    and to its OWN K/V computed from its late-entry state (diagonal). Keys = [teacher (T) | own (T)]; the mask decides."""
    def __init__(self, L, teacher_kv):
        self.L, self.t = L, teacher_kv

    def update(self, key, value, idx, cache_kwargs=None):
        tk, tv = self.t[divmod(idx, self.L)]
        return torch.cat([tk, key], 2), torch.cat([tv, value], 2)


def _masks(model, am):
    B, T = am.shape
    dev = am.device
    eye = torch.eye(T, dtype=torch.bool, device=dev)
    full = (torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev))[None, None] & am[:, None, None, :]) | eye[None, None]
    strict = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev), -1)[None, None] & am[:, None, None, :]
    mix = torch.cat([strict, eye[None, None].expand(B, 1, T, T)], -1)
    if getattr(model.config, "_attn_implementation", "sdpa") == "eager":
        f = lambda m: torch.zeros(m.shape, dtype=model.dtype, device=dev).masked_fill(~m, torch.finfo(model.dtype).min)
        full, mix = f(full), f(mix)
    return full, mix


def late_entry_pass(model, ids, am, gb, gt, adapter=None, grad=False, need_h2=False):
    """Teacher (4 loops, true memory) + late entry at loop 3 (adapter(embedding) -> loops 3, 4 with oracle context).
    Returns dict: z [K, n, V] per-loop teacher logits at the generated positions, zl [n, V] late-entry logits (if
    adapter), e / h2 [n, hidden] embedding and true loop-3 input at those positions (if need_h2)."""
    mm, L = model.model, model.config.num_hidden_layers
    K = getattr(model.config, "total_ut_steps", 4)
    pos = (am.long().cumsum(-1) - 1).clamp(min=0)
    full, mix = _masks(model, am)

    def head(h):
        z = model.lm_head(h[gb, gt]).float(); z[:, 3] = float("-inf"); return z

    def loop_pass(h, cache, k, mask, pe):
        for layer in mm.layers[:L]:
            h = layer(h, attention_mask=mask, position_ids=pos, past_key_value=cache, use_cache=True,
                      cache_position=None, position_embeddings=pe, current_ut=k)
        return mm.norm(h)

    out = {}
    with torch.no_grad():
        e = mm.embed_tokens(ids)
        pe = mm.rotary_emb(e, pos)
        cache = _StoreCache(L, keep=range(2, K))
        h, zs = e, []
        for k in range(K):
            h = loop_pass(h, cache, k, full, pe)
            zs.append(head(h))
            if k == 1 and need_h2:
                out["h2"] = h[gb, gt].float(); out["e"] = e[gb, gt].float()
        out["z"] = torch.stack(zs)
    if adapter is not None:
        with torch.set_grad_enabled(grad):
            h = adapter(e).to(e.dtype)
            mc = _MixCache(L, cache.kv)
            for k in range(2, K):
                h = loop_pass(h, mc, k, mix, pe)
            out["zl"] = head(h)
    return out


def _kl(zt, zs):
    lt, ls = zt.log_softmax(-1), zs.log_softmax(-1)
    return torch.nan_to_num(lt.exp() * (lt - ls), nan=0.0, posinf=0.0, neginf=0.0).sum(-1)


@torch.no_grad()
def fit_linear_entry(model, tok, files, hidden, val_frac=0.05, seed=0, n_batches=150, seqs=4, max_tokens=1600,
                     ridge=1e-3, log=print):
    """Closed-form ridge map embedding -> true loop-3 input (h_2) over the generated positions of the training texts
    (the late-entry paper's frozen linear baseline). Returns EntryAdapter with lin set, MLP branch zero."""
    dev = model.device
    _, _, tr_rows = _split_rows(files, val_frac, seed)
    rng = random.Random(seed + 5)
    batches = _e2e_batches(tr_rows, seqs, max_tokens, rng)[:n_batches]
    D = hidden + 1
    XtX = torch.zeros(D, D, dtype=torch.float64, device=dev); XtY = torch.zeros(D, hidden, dtype=torch.float64, device=dev)
    n = 0
    for i, b in enumerate(batches):
        ids, am, gb, gt = _batch_tensors(b, tok.pad_token_id, dev, 10 ** 9, rng)
        o = late_entry_pass(model, ids, am, gb, gt, need_h2=True)
        X = torch.cat([o["e"], torch.ones(o["e"].shape[0], 1, device=dev)], 1).double()
        XtX += X.T @ X; XtY += X.T @ o["h2"].double(); n += X.shape[0]
    lam = ridge * float(XtX.diagonal()[:-1].mean())
    reg = torch.eye(D, dtype=torch.float64, device=dev) * lam; reg[-1, -1] = 0
    sol = torch.linalg.solve(XtX + reg, XtY).float()                       # D, hidden
    ad = EntryAdapter(hidden).to(dev)
    with torch.no_grad():
        ad.lin.weight.copy_(sol[:-1].T); ad.lin.bias.copy_(sol[-1])
    log(f"  linear entry map fitted on {n} generated tokens ({len(batches)} batches)")
    return ad


@torch.no_grad()
def late_entry_eval(model, tok, files, adapters, val_frac=0.05, seed=0, seqs=4, max_tokens=1600, conf=0.9, max_batches=None):
    """Per generated token of the held-out texts: does each configuration give the full-depth argmax?
    Configs: EE1/EE2/EE3 = stop after loop 1/2/3 (oracle context), LE_<name> = late entry (loops 3-4) per adapter.
    Returns rates, mean KL, the EE2-vs-LE overlap (both / only EE2 / only LE / neither), the per-token best of
    {EE2, LE} (an oracle chooser at 2 loops), and the same split by loop-1 confidence (easy / hard tokens)."""
    dev = model.device
    _, val, _ = _split_rows(files, val_frac, seed)
    batches = _e2e_batches(val, seqs, max_tokens, random.Random(seed + 1))[:max_batches]
    rec = {k: [] for k in ["EE1", "EE2", "EE3"] + [f"LE_{n}" for n in adapters]}
    kls = {k: [] for k in rec}
    p1s = []
    for b in batches:
        ids, am, gb, gt = _batch_tensors(b, tok.pad_token_id, dev, 10 ** 9, random.Random(0))
        o = late_entry_pass(model, ids, am, gb, gt)
        zt = o["z"][-1]; ref = zt.argmax(-1)
        for i in range(3):
            rec[f"EE{i + 1}"].append(o["z"][i].argmax(-1) == ref); kls[f"EE{i + 1}"].append(_kl(zt, o["z"][i]))
        for n_, ad in adapters.items():
            ad.eval()
            zl = late_entry_pass(model, ids, am, gb, gt, adapter=ad)["zl"]
            rec[f"LE_{n_}"].append(zl.argmax(-1) == ref); kls[f"LE_{n_}"].append(_kl(zt, zl))
        p1s.append(o["z"][0].softmax(-1).max(-1).values)
    A = {k: torch.cat(v) for k, v in rec.items()}; KL = {k: torch.cat(v) for k, v in kls.items()}
    p1 = torch.cat(p1s); easy = p1 >= conf
    r = lambda m: round(float(m.float().mean()), 4) if m.numel() else None
    res = {"n_tokens": int(p1.numel()), "frac_easy_p1>=0.9": r(easy),
           "agree_full": {k: r(v) for k, v in A.items()}, "kl_mean": {k: round(float(v.mean()), 4) for k, v in KL.items()}}
    for n_ in adapters:
        a, l = A["EE2"], A[f"LE_{n_}"]
        res[f"EE2_vs_LE_{n_}"] = {
            "both": r(a & l), "only_EE2": r(a & ~l), "only_LE": r(~a & l), "neither": r(~a & ~l),
            "best_of_two (oracle chooser, 2 loops)": r(a | l),
            "best_of_EE1_EE2_LE": r(A["EE1"] | a | l),
            "hard_tokens (p1<0.9)": {"EE2": r(a[~easy]), "LE": r(l[~easy]), "best_of_two": r((a | l)[~easy])},
            "easy_tokens (p1>=0.9)": {"EE2": r(a[easy]), "LE": r(l[easy]), "best_of_two": r((a | l)[easy])}}
    return res


def train_entry_adapter(model, tok, files, adapter, out_path, steps=1000, seqs=4, max_tokens=1600, lr=1e-4,
                        val_frac=0.05, seed=0, eval_every=250, n_val_batches=40, log=print):
    """End-to-end: KL(full-depth || late entry) over generated tokens, Ouro frozen, only the adapter trains.
    Keeps the best adapter by held-out KL (on the first n_val_batches held-out batches); saves its state dict."""
    dev = model.device
    _, val, tr_rows = _split_rows(files, val_frac, seed)
    rng = random.Random(seed + 7); torch.manual_seed(seed)
    vb = _e2e_batches(val, seqs, max_tokens, random.Random(seed + 1))[:n_val_batches]

    @torch.no_grad()
    def evaluate():
        adapter.eval(); s, n, ag = 0.0, 0, 0.0
        for b in vb:
            ids, am, gb, gt = _batch_tensors(b, tok.pad_token_id, dev, 10 ** 9, random.Random(0))
            o = late_entry_pass(model, ids, am, gb, gt, adapter=adapter)
            k = _kl(o["z"][-1], o["zl"]); s += float(k.sum()); n += k.numel()
            ag += float((o["zl"].argmax(-1) == o["z"][-1].argmax(-1)).float().sum())
        adapter.train()
        return {"kl": round(s / max(1, n), 4), "agree": round(ag / max(1, n), 4)}

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.0)
    warm = min(50, max(1, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    hist = {"val": [], "train": []}
    v = evaluate(); hist["val"].append({"step": 0, **v}); log(f"  entry adapter val step 0 (linear map): {v}")
    best = {"step": 0, **v}; best_state = {k: x.detach().clone() for k, x in adapter.state_dict().items()}
    step, t0 = 0, time.time()
    adapter.train()
    while step < steps:
        for b in _e2e_batches(tr_rows, seqs, max_tokens, rng):
            if step >= steps: break
            ids, am, gb, gt = _batch_tensors(b, tok.pad_token_id, dev, 10 ** 9, rng)
            try:
                opt.zero_grad(set_to_none=True)
                o = late_entry_pass(model, ids, am, gb, gt, adapter=adapter, grad=True)
                loss = _kl(o["z"][-1], o["zl"]).mean()
                loss.backward(); torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0); opt.step()
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); log(f"  OOM at step {step}, batch skipped"); continue
            sched.step(); step += 1
            if step % 25 == 0 or step == 1:
                hist["train"].append({"step": step, "kl": round(float(loss), 4)})
                el = time.time() - t0
                log(f"  adapter step {step}/{steps} | kl {float(loss):.4f} | {el / 60:.1f} min | ETA {el / step * (steps - step) / 60:.0f} min")
            if step % eval_every == 0 or step == steps:
                v = evaluate(); hist["val"].append({"step": step, **v}); log(f"  entry adapter val step {step}: {v}")
                if v["kl"] < best["kl"]:
                    best = {"step": step, **v}; best_state = {k: x.detach().clone() for k, x in adapter.state_dict().items()}
    adapter.load_state_dict(best_state)
    hist["best"] = best
    save_small({"state": {k: x.cpu() for k, x in best_state.items()}, "hist": hist}, out_path)
    log(f"  entry adapter: best step {best['step']} {best} -> {Path(out_path).name}")
    return adapter, hist
