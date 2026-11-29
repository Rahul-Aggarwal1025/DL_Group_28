"""NativeMem (translator v7, Run 019): a NATIVE skipped-loop memory writer + a deep-loop READER LoRA + memory-aware exit.

Why (01_research/06_nativemem_hypothesis.md, C099): the v2-v6 translators memorise their training texts (on the same
training batches v5 cut the KL 35% vs v4, on held-out texts 5%); held-out error is context-dependent, so a bigger
per-token writer cannot reach it. NativeMem = (1) a small writer built from Ouro's own parts, (2) LoRA adapters that
let the deep loops (2-4) learn to read approximate memory, (3) a risk head for a memory-aware exit, trained on fresh
text with dense losses.

1. NativeWriter. For a token that stopped at loop e, layer l, skipped loop k > e:
      c   = GELU(A_l [K_e/rms ; V_e/rms] + Bh h_e/rms + b_l + s_e)       one latent per token-layer (shared by all k)
      z   = M_(e,k) c + m_(l,e,k)                                         loop-specific map (M shared over layers)
      dx  = U_l z                                                         change of the residual-stream input of layer l
      dK, dV = W_k^(l) dx , W_v^(l) dx                                    Ouro's OWN frozen K/V projections (D_l = [W_k;W_v] U_l)
   U = 0 at init -> copy-forward exactly. Exact slot: loop 2, layer 1 K/V = k_proj/v_proj(input_layernorm(h_1)) (the
   true value; in the teacher-forced pass the parallel loop already computes it, so the slot is simply not replaced).
   risk(h_1): linear head -> predicted log error of this token's translated memory (MemAware rule, early_exit.py).
   Cost (r_enc 128, r_dec 96): +0.041 / 0.026 / 0.018 loop per exit at loop 1 / 2 / 3 (v5: 0.153 / 0.102 / 0.051).
2. Reader: LoopLoRA on q_proj and o_proj of every layer, separate adapters for loops 2, 3, 4 (0-based 1..3), B = 0 at
   init (== Ouro). Off in loop 1 and in every teacher pass. model._reader_state.loop selects the adapters.
"""
import io, json, math, os, random, re, hashlib, time, types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from kv_translator import (unrope, rope, _rms, _write_chunked, _batch_tensors, _split_rows, _e2e_batches,
                           capture_loop_kv, importance_weights, ee_teacher_forced, e2e_loss, load_translator)


# ----------------------------------------------------------------------------------------- 1. native writer
class NativeWriter(nn.Module):
    kind = "native"

    def __init__(self, L, K, hidden, kv_dim, r_enc=128, r_dec=96, exact_first=True, name="nm7"):
        super().__init__()
        self.L, self.K, self.hidden, self.kv_dim = L, K, hidden, kv_dim
        self.r_enc, self.r_dec, self.exact_first, self.name = r_enc, r_dec, exact_first, name
        self.pairs = [(e, k) for e in range(K - 1) for k in range(e + 1, K)]
        self.pidx = {p: i for i, p in enumerate(self.pairs)}
        P = len(self.pairs)
        self.A = nn.Parameter(torch.randn(L, 2 * kv_dim, r_enc) / math.sqrt(2 * kv_dim))
        self.Bh = nn.Parameter(torch.randn(hidden, r_enc) / math.sqrt(hidden))
        self.b_enc = nn.Parameter(torch.zeros(L, r_enc))
        self.src_emb = nn.Parameter(torch.zeros(K - 1, r_enc))
        self.M = nn.Parameter(torch.randn(P, r_dec, r_enc) / math.sqrt(r_enc))
        self.m = nn.Parameter(torch.zeros(L, P, r_dec))
        self.U = nn.Parameter(torch.zeros(L, hidden, r_dec))                 # zero -> copy-forward
        self.w_risk = nn.Parameter(torch.zeros(hidden))
        self.b_risk = nn.Parameter(torch.zeros(()))
        self._bound, self._D, self._hc = None, None, (None, None)

    def config(self):
        return dict(kind="native", L=self.L, K=self.K, hidden=self.hidden, kv_dim=self.kv_dim, r_enc=self.r_enc,
                    r_dec=self.r_dec, exact_first=self.exact_first, name=self.name)

    def __repr__(self):
        return f"NativeWriter({self.name}, r_enc={self.r_enc}, r_dec={self.r_dec}, exact_first={self.exact_first})"

    def trainable(self, risk=True):
        return [p for n, p in self.named_parameters() if risk or not n.endswith("_risk")]

    # -- binding to the (frozen) model and folding the decoder
    def prepare(self, model):
        """Bind Ouro's K/V projections and compute D_l = [W_k; W_v] U_l. Call once per training step (with grad, so U
        learns through it) and once before evaluation / generation (no grad)."""
        layers = model.model.layers
        self._bound = types.SimpleNamespace(ln0=layers[0].input_layernorm, k0=layers[0].self_attn.k_proj,
                                            v0=layers[0].self_attn.v_proj,
                                            W=[(l.self_attn.k_proj.weight, l.self_attn.v_proj.weight) for l in layers])
        D = []
        for l, (wk, wv) in enumerate(self._bound.W):
            u = self.U[l].to(wk.dtype)
            D.append(torch.cat([wk @ u, wv @ u], 0).float())                 # 2kv, r_dec (model dtype matmul)
        self._D = torch.stack(D)
        self._hc = (None, None)

    def is_exact(self, layer, e, k):
        return self.exact_first and layer == 0 and e == 0 and k == 1

    def _hb(self, h):
        if self._hc[0] is h:                       # same h for all layers of one commit (engine): encode once
            return self._hc[1]
        hf = h.float()
        hb = (hf / _rms(hf)) @ self.Bh
        self._hc = (h, hb)
        return hb

    def encode(self, layer, e, kr, vr, hb):
        x = torch.cat([kr / _rms(kr), vr / _rms(vr)], -1)
        return F.gelu(x @ self.A[layer] + hb + self.b_enc[layer] + self.src_emb[e])

    def decode(self, layer, e, k, c):
        p = self.pidx[(e, k)]
        z = c @ self.M[p].t() + self.m[layer, p]
        return (z @ self._D[layer].t()).split(self.kv_dim, -1)               # raw (RoPE-free) dK, dV

    def risk(self, h):
        return (h.float() / _rms(h.float())) @ self.w_risk + self.b_risk

    def _exact_kv(self, h):
        """True loop-2 / layer-1 K (RoPE-free) and V of tokens whose loop-1 output is h [N, hidden]."""
        b = self._bound
        x = b.ln0(h.to(b.k0.weight.dtype))
        return b.k0(x).float(), b.v0(x).float()

    # -- training forms
    def _delta_one(self, layer, p, kr, vr, h, c=None):
        e, k = self.pairs[p]
        return self.decode(layer, e, k, self.encode(layer, e, kr, vr, (h / _rms(h)) @ self.Bh))

    def deltas(self, p, kr, vr, h, layers=None):
        """Stage A batch form. kr, vr [L', N, kv] (RoPE removed), h [N, hidden] -> dK, dV [L', N, kv]."""
        ls = slice(None) if layers is None else layers
        e, k = self.pairs[p]
        x = torch.cat([kr / _rms(kr), vr / _rms(vr)], -1)
        c = F.gelu(torch.einsum("lnd,ldr->lnr", x, self.A[ls]) + ((h / _rms(h)) @ self.Bh)[None]
                   + self.b_enc[ls][:, None] + self.src_emb[e])
        z = torch.einsum("lnr,sr->lns", c, self.M[p]) + self.m[ls, p][:, None]
        dk, dv = torch.einsum("lns,lds->lnd", z, self._D[ls]).split(self.kv_dim, -1)
        if layers is None and self.is_exact(0, e, k):
            with torch.no_grad():
                xk, xv = self._exact_kv(h)
            dk = torch.cat([(xk - kr[0])[None], dk[1:]]); dv = torch.cat([(xv - vr[0])[None], dv[1:]])
        return dk, dv

    # -- inference form (early_exit.LoopCache.commit)
    @torch.no_grad()
    def translate(self, ek, ev, h, exit_loop, layer, cos, sin, ctx=None, e_next=None):
        B, H, _, D = ek.shape
        kr = unrope(ek.float(), cos.float(), sin.float()).permute(0, 2, 1, 3).reshape(B, H * D)
        vr = ev.float().permute(0, 2, 1, 3).reshape(B, H * D)
        hb = self._hb(h)
        dks = {k: torch.zeros_like(kr) for k in range(1, self.K)}
        dvs = {k: torch.zeros_like(vr) for k in range(1, self.K)}
        for e in range(self.K - 1):
            rows = exit_loop == e
            if not bool(rows.any()):
                continue
            c = self.encode(layer, e, kr[rows], vr[rows], hb[rows].float())
            for k in range(e + 1, self.K):
                a, b = self.decode(layer, e, k, c)
                dks[k][rows], dvs[k][rows] = a, b
        out = {}
        for k in range(1, self.K):
            Kk = ek.float() + rope(dks[k].view(B, 1, H, D).permute(0, 2, 1, 3), cos.float(), sin.float())
            Vk = ev.float() + dvs[k].view(B, 1, H, D).permute(0, 2, 1, 3)
            out[k] = [Kk, Vk]
        rows0 = exit_loop == 0
        if self.exact_first and layer == 0 and bool(rows0.any()):
            xk, xv = self._exact_kv(h[rows0])
            N = xk.shape[0]
            out[1][0][rows0] = rope(xk.view(N, 1, H, D).permute(0, 2, 1, 3), cos[rows0].float(), sin[rows0].float())
            out[1][1][rows0] = xv.view(N, 1, H, D).permute(0, 2, 1, 3)
        return {k: (a.to(ek.dtype), b.to(ev.dtype)) for k, (a, b) in out.items()}


def save_writer(w, path, extra=None):
    buf = io.BytesIO()
    torch.save({"config": w.config(), "state": {k: v.detach().to(torch.bfloat16).cpu() for k, v in w.state_dict().items()},
                "extra": extra or {}}, buf)
    _write_chunked(buf.getvalue(), path)


# ----------------------------------------------------------------------------------------- 2. deep-loop reader LoRA
class LoopLoRA(nn.Module):
    def __init__(self, base, loops, r, alpha, state):
        super().__init__()
        self.base, self.loops, self.r, self.state = base, tuple(loops), r, state
        self.idx = {l: i for i, l in enumerate(self.loops)}
        din, dout = base.in_features, base.out_features
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(len(loops), r, din, device=dev) / math.sqrt(din))
        self.B = nn.Parameter(torch.zeros(len(loops), dout, r, device=dev))
        self.scale = alpha / r

    @property
    def weight(self):                               # code that inspects q_proj/o_proj weights keeps working
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        i = self.idx.get(self.state.loop)
        if i is None:
            return y
        return y + ((x.float() @ self.A[i].t()) @ self.B[i].t() * self.scale).to(y.dtype)


def install_reader(model, r=16, alpha=32, loops=(1, 2, 3), modules=("q_proj", "o_proj")):
    """Wrap q_proj / o_proj of every layer with per-loop LoRA adapters (0-based loops; default = loops 2-4). Returns
    the list of LoRA parameters (trainable, fp32). Idempotent check: refuses to install twice."""
    assert getattr(model, "_reader_state", None) is None, "reader already installed"
    state = types.SimpleNamespace(loop=-1)
    model._reader_state = state
    model._reader_cfg = dict(r=r, alpha=alpha, loops=list(loops), modules=list(modules))
    params = []
    for layer in model.model.layers:
        for mname in modules:
            w = LoopLoRA(getattr(layer.self_attn, mname), loops, r, alpha, state)
            setattr(layer.self_attn, mname, w)
            params += [w.A, w.B]
    return params


def reader_params(model):
    return [p for layer in model.model.layers for m in model._reader_cfg["modules"]
            for p in (getattr(layer.self_attn, m).A, getattr(layer.self_attn, m).B)]


def reader_state_dict(model):
    return {f"{l}.{m}.{x}": getattr(getattr(layer.self_attn, m), x).detach().float().cpu()
            for l, layer in enumerate(model.model.layers) for m in model._reader_cfg["modules"] for x in ("A", "B")}


def save_reader(model, path, extra=None):
    buf = io.BytesIO()
    torch.save({"config": model._reader_cfg, "state": reader_state_dict(model), "extra": extra or {}}, buf)
    _write_chunked(buf.getvalue(), path)


def load_reader(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if getattr(model, "_reader_state", None) is None:
        install_reader(model, **ck["config"])
    with torch.no_grad():
        for l, layer in enumerate(model.model.layers):
            for m in model._reader_cfg["modules"]:
                w = getattr(layer.self_attn, m)
                w.A.copy_(ck["state"][f"{l}.{m}.A"]); w.B.copy_(ck["state"][f"{l}.{m}.B"])
    return ck.get("extra", {})


def load_nativemem(model, writer_path, reader_path=None, device=None):
    """Writer (+ reader adapters installed into `model`) ready for early_exit.ee_generate."""
    w, extra = load_translator(writer_path, device=device or model.device)
    if reader_path is not None:
        load_reader(model, reader_path)
    w.prepare(model)
    return w, extra


# ----------------------------------------------------------------------------------------- 3. fresh training text
_words = lambda t: re.findall(r"[a-z0-9]+", t.lower())


def _grams(t, n=10):
    w = _words(t)
    return {hashlib.md5(" ".join(w[i:i + n]).encode()).hexdigest()[:16] for i in range(len(w) - n + 1)}


def gsm8k_human_text(answer):
    body, _, final = answer.partition("####")
    body = re.sub(r"<<[^>]*>>", "", body)
    lines = [x.strip() for x in body.strip().split("\n") if x.strip()]
    return " " + " ".join(lines) + f" The answer is {final.strip().replace(',', '')}.\n\n"


def select_human_texts(project, out_f, n_gsm8k=3000, n_math=3000, seed=0, log=print):
    """Pick human-written GSM8K / MATH-train solutions as teacher-forced training text (no generation needed): prompts
    never used by any earlier translator file or dev set, MATH 'train/' ids only (no MATH-500 overlap), 10-gram
    decontamination vs the test/dev blocklist + test questions. Writes text rows {id, bench, question, answer}
    (no tokenizer needed -> built on the laptop side, uploaded with 04_data/processed/translator)."""
    P = Path(project)
    rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    used = set()
    for f in (P / "04_data/processed/translator").glob("translator_*.jsonl"):
        used |= {r["id"] for r in rd(f)}
    for f in (P / "04_data/processed/dev").glob("*.jsonl"):
        used |= {r.get("id") for r in rd(f)}
    block = set(json.load(open(P / "04_data/processed/translator/decontam_blocklist.json"))["ngrams"])
    for f in (P / "04_data/processed/subsets").glob("*.jsonl"):
        for r in rd(f):
            block |= _grams(r.get("question", "") or r.get("prompt", ""))
    t500 = P / "04_data/raw/train/math500_prm800k_test.jsonl"
    for r in (rd(t500) if t500.exists() else []):
        block |= _grams(r["problem"])
    rng = random.Random(seed)
    rows, drop = [], {"used": 0, "contam": 0}
    cand = [(f"gsm8k_train/{i}", r) for i, r in enumerate(rd(P / "04_data/raw/train/gsm8k_train.jsonl"))]
    rng.shuffle(cand)
    for rid, r in cand:
        if len(rows) >= n_gsm8k: break
        if rid in used: drop["used"] += 1; continue
        if _grams(r["question"]) & block: drop["contam"] += 1; continue
        rows.append({"id": "hum/" + rid, "bench": "gsm8k", "question": r["question"], "answer": gsm8k_human_text(r["answer"])})
    mrows = [r for r in rd(P / "04_data/raw/train/math_prm800k_train.jsonl") if r["unique_id"].startswith("train/")]
    rng.shuffle(mrows)
    nm = 0
    for r in mrows:
        if nm >= n_math: break
        rid = "math_train/" + r["unique_id"]
        if rid in used: drop["used"] += 1; continue
        if _grams(r["problem"]) & block: drop["contam"] += 1; continue
        rows.append({"id": "hum/" + rid, "bench": "math500", "question": r["problem"], "answer": " " + r["solution"].strip() + "\n\n"})
        nm += 1
    with open(out_f, "w", encoding="utf-8") as fo:
        for r in rows: fo.write(json.dumps(r) + "\n")
    log(f"human texts: {len(rows)} -> {Path(out_f).name} (gsm8k {len(rows) - nm}, math {nm}; dropped {drop})")
    return len(rows)


def tokenize_human_rows(tok, text_f, out_f, max_gen=512, log=print):
    """Text rows -> training rows {id, bench, prompt_ids, gen_ids} with the eval prompt templates. Idempotent."""
    from prompts import build_prompt
    out_f = Path(out_f)
    if out_f.exists() and out_f.stat().st_size:
        n = sum(1 for _ in open(out_f, encoding="utf-8")); log(f"human rows: {out_f.name} exists ({n})"); return n
    out_f.parent.mkdir(parents=True, exist_ok=True)
    n, long_ = 0, 0
    tmp = out_f.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fo:
        for l in open(text_f, encoding="utf-8"):
            r = json.loads(l)
            g = tok(r["answer"], add_special_tokens=False)["input_ids"]
            if len(g) > max_gen: long_ += 1; continue
            fo.write(json.dumps({"id": r["id"], "bench": r["bench"], "gen_ids": g,
                                 "prompt_ids": tok(build_prompt(r["bench"], {"question": r["question"]}))["input_ids"]}) + "\n")
            n += 1
    os.replace(tmp, out_f)
    log(f"human rows: {n} tokenized -> {out_f.name} ({long_} longer than {max_gen} tokens dropped)")
    return n


# ----------------------------------------------------------------------------------------- 4. Stage A: K/V pre-training
def _stageA_loss(w, Kc, Vc, Hc, wK, wV):
    """Importance-weighted K/V error relative to copy-forward, all pairs (one backward) + risk-head regression on the
    per-token log error of the loop-1 -> loop-2 translation. Returns loss, {pair: (eK, eV)}, risk pred/label."""
    tot, res = 0.0, {}
    for p, (e, k) in enumerate(w.pairs):
        kr, vr, h = Kc[e].float(), Vc[e].float(), Hc[e].float()
        tk, tv = Kc[k].float() - kr, Vc[k].float() - vr
        dk, dv = w.deltas(p, kr, vr, h)
        wk, wv = wK[k].unsqueeze(1), wV.unsqueeze(1)
        ek = (wk * (dk - tk).pow(2)).sum((1, 2)) / (wk * tk.pow(2)).sum((1, 2)).clamp(min=1e-12)
        ev = (wv * (dv - tv).pow(2)).sum((1, 2)) / (wv * tv.pow(2)).sum((1, 2)).clamp(min=1e-12)
        tot = tot + (ek.mean() + ev.mean()) / 2 / len(w.pairs)
        res[f"{e + 1}->{k + 1}"] = (float(ek.mean()), float(ev.mean()))
        if (e, k) == (0, 1):
            with torch.no_grad():
                lab = ((wk * (dk - tk).pow(2)).sum((0, 2)) + (wv * (dv - tv).pow(2)).sum((0, 2))).clamp(min=1e-8).log()
    pred = w.risk(Hc[0])
    rl = F.mse_loss(pred - pred.mean(), lab - lab.mean())          # centred: learns the ranking, not the offset
    return tot + rl, res, pred.detach(), lab


def train_native_stageA(model, tok, files, out_path, name, r_enc=128, r_dec=96, exact_first=True, epochs=1,
                        seqs_per_step=8, tokens_per_step=1024, lr=1e-3, wd=0.01, val_frac=0.05, seed=0, log=print,
                        max_steps=None, eval_every=200, n_weight_batches=24):
    """Pre-train a fresh NativeWriter (+ risk head) on the importance-weighted K/V error (the v2 loss), one pass over
    `files` (per-file split = the SAME held-out rows as v5 for v5's files). Saves the writer with extra = {history,
    risk quantiles among confident held-out tokens (for MemAware), importance weights}."""
    dev = model.device
    files, val, tr_rows = _split_rows(files, val_frac, seed)
    rng = random.Random(seed); torch.manual_seed(seed)
    c = model.config
    hd = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
    w = NativeWriter(c.num_hidden_layers, getattr(c, "total_ut_steps", 4), c.hidden_size, c.num_key_value_heads * hd,
                     r_enc=r_enc, r_dec=r_dec, exact_first=exact_first, name=name).to(dev)
    total = math.ceil(len(tr_rows) / seqs_per_step) * epochs if max_steps is None else max_steps
    opt = torch.optim.AdamW(w.parameters(), lr=lr, weight_decay=wd)
    warm = min(50, max(1, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    wrng = random.Random(seed + 2)
    wb = [_batch_tensors(tr_rows[i:i + seqs_per_step], tok.pad_token_id, dev, 1, wrng)[:2]
          for i in range(0, min(len(tr_rows), n_weight_batches * seqs_per_step), seqs_per_step)]
    wK, wV = importance_weights(model, wb)
    vrng = random.Random(seed + 1)
    val_b = [_batch_tensors(val[i:i + seqs_per_step], tok.pad_token_id, dev, tokens_per_step, vrng)
             for i in range(0, len(val), seqs_per_step)]
    log(f"stage A {w!r} | {sum(p.numel() for p in w.parameters()) / 1e6:.1f}M params | files {[Path(f).name for f in files]} | "
        f"train seqs {len(tr_rows)} val {len(val)} | {total} steps | lr {lr}")

    @torch.no_grad()
    def evaluate(final=False):
        w.eval(); w.prepare(model)
        agg, n, preds, labs, conf = {}, 0, [], [], []
        for ids, am, sb, st in val_b:
            Kc, Vc, Hc = capture_loop_kv(model, ids, am, sb, st)
            _, r, pr, lb = _stageA_loss(w, Kc, Vc, Hc, wK, wV)
            for key, (a, b) in r.items():
                x = agg.setdefault(key, [0.0, 0.0]); x[0] += a; x[1] += b
            preds.append(pr); labs.append(lb)
            if final:
                z = model.lm_head(Hc[0]).float(); z[:, 3] = float("-inf")
                conf.append(z.softmax(-1).max(-1).values >= 0.9)
            n += 1
        w.train()
        pr, lb = torch.cat(preds), torch.cat(labs)
        corr = float(torch.corrcoef(torch.stack([pr, lb]))[0, 1]) if pr.numel() > 2 else 0.0
        out = {"pairs": {k: (round(a / n, 4), round(b / n, 4)) for k, (a, b) in agg.items()}, "risk_corr": round(corr, 3)}
        out["mean_1x"] = round(sum(sum(v) / 2 for k, v in out["pairs"].items() if k.startswith("1->")) / 3, 4)
        if final:
            pc = pr[torch.cat(conf)]
            if pc.numel() == 0: pc = pr
            out["risk_q"] = {str(q): float(torch.quantile(pc, q / 100)) for q in (50, 60, 70, 75, 80, 85, 90)}
            out["n_conf_val_tokens"] = int(pc.numel())
        return out

    hist = {"val": [], "train": []}
    v = evaluate(); hist["val"].append({"step": 0, **v}); log(f"  val step 0 (copy-forward = 1.0): {v}")
    step, t0 = 0, time.time()
    for ep in range(epochs):
        rng.shuffle(tr_rows)
        for i in range(0, len(tr_rows), seqs_per_step):
            if step >= total: break
            ids, am, sb, st = _batch_tensors(tr_rows[i:i + seqs_per_step], tok.pad_token_id, dev, tokens_per_step, rng)
            Kc, Vc, Hc = capture_loop_kv(model, ids, am, sb, st)
            opt.zero_grad(set_to_none=True)
            w.prepare(model)
            loss, r, _, _ = _stageA_loss(w, Kc, Vc, Hc, wK, wV)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(w.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 25 == 0 or step == 1:
                hist["train"].append({"step": step, "loss": round(float(loss), 4)})
                el = time.time() - t0
                log(f"  step {step}/{total} | loss {float(loss):.4f} | 1->2 {tuple(round(x, 3) for x in r['1->2'])} | "
                    f"{el / 60:.1f} min | ETA {el / step * (total - step) / 60:.0f} min")
            if step % eval_every == 0:
                v = evaluate(); hist["val"].append({"step": step, **v}); log(f"  val step {step}: {v}")
            del Kc, Vc, Hc
    v = evaluate(final=True); hist["val"].append({"step": step, **v}); log(f"  val final (step {step}): {v}")
    save_writer(w, out_path, extra={"history": hist, "risk_q": v["risk_q"], "wK": wK.cpu(), "wV": wV.cpu(),
                                    "files": [str(Path(f).name) for f in files], "stage": "A"})
    log(f"saved {out_path}")
    return w, hist


# ----------------------------------------------------------------------------------------- 5. Stage B: end to end
class _EMA:
    def __init__(self, params, decay):
        self.p, self.d = params, decay
        self.s = [x.detach().clone() for x in params]

    @torch.no_grad()
    def update(self):
        for s, x in zip(self.s, self.p): s.mul_(self.d).add_(x.detach(), alpha=1 - self.d)

    @torch.no_grad()
    def swap(self):                                  # swap live <-> EMA weights (call twice to restore)
        for s, x in zip(self.s, self.p):
            t = x.detach().clone(); x.copy_(s); s.copy_(t)


def train_nativemem_e2e(model, tok, files, writer_ckpt, out_writer, out_reader, name, rules, use_reader=True,
                        reader_rank=16, steps=2000, seqs_per_step=4, max_tokens=1600, lr_writer=1e-4, lr_reader=2e-4,
                        wd=0.01, lam_align=1.0, lam_kv=0.1, ema=0.995, val_frac=0.05, seed=0, eval_every=250,
                        ckpt_every=250, core_files=6, log=print, resume=True, _stop_after=None):
    """Stage B: writer (+ reader LoRA) end to end under real early exit (teacher-forced), Ouro frozen.
    loss = KL(full depth || early exit) + lam_align * attention-output alignment + lam_kv * K/V anchor.
    Model selection on the EMA weights by held-out KL over the first `core_files` files (= v5's 368 held-out texts).
    Logs once: copy-forward and ORACLE-memory KL (the floor from stop decisions alone) on the same held-out texts."""
    dev = model.device
    out_writer, out_reader = Path(out_writer), Path(out_reader)
    resume_f = Path(str(out_writer) + ".resume")
    files, val, tr_rows = _split_rows(files, val_frac, seed)
    by_id = {r["id"]: r for r in tr_rows}
    assert len(by_id) == len(tr_rows), "row ids must be unique across files"
    rng = random.Random(seed); torch.manual_seed(seed)
    w, extraA = load_translator(writer_ckpt, device=dev)
    w.name = name; w.train()
    for p in w.parameters(): p.requires_grad_(False)
    wparams = w.trainable(risk=False)
    for p in wparams: p.requires_grad_(True)
    rparams = []
    if use_reader:
        rparams = install_reader(model, r=reader_rank, alpha=2 * reader_rank) if getattr(model, "_reader_state", None) is None \
            else reader_params(model)
        for p in rparams: p.requires_grad_(True)
    wKV = {"wK": extraA["wK"].to(dev).float(), "wV": extraA["wV"].to(dev).float()}
    mk = lambda seqs: _batch_tensors(seqs, tok.pad_token_id, dev, 10 ** 9, rng)
    val_batches = [(b[0]["_src"], mk(b)) for fi in range(len(files))
                   for b in _e2e_batches([r for r in val if r["_src"] == fi], seqs_per_step, max_tokens, random.Random(seed + 1))]
    ema_ = _EMA(wparams + rparams, ema)

    @torch.no_grad()
    def evaluate(translator, oracle=False):
        if translator is not None: translator.eval(); translator.prepare(model)
        acc = {}
        for src, (ids, am, gb, gt) in val_batches:
            _, m = e2e_loss(ee_teacher_forced(model, ids, am, gb, gt, rules[0], translator, oracle=oracle))
            for key in ("all", "core" if src < core_files else "new", src):
                a = acc.setdefault(key, [0.0] * 4)
                a[0] += m["kl_deep"] * m["n_deep"]; a[1] += m["n_deep"]; a[2] += m["avg_loops"] * m["n"]; a[3] += m["n"]
        if translator is not None: translator.train()
        f = lambda a: {"kl_deep": round(a[0] / max(1, a[1]), 4), "avg_loops": round(a[2] / max(1, a[3]), 3)}
        out = {k: f(acc[k]) for k in ("all", "core", "new") if k in acc}
        out["by_file"] = {Path(files[k]).stem: f(acc[k])["kl_deep"] for k in range(len(files)) if k in acc}
        return out

    def ev_ema():
        ema_.swap(); v = evaluate(w); ema_.swap(); return v

    def save_best(v, step):
        ema_.swap()
        save_writer(w, out_writer, extra={"partial": True, "best": dict(best), "risk_q": extraA.get("risk_q"),
                                          "wK": extraA["wK"], "wV": extraA["wV"], "stage": "B"})
        if use_reader: save_reader(model, out_reader, extra={"best": dict(best)})
        ema_.swap()

    step, skipped, cur_max = 0, 0, max_tokens
    if resume and resume_f.exists():
        ck = torch.load(resume_f, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for p, x in zip(wparams + rparams, ck["live"]): p.copy_(x)
            for s, x in zip(ema_.s, ck["ema"]): s.copy_(x)
        hist, best, step, skipped, cur_max = ck["hist"], ck["best"], ck["step"], ck["skipped"], ck["cur_max"]
        rng.setstate(ck["rng"])
        log(f"stage B {name}: RESUMED at step {step}; best {best}")
    else:
        hist = {"files": [Path(f).name for f in files], "val": [], "train": []}
        hist["val_copy_forward"] = evaluate(None)
        hist["val_oracle_floor"] = evaluate(None, oracle=True)
        log(f"stage B {name} | writer {w!r} {sum(p.numel() for p in wparams) / 1e6:.1f}M trainable | reader "
            f"{sum(p.numel() for p in rparams) / 1e6:.1f}M | train seqs {len(tr_rows)} val {len(val)} | steps {steps} | "
            f"rules {[r.name for r in rules]} | lam_align {lam_align} lam_kv {lam_kv} ema {ema}")
        log(f"  val copy-forward: {hist['val_copy_forward']}")
        log(f"  val ORACLE memory (decision floor): {hist['val_oracle_floor']}")
        v = evaluate(w); hist["val"].append({"step": 0, **v}); log(f"  val step 0 (stage A writer): {v}")
        best = {"step": 0, "kl_core": v["core"]["kl_deep"]}
        save_best(v, 0)
    groups = [{"params": wparams, "lr": lr_writer, "weight_decay": wd}]
    if rparams: groups.append({"params": rparams, "lr": lr_reader, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    s0 = step
    warm = 50 if s0 == 0 else 20
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, (s + s0) / steps))))
    allp = wparams + rparams
    t0 = time.time()
    while step < steps:
        for b in _e2e_batches(tr_rows, seqs_per_step, max_tokens, rng):
            if step >= steps: break
            seqs = [by_id[r["id"]] for r in b]
            while len(seqs) > 1 and len(seqs) * max(len(r["prompt_ids"]) + len(r["gen_ids"]) for r in seqs) > cur_max:
                seqs = seqs[:-1]
            rule = rng.choice(rules)
            done = False
            while not done:
                ids, am, gb, gt = mk(seqs)
                try:
                    opt.zero_grad(set_to_none=True)
                    w.prepare(model)
                    out = ee_teacher_forced(model, ids, am, gb, gt, rule, w, grad=True, align=lam_align > 0,
                                            anchor=wKV if lam_kv > 0 else None)
                    kl, m = e2e_loss(out)
                    loss = kl + lam_align * out.get("align", 0.0) + lam_kv * out.get("anchor", 0.0)
                    if loss.requires_grad:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(allp, 1.0)
                        opt.step(); ema_.update()
                    done = True
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True); out = loss = None; torch.cuda.empty_cache()
                    cur_max = max(256, int(len(seqs) * ids.shape[1] * 0.75))
                    log(f"  OOM at step {step} ({len(seqs)} seqs x {ids.shape[1]}) -> token budget {cur_max}")
                    if len(seqs) == 1: skipped += 1; break
                    seqs = seqs[:max(1, len(seqs) // 2)]
            if not done: continue
            sched.step(); step += 1
            if step % 25 == 0 or step == s0 + 1:
                rec = {"step": step, "rule": rule.name, **m, "align": float(out.get("align", 0.0)), "anchor": float(out.get("anchor", 0.0))}
                hist["train"].append(rec)
                el = time.time() - t0
                log(f"  step {step}/{steps} | {rule.name} | kl {m['kl_deep']:.4f} align {rec['align']:.4f} anchor "
                    f"{rec['anchor']:.4f} | loops {m['avg_loops']:.2f} | {el / 60:.1f} min | ETA {el / (step - s0) * (steps - step) / 60:.0f} min")
            if step % eval_every == 0 or step == steps:
                v = ev_ema(); hist["val"].append({"step": step, **v}); log(f"  val step {step} (EMA): {v}")
                if v["core"]["kl_deep"] < best["kl_core"]:
                    best.update(step=step, kl_core=v["core"]["kl_deep"]); save_best(v, step)
            if ckpt_every and step % ckpt_every == 0:
                buf = io.BytesIO()
                torch.save({"live": [p.detach().cpu() for p in allp], "ema": [s.cpu() for s in ema_.s], "hist": hist,
                            "best": best, "step": step, "skipped": skipped, "cur_max": cur_max, "rng": rng.getstate()}, buf)
                _write_chunked(buf.getvalue(), resume_f)
            if _stop_after is not None and step >= _stop_after:
                raise RuntimeError(f"test stop at step {step}")
    hist["best"] = dict(best)
    log(f"  done: best EMA step {best['step']} core KL {best['kl_core']} (v5 on the same texts: 0.0739) | "
        f"floor {hist['val_oracle_floor']['core']['kl_deep']} | copy-forward {hist['val_copy_forward']['core']['kl_deep']}")
    ck = torch.load(out_writer, map_location="cpu", weights_only=False)
    ck["extra"].update(history=hist, partial=False)
    buf = io.BytesIO(); torch.save(ck, buf); _write_chunked(buf.getvalue(), out_writer)
    if resume_f.exists(): os.remove(resume_f)
    return hist
