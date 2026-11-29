"""Shared helpers for loading and running Ouro looped LMs."""
import os, sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(PROJECT / "08_models" / ".hf_cache"))


def patch_ouro_cache(model):
    """Fix Ouro's UniversalTransformerCache for padded (batched) generation.

    The cache never registers HF 'layers', so transformers' mask builder thinks the
    cache is empty and builds a 1-position mask while decoding: padding is ignored
    (wrong outputs) and on CUDA SDPA crashes with '(*bias): last dimension must be
    contiguous'. Reporting the real cached length fixes both.
    """
    mod = sys.modules[type(model).__module__]
    def _mask_sizes(self, cache_position, layer_idx=0):
        return self.get_seq_length() + cache_position.shape[0], 0
    mod.UniversalTransformerCache.get_mask_sizes = _mask_sizes
    return model


def set_loops(model, k):
    """Fixed number of recurrent loops for every token (Ouro default = 4)."""
    model.model.total_ut_steps = int(k)


def load_ouro(name="Ouro-1.4B", dtype=None, device="cuda"):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    path = str(PROJECT / "08_models" / name)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, dtype=dtype or torch.bfloat16, device_map=device).eval()
    patch_ouro_cache(model)
    return tok, model
