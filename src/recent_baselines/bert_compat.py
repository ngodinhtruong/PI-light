"""Recent Baselines: bert compat. Refactored from the supplied notebooks."""

from .config import torch

def _make_ext_mask(attention_mask, dtype):
    ext = attention_mask[:, None, None, :].to(dtype=dtype)
    return (1.0 - ext) * torch.finfo(dtype).min

def _run_bert_layer(layer, h, ext):
    out = layer(h, attention_mask=ext)

    if isinstance(out, torch.Tensor):
        h = out
    elif isinstance(out, (tuple, list)):
        h = out[0]
    elif hasattr(out, "last_hidden_state"):
        h = out.last_hidden_state
    else:
        raise TypeError(f"Unsupported BertLayer output: {type(out)}")

    if h.ndim != 3:
        raise RuntimeError(f"Invalid BertLayer output shape: {tuple(h.shape)}")

    return h
