"""Recent Baselines: apt. Refactored from the supplied notebooks."""

from .config import nn, np, torch
from . import common as _m_common
from . import config as _cfg

def _head_scores(layer):
    sa=layer.attention.self; out=layer.attention.output.dense; nh=sa.num_attention_heads; hd=sa.attention_head_size
    scores=[]
    for hidx in range(nh):
        sl=slice(hidx*hd,(hidx+1)*hd)
        s=(sa.query.weight[sl].norm()+sa.key.weight[sl].norm()+sa.value.weight[sl].norm()+out.weight[:,sl].norm()).item()
        scores.append(s)
    return np.asarray(scores)

def _ffn_scores(layer):
    return (layer.intermediate.dense.weight.norm(dim=1)+layer.output.dense.weight.norm(dim=0)).detach().cpu().numpy()

def compute_structured_plan(model,head_keep_ratio=_cfg.APT_HEAD_KEEP_RATIO,ffn_keep_ratio=_cfg.APT_FFN_KEEP_RATIO):
    plan={"heads_to_prune":{},"ffn_keep":{}}
    for li,layer in enumerate(model.backbone.encoder.layer):
        hs=_head_scores(layer); keep=max(1,int(round(len(hs)*head_keep_ratio))); keep_ids=np.argsort(-hs)[:keep].tolist()
        prune=[i for i in range(len(hs)) if i not in keep_ids]; plan["heads_to_prune"][str(li)]=prune
        fs=_ffn_scores(layer); fk=max(1,int(round(len(fs)*ffn_keep_ratio))); plan["ffn_keep"][str(li)]=np.sort(np.argsort(-fs)[:fk]).tolist()
    return plan

def apt_flops_ratio(model,seq_lens):
    cfg=model.config; h=int(cfg.hidden_size); hd=int(cfg.hidden_size//cfg.num_attention_heads); full=[]; active=[]
    for n in seq_lens:
        f=0.; a=0.
        for layer in model.backbone.encoder.layer:
            fa,ff=_m_common.module_flops(int(n),h,int(cfg.intermediate_size),attn_hidden=h); f+=fa+ff
            ah=int(layer.attention.self.all_head_size); dff=int(layer.intermediate.dense.out_features)
            aa,af=_m_common.module_flops(int(n),h,dff,attn_hidden=ah); a+=aa+af
        full.append(f); active.append(a)
    return float(np.sum(active)/max(np.sum(full),1e-12))
def _linear_keep_out(linear, keep_idx):
    keep_idx = torch.as_tensor(
        keep_idx,
        dtype=torch.long,
        device=linear.weight.device
    )

    new = nn.Linear(
        linear.in_features,
        len(keep_idx),
        bias=linear.bias is not None
    ).to(
        device=linear.weight.device,
        dtype=linear.weight.dtype
    )

    with torch.no_grad():
        new.weight.copy_(linear.weight.index_select(0, keep_idx))

        if linear.bias is not None:
            new.bias.copy_(linear.bias.index_select(0, keep_idx))

    return new

def _linear_keep_in(linear, keep_idx):
    keep_idx = torch.as_tensor(
        keep_idx,
        dtype=torch.long,
        device=linear.weight.device
    )

    new = nn.Linear(
        len(keep_idx),
        linear.out_features,
        bias=linear.bias is not None
    ).to(
        device=linear.weight.device,
        dtype=linear.weight.dtype
    )

    with torch.no_grad():
        new.weight.copy_(linear.weight.index_select(1, keep_idx))

        if linear.bias is not None:
            new.bias.copy_(linear.bias)

    return new

def _manual_prune_attention_heads(layer, heads_to_prune):
    heads_to_prune = sorted(set(int(x) for x in heads_to_prune))

    if not heads_to_prune:
        return

    sa = layer.attention.self
    out_dense = layer.attention.output.dense

    n_heads = int(sa.num_attention_heads)
    head_dim = int(sa.attention_head_size)

    keep_heads = [
        h for h in range(n_heads)
        if h not in heads_to_prune
    ]

    if not keep_heads:
        raise RuntimeError("Cannot prune all attention heads.")

    keep_idx = []

    for h in keep_heads:
        keep_idx.extend(
            range(
                h * head_dim,
                (h + 1) * head_dim
            )
        )

    sa.query = _linear_keep_out(sa.query, keep_idx)
    sa.key = _linear_keep_out(sa.key, keep_idx)
    sa.value = _linear_keep_out(sa.value, keep_idx)

    layer.attention.output.dense = _linear_keep_in(
        out_dense,
        keep_idx
    )

    sa.num_attention_heads = len(keep_heads)
    sa.all_head_size = len(keep_heads) * head_dim

    if hasattr(layer.attention, "pruned_heads"):
        try:
            layer.attention.pruned_heads.update(heads_to_prune)
        except Exception:
            pass

def apply_structured_plan(model, plan):
    # ---------- Attention heads ----------
    for li, layer in enumerate(model.backbone.encoder.layer):
        heads = plan["heads_to_prune"].get(str(li), [])
        _manual_prune_attention_heads(layer, heads)

    # ---------- FFN neurons ----------
    for li, layer in enumerate(model.backbone.encoder.layer):
        keep = torch.tensor(
            plan["ffn_keep"][str(li)],
            dtype=torch.long
        )

        old_i = layer.intermediate.dense
        old_o = layer.output.dense

        keep_dev = keep.to(old_i.weight.device)

        ni = nn.Linear(
            old_i.in_features,
            len(keep),
            bias=old_i.bias is not None
        ).to(
            device=old_i.weight.device,
            dtype=old_i.weight.dtype
        )

        no = nn.Linear(
            len(keep),
            old_o.out_features,
            bias=old_o.bias is not None
        ).to(
            device=old_o.weight.device,
            dtype=old_o.weight.dtype
        )

        with torch.no_grad():
            ni.weight.copy_(
                old_i.weight.index_select(0, keep_dev)
            )

            if old_i.bias is not None:
                ni.bias.copy_(
                    old_i.bias.index_select(0, keep_dev)
                )

            no.weight.copy_(
                old_o.weight.index_select(1, keep_dev)
            )

            if old_o.bias is not None:
                no.bias.copy_(old_o.bias)

        layer.intermediate.dense = ni
        layer.output.dense = no

    return model
