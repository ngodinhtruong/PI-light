"""Pi Light: budget. Refactored from the supplied notebooks."""

from .config import accuracy_score, f1_score, np, precision_recall_fscore_support, torch
from . import config as _cfg
from . import features as _m_features

PI_FEATURE_INDEX={name:i for i,name in enumerate(_m_features.PI_FEATURE_NAMES)}

def batch_inputs(batch):
    out={
        "input_ids":batch["input_ids"].to(_cfg.DEVICE),
        "attention_mask":batch["attention_mask"].to(_cfg.DEVICE),
        "pi_features":batch["pi_features"].to(_cfg.DEVICE)
    }
    if "token_type_ids" in batch:
        out["token_type_ids"]=batch["token_type_ids"].to(_cfg.DEVICE)
    return out

def metric_dict(y,pred):
    y=np.asarray(y)
    pred=np.asarray(pred)

    precision,recall,f1c,_=precision_recall_fscore_support(
        y,pred,labels=np.arange(_cfg.NUM_CLASSES),zero_division=0
    )

    return {
        "accuracy":float(accuracy_score(y,pred)),
        "macro_precision":float(np.mean(precision)),
        "macro_recall":float(np.mean(recall)),
        "macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),

        "precision_neg":float(precision[0]),
        "precision_neu":float(precision[1]),
        "precision_pos":float(precision[2]),

        "recall_neg":float(recall[0]),
        "recall_neu":float(recall[1]),
        "recall_pos":float(recall[2]),

        "f1_neg":float(f1c[0]),
        "f1_neu":float(f1c[1]),
        "f1_pos":float(f1c[2]),
    }

def _pi_col(pi_tensor,name):
    return pi_tensor[:,PI_FEATURE_INDEX[name]].float()

def pi_difficulty(pi_tensor):
    """
    Frozen, label-free semantic difficulty in [0,1].
    Zero-PI samples receive a neutral difficulty corresponding to ZERO_PI_BUDGET.
    """
    uncertainty=_pi_col(pi_tensor,"uncertainty_count")
    conflict=_pi_col(pi_tensor,"conflict_score")
    ncat=_pi_col(pi_tensor,"num_categories")
    ndir=_pi_col(pi_tensor,"num_directions")
    nconcept=_pi_col(pi_tensor,"num_concepts")
    npair=_pi_col(pi_tensor,"num_pairs")
    pair_cov=_pi_col(pi_tensor,"pair_coverage")

    has_evidence=(
        (nconcept>0) | (ndir>0) | (uncertainty>0)
    ).float()

    low_pair=(1.0-pair_cov).clamp(0,1)*has_evidence

    d=(
        _cfg.DIFFICULTY_WEIGHTS["uncertainty_count"]*uncertainty
        +_cfg.DIFFICULTY_WEIGHTS["conflict_score"]*conflict
        +_cfg.DIFFICULTY_WEIGHTS["num_categories"]*ncat
        +_cfg.DIFFICULTY_WEIGHTS["num_directions"]*ndir
        +_cfg.DIFFICULTY_WEIGHTS["num_concepts"]*nconcept
        +_cfg.DIFFICULTY_WEIGHTS["num_pairs"]*npair
        +_cfg.DIFFICULTY_WEIGHTS["low_pair_coverage"]*low_pair
    ).clamp(0,1)

    # If no semantic evidence exists, do not assume easy/hard.
    neutral_d=(_cfg.ZERO_PI_BUDGET-_cfg.BUDGET_MIN)/max(_cfg.BUDGET_MAX-_cfg.BUDGET_MIN,1e-8)
    neutral_d=float(np.clip(neutral_d,0.0,1.0))
    d=torch.where(
        has_evidence>0,
        d,
        torch.full_like(d,neutral_d)
    )
    return d

def target_budget_from_pi(pi_tensor):
    if _cfg.BUDGET_MODE=="fixed_gate":
        return torch.full(
            (pi_tensor.size(0),),
            _cfg.FIXED_TARGET_ACTIVE_RATIO,
            dtype=pi_tensor.dtype,
            device=pi_tensor.device
        )

    d=pi_difficulty(pi_tensor)
    budget=_cfg.BUDGET_MIN+(_cfg.BUDGET_MAX-_cfg.BUDGET_MIN)*d
    return budget.clamp(_cfg.BUDGET_MIN,_cfg.BUDGET_MAX)

def module_flops(seq_len,h,inter):
    # Transformer module approximation used consistently in train/eval.
    attn=4.0*seq_len*h*h+2.0*seq_len*seq_len*h
    ffn=2.0*seq_len*h*inter
    return attn,ffn

def module_flops_tensor(attention_mask,h,inter):
    """
    Per-sample transformer module cost in FLOAT32.

    IMPORTANT:
    FLOPs values are ~1e7-1e8 for BERT-Mini sequences and overflow FP16.
    Never compute these terms in autocast/float16.
    """
    s=attention_mask.float().sum(dim=1)
    h=float(h)
    inter=float(inter)

    attn=4.0*s*h*h+2.0*s*s*h
    ffn=2.0*s*h*inter

    return attn.float(),ffn.float()

def soft_flops_ratio(probs,attention_mask,model):
    """
    Differentiable FLOPs ratio in FLOAT32.

    probs may be FP16 because the router forward runs under autocast.
    Convert only this budget-computation path to FP32 so gradients still
    flow back through probs without FP16 overflow.
    """
    p=probs.float()

    attn_cost,ffn_cost=module_flops_tensor(
        attention_mask.to(p.device),
        model.hidden_size,
        model.intermediate_size
    )

    active=(
        p[:,:,0]*attn_cost[:,None]
    ).sum(dim=1)+(
        p[:,:,1]*ffn_cost[:,None]
    ).sum(dim=1)

    full=float(model.num_layers)*(attn_cost+ffn_cost)
    ratio=active/full.clamp_min(1e-12)

    return ratio.float()

def hard_flops_ratio(hard,attention_mask,model):
    return soft_flops_ratio(hard.float(),attention_mask,model)

def budget_observed_ratio(route_tensor,attention_mask,model):
    if _cfg.BUDGET_MODE=="pi_adaptive_flops":
        return soft_flops_ratio(route_tensor,attention_mask,model)
    return route_tensor.float().mean(dim=(1,2))

def _safe_corr(x,y):
    x=np.asarray(x,dtype=float)
    y=np.asarray(y,dtype=float)
    if len(x)<2 or np.std(x)<1e-12 or np.std(y)<1e-12:
        return np.nan
    return float(np.corrcoef(x,y)[0,1])
