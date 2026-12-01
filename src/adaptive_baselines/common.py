"""Adaptive Baselines: common. Refactored from the supplied notebooks."""

from .config import F, accuracy_score, compute_class_weight, confusion_matrix, nn, np, pd, precision_recall_fscore_support, torch
from . import config as _cfg

# ============================================================
# 4. METRICS + FLOPs + COMMON BENCHMARK HELPERS
# ============================================================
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
        "macro_f1":float(np.mean(f1c)),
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

def make_criterion(train_y):
    classes=np.arange(_cfg.NUM_CLASSES)
    weights=compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=np.asarray(train_y,dtype=np.int64),
    )
    return nn.CrossEntropyLoss(
        weight=torch.tensor(weights,dtype=torch.float32,device=_cfg.DEVICE)
    )

def dense_layer_flops(n,h,dff):
    # Same approximation used in PI-Light work:
    # Attention = 4*n*h^2 + 2*n^2*h
    # FFN       = 2*n*h*dff
    n=float(n)
    return 4*n*h*h + 2*n*n*h + 2*n*h*dff

def dense_transformer_flops(n,h,dff,layers):
    return layers*dense_layer_flops(n,h,dff)

def adtp_flops_ratio(orig_n,kept_n,h,dff,layers):
    den=dense_transformer_flops(orig_n,h,dff,layers)
    num=dense_transformer_flops(kept_n,h,dff,layers)
    return float(num/max(den,1e-12))

def skip_layer_flops(n,k_attn,k_ffn,h,dff):
    # Hard sparse SkipGPT-style inference:
    # attention: K/V for all valid tokens + Q/output for selected queries
    #            + selected-query attention matmuls
    if k_attn<=0:
        attn=0.0
    else:
        attn=2*n*h*h + 2*k_attn*h*h + 2*k_attn*n*h
    ffn=2*k_ffn*h*dff
    return float(attn+ffn)

def summary_wide(raw_df):
    numeric=[c for c in raw_df.columns if pd.api.types.is_numeric_dtype(raw_df[c]) and c!="seed"]
    row={
        "method":raw_df["method"].iloc[0],
        "dataset":raw_df["dataset"].iloc[0],
    }
    for c in numeric:
        row[c+"_mean"]=raw_df[c].mean()
        row[c+"_std"]=raw_df[c].std()
    return pd.DataFrame([row])

def save_predictions_and_cm(output_dir,prefix,seed,y_true,y_pred,probs):
    pred_df=_cfg.split["test"]["df"].copy().reset_index(drop=True)
    pred_df["y_true"]=y_true
    pred_df["y_pred"]=y_pred
    pred_df["true_label"]=[_cfg.CLASS_NAMES[int(x)] for x in y_true]
    pred_df["pred_label"]=[_cfg.CLASS_NAMES[int(x)] for x in y_pred]
    pred_df["prob_negative"]=probs[:,0]
    pred_df["prob_neutral"]=probs[:,1]
    pred_df["prob_positive"]=probs[:,2]
    pred_df.to_csv(output_dir/f"{prefix}_seed{seed}_test_predictions.csv",index=False)

    cm=confusion_matrix(y_true,y_pred,labels=np.arange(_cfg.NUM_CLASSES))
    pd.DataFrame(
        cm,
        index=[f"true_{x}" for x in _cfg.CLASS_NAMES],
        columns=[f"pred_{x}" for x in _cfg.CLASS_NAMES],
    ).to_csv(output_dir/f"{prefix}_seed{seed}_confusion_matrix.csv")

def kd_loss(student_logits,teacher_logits,T=2.0):
    return F.kl_div(
        F.log_softmax(student_logits/T,dim=-1),
        F.softmax(teacher_logits/T,dim=-1),
        reduction="batchmean",
    )*(T*T)
