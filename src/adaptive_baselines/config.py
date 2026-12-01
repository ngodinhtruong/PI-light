"""Adaptive Baselines: config. Refactored from the supplied notebooks."""


# ============================================================
# 1. IMPORTS + GLOBAL CONFIG
# ============================================================
import os, gc, glob, random, time, zipfile, urllib.request, ast, sys, subprocess, traceback
import json, math, shutil
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"]="false"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


from transformers import AutoTokenizer, BertConfig, BertModel, get_linear_schedule_with_warmup
from src.common.reporting import display

# ---------------- SELECT METHODS ----------------
METHOD_KEYS=[
    "ad_tp",
    "skipgpt",
]

# Mỗi method có list dataset riêng.
METHOD_DATASETS={
    "ad_tp":["ds100","fiqa2018","twitterfin","sentfin"],
    "skipgpt":["ds100","fiqa2018","twitterfin","sentfin"],
}

METHOD_NAMES={
    "ad_tp":"AD-TP-adapted (IG/ARP/TSP/attribution distillation)",
    "skipgpt":"SkipGPT-adapted (ST Gumbel + separate routers + LoRA)",
}

DATASET_NAMES={
    "ds100":"Financial PhraseBank DS100",
    "fiqa2018":"FiQA 2018",
    "twitterfin":"Twitter Financial News Sentiment",
    "sentfin":"SEntFiN 1.0",
}

# ---------------- REPRODUCIBILITY ----------------
SEED=42
SEEDS=[42,123,2026]
FORCE_RETRAIN=False
RESUME_TRAINING=True
CONTINUE_ON_ERROR=True

# ---------------- TASK ----------------
TEXT_COL="text"
LABEL_COL="label_id"
CLASS_NAMES=["negative","neutral","positive"]
LABEL_MAP={x:i for i,x in enumerate(CLASS_NAMES)}
NUM_CLASSES=3

MODEL_NAME="prajjwal1/bert-mini"
TOKENIZER_NAME="bert-base-uncased"
MAX_LEN=160
BATCH_SIZE=128
EVAL_BATCH_SIZE=1
NUM_WORKERS=0

MAX_EPOCHS=50
EARLY_STOPPING_PATIENCE=15
BACKBONE_LR=3e-5
HEAD_LR=3e-4
WEIGHT_DECAY=.01
LATENCY_SAMPLES=100
BENCHMARK_PRECISION="fp32"  # all training, evaluation and latency run FP32 for fairness
TRAIN_RATIO,VAL_RATIO,TEST_RATIO=.90,.05,.05

SCORE_NEG_THRESHOLD=-0.2
SCORE_POS_THRESHOLD=0.2

# ---------------- DENSE TEACHER ----------------
TEACHER_MAX_EPOCHS=MAX_EPOCHS
TEACHER_PATIENCE=EARLY_STOPPING_PATIENCE

# ---------------- AD-TP-STYLE ----------------
ADTP_RETENTION_RATIOS=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]  # Paper appendix A.3
ADTP_IG_STEPS=1                   # Paper Sec. 4.3: m=1
ADTP_IG_BATCH_SIZE=4
ADTP_TEACHER_TOPK_DIMS=32         # Reproduction choice; tune to paper appendix
ADTP_SALIENCY_HIDDEN=64
ADTP_RETAINER_LR=5e-4
ADTP_KD_ALPHA=0.80                 # Alpha: paper search range 0.6--1.0
ADTP_KD_T=2.0
ADTP_ATTR_WEIGHT=10.0             # Beta: within paper search set {1,10,50,100}
ADTP_RETAINER_WEIGHT=100.0        # Gamma: within paper search set; tune on validation
ADTP_STUDENT_IG_SAMPLES=0         # 0 = full-batch student attribution (paper fidelity)
ADTP_STUDENT_IG_EVERY=1          # 1 = every update; ADTP original uses self-attribution
ADTP_IG_CHUNK_SIZE=4              # Chunked backward: full-batch attribution without full-batch second-order graph
ADTP_CACHE_VERSION="v2_pad_perclass"

# ---------------- SKIPGPT-STYLE ----------------
SKIP_ROUTER_EPOCHS=8
SKIP_RECOVERY_EPOCHS=MAX_EPOCHS
SKIP_ROUTER_LR=2e-3
SKIP_LORA_LR=2e-4
SKIP_TARGET_SPARSITY=0.40       # Paper defines skipped fraction (not active fraction)
SKIP_SPARSITY_WEIGHT=8.0       # Paper Sec. 3.4 alpha=8
SKIP_KD_ALPHA=0.0              # No extra KD objective in original SkipGPT
SKIP_KD_T=2.0
SKIP_TEMP_START=5.0            # Paper: anneal from 5 to 1
SKIP_TEMP_END=1.0
SKIP_ENABLE_LORA_RECOVERY=True # Paper: optional, router remains frozen
SKIP_LORA_RANK=8
SKIP_LORA_ALPHA=16
SKIP_LORA_DROPOUT=0.05
SKIP_CALIBRATE_THRESHOLD=False # Paper uses two-way argmax (equivalent to p_exec >= 0.5)
SKIP_INFERENCE_THRESHOLD=0.50
SKIP_THRESHOLD_GRID=[0.50]
SKIP_CALIBRATION_ACTIVE_MAX=0.65

DEVICE=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ROOT_OUTPUT=Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs")
OUTPUT_ROOT=ROOT_OUTPUT/"recent_adaptive_baselines_paper_aligned_v2"
DATA_DIR=OUTPUT_ROOT/"data"
TEACHER_ROOT=OUTPUT_ROOT/"_dense_teachers"

DATASET_KEY=None
DATASET_NAME=None
OUTPUT_DIR=None
METHOD_KEY=None
METHOD_DIR=None
df=None
split=None
CURRENT_LOG_PATH=None

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark=True

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Transformers >= 5.11/5.12 changed/deprecated get_extended_attention_mask.
# Build the standard additive BERT mask directly so this notebook works
# across Transformers versions and avoids passing torch.device as dtype.
def make_extended_attention_mask(attention_mask, dtype):
    if not torch.is_floating_point(torch.empty((), dtype=dtype)):
        dtype=torch.float32
    ext=attention_mask[:, None, None, :].to(dtype=dtype)
    return (1.0-ext)*torch.finfo(dtype).min

def params_m(model):
    return sum(p.numel() for p in model.parameters())/1e6

def safe_torch_load(path):
    try:
        return torch.load(path,map_location="cpu",weights_only=False)
    except TypeError:
        return torch.load(path,map_location="cpu")

def log(*args):
    text=" ".join(str(x) for x in args)
    print(text)
    if CURRENT_LOG_PATH is not None:
        Path(CURRENT_LOG_PATH).parent.mkdir(parents=True,exist_ok=True)
        with open(CURRENT_LOG_PATH,"a",encoding="utf-8") as f:
            f.write(text+"\n")

def json_dump(obj,path):
    def conv(x):
        if isinstance(x,Path): return str(x)
        if isinstance(x,(np.integer,)): return int(x)
        if isinstance(x,(np.floating,)): return float(x)
        if isinstance(x,np.ndarray): return x.tolist()
        return str(x)
    with open(path,"w",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,default=conv)

def save_full_checkpoint(path,model,optimizer=None,scheduler=None,scaler=None,epoch=None,best_metric=None,extra=None):
    payload={
        "model_state":model.state_dict(),
        "epoch":epoch,
        "best_metric":best_metric,
        "extra":extra or {},
    }
    if optimizer is not None: payload["optimizer_state"]=optimizer.state_dict()
    if scheduler is not None: payload["scheduler_state"]=scheduler.state_dict()
    if scaler is not None: payload["scaler_state"]=scaler.state_dict()
    torch.save(payload,path)

def load_model_checkpoint(model,path):
    payload=safe_torch_load(path)
    state=payload["model_state"] if isinstance(payload,dict) and "model_state" in payload else payload
    model.load_state_dict(state)
    return payload if isinstance(payload,dict) else {}
from src.common.data import load_financial_dataset
tokenizer = ORIGINAL_VOCAB_SIZE = DENSE_REFERENCE_PARAMS_M = DENSE_H = DENSE_DFF = DENSE_LAYERS = None
