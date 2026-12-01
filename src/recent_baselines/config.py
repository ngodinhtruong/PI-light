"""Recent Baselines: config. Refactored from the supplied notebooks."""


# ============================================================
# 1. Imports + benchmark configuration
# ============================================================
import os, gc, glob, random, time, zipfile, urllib.request, ast, sys, subprocess, traceback, json, math, shutil
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime

os.environ["TOKENIZERS_PARALLELISM"]="false"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.cluster import KMeans
from transformers import AutoTokenizer, BertConfig, BertModel, get_linear_schedule_with_warmup
from src.common.reporting import display

# -------------------------
# CHOOSE METHODS + DATASETS
# -------------------------
# Recommended: run ONE external method at a time across all datasets.
# Example: METHOD_KEYS=["ceebert_adapted"]
METHOD_KEYS=["ceebert_adapted",
             "apt_style_adapted",
             "ig_pruning_adapted",
             "pickybpe_adapted"
            ]

# You can use: ds100, fiqa2018, twitterfin, sentfin
DATASET_KEYS=[
                "ds100",
              "fiqa2018",
              "twitterfin",
                "sentfin"
             ]

METHOD_NAMES={
    "full_bert_mini":"Full BERT-Mini",
    "ceebert_adapted":"CeeBERT adapted to BERT-Mini",
    "apt_style_adapted":"APT-style structured pruning (adapted)",
    "ig_pruning_adapted":"IG-Pruning-style input-guided layer masks (adapted)",
    "pickybpe_adapted":"PickyBPE tokenizer + BERT-Mini (adapted)",
}

DATASET_NAMES={
    "ds100":"Financial PhraseBank DS100",
    "fiqa2018":"FiQA 2018",
    "twitterfin":"Twitter Financial News Sentiment",
    "sentfin":"SEntFiN 1.0",
}

unknown_m=[k for k in METHOD_KEYS if k not in METHOD_NAMES]
unknown_d=[k for k in DATASET_KEYS if k not in DATASET_NAMES]
if unknown_m: raise ValueError(f"Unknown METHOD_KEYS: {unknown_m}")
if unknown_d: raise ValueError(f"Unknown DATASET_KEYS: {unknown_d}")
if not METHOD_KEYS or not DATASET_KEYS: raise ValueError("METHOD_KEYS/DATASET_KEYS must not be empty")

CONTINUE_ON_ERROR=True
FORCE_RETRAIN=False
INSTALL_EXTERNAL_REPOS=True

SEED=42
SEEDS=[42,123,2026]
TEXT_COL="text"
LABEL_COL="label_id"
CLASS_NAMES=["negative","neutral","positive"]
LABEL_MAP={x:i for i,x in enumerate(CLASS_NAMES)}
NUM_CLASSES=3

MODEL_NAME="prajjwal1/bert-mini"
TOKENIZER_NAME="bert-base-uncased"
MAX_LEN=160
BATCH_SIZE=128
NUM_WORKERS=0
MAX_EPOCHS=50
EARLY_STOPPING_PATIENCE=15
BACKBONE_LR=3e-5
HEAD_LR=3e-4
WEIGHT_DECAY=.01
LATENCY_SAMPLES=100
TRAIN_RATIO,VAL_RATIO,TEST_RATIO=.90,.05,.05
SCORE_NEG_THRESHOLD=-0.2
SCORE_POS_THRESHOLD=0.2

# CeeBERT adapted settings
CEE_THRESHOLDS=np.round(np.arange(0.50,0.981,0.03),2).tolist()
CEE_COST_WEIGHT=0.05  # validation selection: Macro-F1 - cost_weight*FLOPs_ratio

# APT-style adapted settings
APT_HEAD_KEEP_RATIO=0.50
APT_FFN_KEEP_RATIO=0.50
APT_POST_PRUNE_EPOCHS=12
APT_POST_PRUNE_PATIENCE=5

# IG-Pruning-style adapted settings
IG_NUM_CLUSTERS=4
IG_KEEP_COUNTS=[2,3,4]  # BERT-Mini has 4 layers
IG_COST_WEIGHT=0.05
IG_MAX_DISCOVERY_SAMPLES=600

# PickyBPE adapted settings
PICKY_VOCAB_SIZE=4000
PICKY_IOS_THRESHOLD=0.90
PICKY_REPO="https://github.com/pchizhov/picky_bpe.git"

DEVICE=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
ROOT_OUTPUT=Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs")
OUTPUT_ROOT=ROOT_OUTPUT/"recent_baselines_2024_2026_multidataset"
DATA_DIR=OUTPUT_ROOT/"data"
REPO_DIR=OUTPUT_ROOT/"repos"

DATASET_KEY=DATASET_NAME=METHOD_KEY=METHOD_NAME=None
OUTPUT_DIR=None
df=split=None

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark=True

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def safe_load(path):
    try: return torch.load(path,map_location="cpu",weights_only=True)
    except TypeError: return torch.load(path,map_location="cpu")

def params_m(model): return sum(p.numel() for p in model.parameters())/1e6

def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def now(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def append_log(msg):
    print(msg)
    if OUTPUT_DIR is not None:
        OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
        with open(OUTPUT_DIR/"run.log","a",encoding="utf-8") as f:
            f.write(f"[{now()}] {msg}\n")

def clone_repo(url,dst):
    dst=Path(dst)
    if dst.exists(): return dst
    if not INSTALL_EXTERNAL_REPOS: raise RuntimeError(f"Repository missing and INSTALL_EXTERNAL_REPOS=False: {dst}")
    subprocess.check_call(["git","clone","--depth","1",url,str(dst)])
    return dst
from src.common.data import load_financial_dataset
ORIG_TOKENIZER = ORIGINAL_VOCAB_SIZE = FULL_REF_PARAMS_M = None
