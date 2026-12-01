"""Pi Light: config. Refactored from the supplied notebooks."""


# Mục 1 – Imports + cấu hình
# Giữ hyperparameter của notebook gốc, chỉ thêm DATASET_KEYS và PI v3.1.

import os, re, gc, glob, random, time, zipfile, urllib.request, ast, sys, subprocess, traceback
from functools import lru_cache
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"]="false"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer, BertConfig, BertModel,
    BertTokenizerFast, BertTokenizer,
    get_linear_schedule_with_warmup
)
from src.common.reporting import display

# ============================================================
# CHỌN DATASET MUỐN TREO CHẠY
# Xóa/comment dataset nào không muốn chạy.
# ============================================================
DATASET_KEYS=[
    "ds100",
    "fiqa2018",
    "twitterfin",
    # "sentfin",
]

DATASET_NAMES={
    "ds100":"Financial PhraseBank DS100",
    "fiqa2018":"FiQA 2018",
    "twitterfin":"Twitter Financial News Sentiment",
    "sentfin":"SEntFiN 1.0",
}

unknown=[k for k in DATASET_KEYS if k not in DATASET_NAMES]
if unknown:
    raise ValueError(f"Dataset không hợp lệ: {unknown}")
if not DATASET_KEYS:
    raise ValueError("DATASET_KEYS đang rỗng.")

# Nếu một dataset lỗi: True = lưu lỗi rồi chạy dataset tiếp.
CONTINUE_ON_ERROR=True

# False = checkpoint đã có thì load lại; hữu ích khi Kaggle bị ngắt.
# IMPORTANT: True for the first run of this corrected notebook.
# Old adaptive checkpoints produced with FP16 FLOPs loss are invalid for comparison.
FORCE_RETRAIN=True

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
ROUTER_LR=5e-4
WEIGHT_DECAY=.01

# ============================================================
# ADAPTIVE COMPUTE BUDGET
# ============================================================
BUDGET_MODE="pi_adaptive_flops"
VALID_BUDGET_MODES={"fixed_gate","pi_adaptive_gate","pi_adaptive_flops"}
if BUDGET_MODE not in VALID_BUDGET_MODES:
    raise ValueError(f"Unknown BUDGET_MODE={BUDGET_MODE}")

# B2 compatibility / ablation
FIXED_TARGET_ACTIVE_RATIO=.50

# B3/B4 adaptive budget range
BUDGET_MIN=.25
BUDGET_MAX=.75
ZERO_PI_BUDGET=.50

# Frozen heuristic weights decided before looking at test results.
# All corresponding PI summary features are already scaled to [0,1].
DIFFICULTY_WEIGHTS={
    "uncertainty_count":.25,
    "conflict_score":.25,
    "num_categories":.15,
    "num_directions":.10,
    "num_concepts":.10,
    "num_pairs":.05,
    "low_pair_coverage":.10,
}
assert abs(sum(DIFFICULTY_WEIGHTS.values())-1.0)<1e-8

LAMBDA_BUDGET=2.0
TEMP_START=2.0
TEMP_END=.5
ROUTER_HIDDEN=64
PI_LATENT=32
HARD_THRESHOLD=.50
SELECTION_BUDGET_PENALTY=.25

VOCAB_BUDGET=4000
W_FREQ=.35
W_SALIENCY=.35
W_PI=.30

LATENCY_SAMPLES=100
TRAIN_RATIO,VAL_RATIO,TEST_RATIO=.90,.05,.05

# FiQA continuous sentiment -> 3 classes, giống loader audit trước.
SCORE_NEG_THRESHOLD=-0.2
SCORE_POS_THRESHOLD=0.2

DEVICE=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ROOT_OUTPUT=Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs")
OUTPUT_ROOT=ROOT_OUTPUT/f"pi_light_v31_{BUDGET_MODE}_multidataset"
DATA_DIR=OUTPUT_ROOT/"data"

# Các biến này được set lại cho từng dataset trong queue.
DATASET_KEY=None
DATASET_NAME=None
OUTPUT_DIR=None
df=None
split=None
pi=None
TRAIN_TOKEN_COUNTS=None

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark=True

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def safe_load(path):
    try:
        return torch.load(path,map_location="cpu",weights_only=True)
    except TypeError:
        return torch.load(path,map_location="cpu")

def params_m(model):
    return sum(p.numel() for p in model.parameters())/1e6

def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
import math
import json
from src.common.backbones import BACKBONES
from src.common.data import load_financial_dataset
BACKBONE_KEY = "bert_mini"
BATCH_PROTOCOL = "effective128"
GRAD_ACCUM_STEPS = 1
tokenizer = None
VOCAB_SIZE = ORIG_ID_TO_TOKEN = PI_TOKEN_IDS = SPECIAL_IDS = ATOMIC_IDS = FORCED_IDS = None
