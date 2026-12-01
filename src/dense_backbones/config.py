"""Dense Backbones: config. Refactored from the supplied notebooks."""


# Uncomment if required by your runtime, then restart the kernel:
# %pip install -q transformers datasets scikit-learn pandas huggingface_hub

import os, re, gc, glob, random, time, zipfile, urllib.request, ast, sys, subprocess, traceback, json, hashlib, math
from pathlib import Path
import inspect
from functools import lru_cache
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from transformers import AutoTokenizer, BertConfig, BertModel, get_linear_schedule_with_warmup
from src.common.reporting import display

# ====================== EXACT COMMON PI-LIGHT SETTINGS ======================
SEED=42; SEEDS=[42,123,2026]
DATASET_KEYS=['ds100','fiqa2018','twitterfin']
DATASET_NAMES={'ds100':'Financial PhraseBank DS100','fiqa2018':'FiQA 2018','twitterfin':'Twitter Financial News Sentiment'}
from src.common.backbones import BACKBONES
BACKBONE_KEYS=list(BACKBONES)
BATCH_PROTOCOL='effective128'  # 'effective128' OR 'per_backbone'; must match original PI-Light run!
EFFECTIVE_BATCH_SIZE=128
TRAINING_STAGES=2  # 1 = canonical Dense BERT only; 2 = also train dense continuation for training-budget parity
TEXT_COL='text'; LABEL_COL='label_id'
CLASS_NAMES=['negative','neutral','positive']; LABEL_MAP={x:i for i,x in enumerate(CLASS_NAMES)}; NUM_CLASSES=3
TRAIN_RATIO,VAL_RATIO,TEST_RATIO=.90,.05,.05
SCORE_NEG_THRESHOLD=-.2; SCORE_POS_THRESHOLD=.2
MAX_LEN=160; NUM_WORKERS=0; MAX_EPOCHS=50; EARLY_STOPPING_PATIENCE=15
BACKBONE_LR=3e-5; HEAD_LR=3e-4; WEIGHT_DECAY=.01
LATENCY_SAMPLES=100
FORCE_RETRAIN=False; KEEP_CHECKPOINTS=False; CONTINUE_ON_ERROR=True
AMP_ENABLED=True  # match source: CUDA autocast fp16 + GradScaler
DEVICE=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
ROOT_OUTPUT=Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('./outputs')
OUTPUT_ROOT=ROOT_OUTPUT/'pi_light_v31_original_dense_5backbone_3dataset'
DATA_DIR=OUTPUT_ROOT/'data'
RAW_CSV=OUTPUT_ROOT/'original_dense_test_raw.csv'; SUMMARY_CSV=OUTPUT_ROOT/'original_dense_test_summary.csv'
STATUS_CSV=OUTPUT_ROOT/'run_status.csv'; MANIFEST_JSON=OUTPUT_ROOT/'experiment_manifest.json'
MODEL_NAME=None; TOKENIZER_NAME=None; BACKBONE_KEY=None; DATASET_KEY=None; DATASET_NAME=None
BATCH_SIZE=None; GRAD_ACCUM_STEPS=None; OUTPUT_DIR=None; df=None; split=None; tokenizer=None
assert BATCH_PROTOCOL in ('effective128','per_backbone')
assert TRAINING_STAGES in (1,2)
assert set(DATASET_KEYS).issubset(set(DATASET_NAMES))
assert set(BACKBONE_KEYS).issubset(set(BACKBONES))
if torch.cuda.is_available(): torch.backends.cudnn.benchmark=True  # same as original method

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def safe_load(path):
    try: return torch.load(path,map_location='cpu',weights_only=True)
    except TypeError: return torch.load(path,map_location='cpu')

def params_m(model): return sum(p.numel() for p in model.parameters())/1e6

def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def write_csv_atomic(df,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_suffix('.tmp')
    df.to_csv(temp,index=False); os.replace(temp,path)

def upsert_csv(path,row,key_columns):
    old=pd.read_csv(path) if Path(path).exists() else pd.DataFrame()
    if not old.empty:
        same=np.ones(len(old),dtype=bool)
        for col in key_columns: same &= old[col].astype(str).eq(str(row[col])).to_numpy()
        old=old.loc[~same]
    write_csv_atomic(pd.concat([old,pd.DataFrame([row])],ignore_index=True),path)
from src.common.data import load_financial_dataset
