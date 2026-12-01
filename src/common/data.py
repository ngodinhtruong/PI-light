"""Financial datasets and fixed split protocol, consolidated from the four notebooks."""
import ast
import glob
import hashlib
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit

SEED = 42
TEXT_COL = "text"
LABEL_COL = "label_id"
CLASS_NAMES = ["negative", "neutral", "positive"]
LABEL_MAP = {x:i for i,x in enumerate(CLASS_NAMES)}
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = .90, .05, .05
SCORE_NEG_THRESHOLD, SCORE_POS_THRESHOLD = -.2, .2

# Mục 2 – Dataset loaders
# DS100 / FiQA 2018 / Twitter Financial News / SEntFiN

def _load_hf(name):
    from datasets import load_dataset
    return load_dataset(name)

def _download(url,path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        print("Downloading:",url)
        urllib.request.urlretrieve(url,path)
    return path

def _first_local(patterns):
    found=[]
    for pattern in patterns:
        found.extend(glob.glob(pattern,recursive=True))
    found=[x for x in found if os.path.isfile(x)]
    return Path(sorted(set(found))[0]) if found else None

def _normalize_frame(frame):
    frame=frame.copy()
    frame[TEXT_COL]=frame[TEXT_COL].fillna("").astype(str).str.strip()
    frame["label_name"]=frame["label_name"].astype(str).str.lower().str.strip()
    frame=frame[frame["label_name"].isin(LABEL_MAP)].copy()
    frame[LABEL_COL]=frame["label_name"].map(LABEL_MAP).astype(int)
    frame=frame[frame[TEXT_COL].ne("")].reset_index(drop=True)
    return frame

def _pack_frame(part):
    part=part.reset_index(drop=True)
    return {
        "df":part,
        "text":part[TEXT_COL].to_numpy(dtype=str),
        "y":part[LABEL_COL].to_numpy(dtype=np.int64)
    }

def _target_text(text,target):
    text="" if text is None else str(text).strip()
    target="" if target is None else str(target).strip()
    if target and target.lower() not in {"nan","none"}:
        return f"Target: {target}. Text: {text}"
    return text

def _score_to_label(score):
    score=float(score)
    if score<SCORE_NEG_THRESHOLD:
        return "negative"
    if score>SCORE_POS_THRESHOLD:
        return "positive"
    return "neutral"

def load_ds100(data_dir):
    zip_url=(
        "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/"
        "FinancialPhraseBank-v1.0.zip"
    )
    zip_path=data_dir/"FinancialPhraseBank-v1.0.zip"
    extract_dir=data_dir/"financial_phrasebank"

    candidates=[]
    for pattern in [
        str(data_dir / "**" / "Sentences_AllAgree.txt"),
        str(data_dir / "**" / "*allagree*.txt"),
        "/kaggle/input/**/Sentences_AllAgree.txt",
        "/kaggle/input/**/*allagree*.txt",
    ]:
        candidates.extend(glob.glob(pattern,recursive=True))

    if extract_dir.exists():
        candidates.extend(
            x for x in glob.glob(str(extract_dir/"**"/"*.txt"),recursive=True)
            if "allagree" in os.path.basename(x).lower()
        )

    candidates=sorted({
        str(Path(x)) for x in candidates
        if os.path.isfile(x) and "allagree" in os.path.basename(x).lower()
    })

    if candidates:
        local=Path(candidates[0])
    else:
        _download(zip_url,zip_path)
        extract_dir.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(zip_path,"r") as z:
            z.extractall(extract_dir)
        candidates=sorted(
            Path(x) for x in glob.glob(str(extract_dir/"**"/"*.txt"),recursive=True)
            if "allagree" in os.path.basename(x).lower()
        )
        if not candidates:
            raise FileNotFoundError("Không tìm thấy Sentences_AllAgree.txt")
        local=candidates[0]

    rows=[]
    with open(local,"r",encoding="ISO-8859-1") as f:
        for line in f:
            line=line.strip()
            if not line or "@" not in line:
                continue
            sentence,label=line.rsplit("@",1)
            sentence,label=sentence.strip(),label.strip().lower()
            if sentence and label in LABEL_MAP:
                rows.append({"text":sentence,"label_name":label})

    if not rows:
        raise RuntimeError(f"DS100 parse ra 0 sample: {local}")

    frame=_normalize_frame(pd.DataFrame(rows))
    indices=np.arange(len(frame))
    labels=frame[LABEL_COL].to_numpy()
    val_fraction=VAL_RATIO/(TRAIN_RATIO+VAL_RATIO)

    train_val_idx,test_idx=train_test_split(
        indices,test_size=TEST_RATIO,random_state=SEED,stratify=labels
    )
    train_idx,val_idx=train_test_split(
        train_val_idx,test_size=val_fraction,random_state=SEED,
        stratify=labels[train_val_idx]
    )

    split_local={
        "train":_pack_frame(frame.iloc[train_idx]),
        "val":_pack_frame(frame.iloc[val_idx]),
        "test":_pack_frame(frame.iloc[test_idx]),
    }
    print("Using DS100:",local)
    frame.attrs["data_source"] = str(local)
    return frame,split_local

def load_fiqa2018(data_dir):
    # Public mirrors first; original TheFinAI is sometimes gated.
    sources=[
        "vikrantburman/fiqa-sentiment-classification",
        "ArtGarfunkel/fiqa-sentiment-classification",
        "TheFinAI/fiqa-sentiment-classification",
    ]
    ds=None
    errors=[]
    for source in sources:
        try:
            print("Trying FiQA:",source)
            ds=_load_hf(source)
            print("Loaded FiQA:",source)
            break
        except Exception as e:
            errors.append(f"{source}: {type(e).__name__}: {e}")
            print("Failed:",source,type(e).__name__)
    if ds is None:
        raise RuntimeError("Không load được FiQA:\n"+"\n".join(errors))

    alias={"train":"train","valid":"val","validation":"val","test":"test"}
    parts={}
    for source_name,hf_part in ds.items():
        mapped=alias.get(str(source_name).lower())
        if mapped is None:
            continue
        pdf=hf_part.to_pandas()
        required={"sentence","score"}
        if not required.issubset(pdf.columns):
            raise ValueError(f"FiQA columns không đúng: {list(pdf.columns)}")

        rows=[]
        for _,row in pdf.iterrows():
            raw_text=str(row["sentence"]).strip()
            target=str(row.get("target","")).strip()
            score=float(row["score"])
            rows.append({
                "text":_target_text(raw_text,target),
                "raw_text":raw_text,
                "target":target,
                "sentiment_score":score,
                "label_name":_score_to_label(score),
            })
        parts[mapped]=_normalize_frame(pd.DataFrame(rows))

    missing={"train","val","test"}-set(parts)
    if missing:
        raise RuntimeError(f"FiQA thiếu split: {missing}")

    split_local={k:_pack_frame(parts[k]) for k in ["train","val","test"]}
    frame=pd.concat([
        parts["train"].assign(split="train"),
        parts["val"].assign(split="val"),
        parts["test"].assign(split="test")
    ],ignore_index=True)
    frame.attrs["data_source"] = source
    return frame,split_local

def load_twitterfin(data_dir):
    ds=_load_hf("zeroshot/twitter-financial-news-sentiment")
    raw_to_name={0:"negative",1:"positive",2:"neutral"}

    def norm(part):
        pdf=part.to_pandas().copy()
        if "text" not in pdf.columns or "label" not in pdf.columns:
            raise ValueError(f"TwitterFin columns không đúng: {list(pdf.columns)}")
        out=pd.DataFrame({
            "text":pdf["text"].fillna("").astype(str).str.strip(),
            "raw_label":pdf["label"].astype(int),
        })
        out["label_name"]=out["raw_label"].map(raw_to_name)
        return _normalize_frame(out)

    if "train" not in ds or "validation" not in ds:
        raise RuntimeError(f"TwitterFin cần train + validation, hiện có {list(ds.keys())}")

    train_pool=norm(ds["train"])
    test_df=norm(ds["validation"])

    train_idx,val_idx=train_test_split(
        np.arange(len(train_pool)),test_size=.10,random_state=SEED,
        stratify=train_pool[LABEL_COL].to_numpy()
    )
    train_df=train_pool.iloc[train_idx].reset_index(drop=True)
    val_df=train_pool.iloc[val_idx].reset_index(drop=True)

    split_local={
        "train":_pack_frame(train_df),
        "val":_pack_frame(val_df),
        "test":_pack_frame(test_df),
    }
    frame=pd.concat([
        train_df.assign(split="train"),
        val_df.assign(split="val"),
        test_df.assign(split="test")
    ],ignore_index=True)
    frame.attrs["data_source"] = "zeroshot/twitter-financial-news-sentiment"
    return frame,split_local

def load_sentfin(data_dir):
    local=_first_local([
        "/kaggle/input/**/SEntFiN.csv",
        "/kaggle/input/**/*sentfin*.csv",
        str(data_dir/"SEntFiN.csv"),
    ])
    if local is None:
        local=_download(
            "https://raw.githubusercontent.com/pyRis/SEntFiN/main/SEntFiN.csv",
            data_dir/"SEntFiN.csv"
        )

    raw=pd.read_csv(local)
    title_col=next((c for c in ["Title","title","headline","Headline"] if c in raw.columns),None)
    decision_col=next((c for c in ["Decisions","decisions","sentiment","Sentiment"] if c in raw.columns),None)
    id_col=next((c for c in ["S No.","S No","id","ID"] if c in raw.columns),None)

    if title_col is None or decision_col is None:
        raise ValueError(f"SEntFiN columns không nhận ra: {list(raw.columns)}")

    rows=[]
    for ridx,row in raw.iterrows():
        title=str(row[title_col]).strip()
        group_id=row[id_col] if id_col is not None else ridx
        try:
            decisions=ast.literal_eval(str(row[decision_col]))
        except Exception:
            continue
        if not isinstance(decisions,dict):
            continue

        for target,sentiment in decisions.items():
            sentiment=str(sentiment).strip().lower()
            if sentiment not in LABEL_MAP:
                continue
            rows.append({
                "text":_target_text(title,target),
                "raw_text":title,
                "target":str(target),
                "label_name":sentiment,
                "group_id":str(group_id),
            })

    frame=_normalize_frame(pd.DataFrame(rows))
    indices=np.arange(len(frame))
    groups=frame["group_id"].astype(str).to_numpy()

    gss1=GroupShuffleSplit(n_splits=1,test_size=TEST_RATIO,random_state=SEED)
    train_val_pos,test_pos=next(gss1.split(indices,groups=groups))
    train_val_idx=indices[train_val_pos]
    test_idx=indices[test_pos]

    val_ratio=VAL_RATIO/(TRAIN_RATIO+VAL_RATIO)
    gss2=GroupShuffleSplit(n_splits=1,test_size=val_ratio,random_state=SEED)
    train_pos,val_pos=next(
        gss2.split(train_val_idx,groups=groups[train_val_idx])
    )
    train_idx=train_val_idx[train_pos]
    val_idx=train_val_idx[val_pos]

    split_local={
        "train":_pack_frame(frame.iloc[train_idx]),
        "val":_pack_frame(frame.iloc[val_idx]),
        "test":_pack_frame(frame.iloc[test_idx]),
    }
    print("Using SEntFiN:",local)
    frame.attrs["data_source"] = str(local)
    return frame,split_local

DATASET_LOADERS={
    "ds100":load_ds100,
    "fiqa2018":load_fiqa2018,
    "twitterfin":load_twitterfin,
    "sentfin":load_sentfin,
}

def load_financial_dataset(dataset_key, data_dir, audit_dir=None):
    """Load one source using the original split rules; optionally record source and split hashes."""
    data_dir = Path(data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    frame, split = DATASET_LOADERS[dataset_key](data_dir)
    if audit_dir is not None:
        audit = {"dataset": dataset_key, "source": frame.attrs.get("data_source"), "split_seed": SEED, "splits": {}}
        for key, part in split.items():
            digest = hashlib.sha256()
            for text, label in zip(part["text"], part["y"]):
                digest.update((json.dumps([str(text), int(label)], ensure_ascii=False) + "\n").encode("utf-8"))
            audit["splits"][key] = {"n": len(part["y"]), "class_counts": np.bincount(part["y"], minlength=3).tolist(), "sha256_text_label_order": digest.hexdigest()}
        dest = Path(audit_dir) / "data_manifest.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and json.loads(dest.read_text(encoding="utf-8"))["splits"] != audit["splits"]:
            raise RuntimeError(f"Dataset split changed at {dest}; use a new results directory.")
        dest.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return frame, split
