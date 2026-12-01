"""Recent Baselines: common. Refactored from the supplied notebooks."""

from .config import AutoTokenizer, DataLoader, Dataset, accuracy_score, compute_class_weight, confusion_matrix, nn, np, pd, precision_recall_fscore_support, time, torch
from . import config as _cfg

class EncodedDataset(Dataset):
    def __init__(self,ids,masks,labels,token_type_ids=None):
        self.ids=ids; self.masks=masks; self.y=np.asarray(labels,dtype=np.int64); self.tt=token_type_ids
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        out={"input_ids":self.ids[i],"attention_mask":self.masks[i],"label":int(self.y[i])}
        if self.tt is not None: out["token_type_ids"]=self.tt[i]
        return out

class PadCollator:
    def __init__(self,pad_id=0,tokenizer=None): self.pad_id=pad_id; self.tokenizer=tokenizer
    def __call__(self,batch):
        if self.tokenizer is not None:
            toks=[]
            for x in batch:
                d={"input_ids":x["input_ids"],"attention_mask":x["attention_mask"]}
                if "token_type_ids" in x: d["token_type_ids"]=x["token_type_ids"]
                toks.append(d)
            padded=self.tokenizer.pad(toks,padding=True,return_tensors="pt")
        else:
            maxn=max(len(x["input_ids"]) for x in batch)
            ids=[]; masks=[]
            for x in batch:
                n=len(x["input_ids"]); pad=maxn-n
                ids.append(list(x["input_ids"])+[self.pad_id]*pad)
                masks.append(list(x["attention_mask"])+[0]*pad)
            padded={"input_ids":torch.tensor(ids,dtype=torch.long),"attention_mask":torch.tensor(masks,dtype=torch.long)}
        padded["labels"]=torch.tensor([x["label"] for x in batch],dtype=torch.long)
        return padded

def encode_original(texts):
    enc=_cfg.ORIG_TOKENIZER(list(map(str,texts)),truncation=True,max_length=_cfg.MAX_LEN,padding=False)
    return enc["input_ids"],enc["attention_mask"],enc.get("token_type_ids")

def make_original_loader(texts,labels,batch_size,shuffle):
    ids,masks,tt=encode_original(texts)
    return DataLoader(EncodedDataset(ids,masks,labels,tt),batch_size=batch_size,shuffle=shuffle,
                      num_workers=_cfg.NUM_WORKERS,pin_memory=False,collate_fn=PadCollator(tokenizer=_cfg.ORIG_TOKENIZER))

def make_original_loaders():
    return {
        "train":make_original_loader(_cfg.split["train"]["text"],_cfg.split["train"]["y"],_cfg.BATCH_SIZE,True),
        "val":make_original_loader(_cfg.split["val"]["text"],_cfg.split["val"]["y"],1,False),
        "test":make_original_loader(_cfg.split["test"]["text"],_cfg.split["test"]["y"],1,False),
        "latency":make_original_loader(_cfg.split["test"]["text"],_cfg.split["test"]["y"],1,False),
    }

def batch_inputs(batch):
    out={"input_ids":batch["input_ids"].to(_cfg.DEVICE),"attention_mask":batch["attention_mask"].to(_cfg.DEVICE)}
    if "token_type_ids" in batch: out["token_type_ids"]=batch["token_type_ids"].to(_cfg.DEVICE)
    return out

def metric_dict(y,pred):
    y=np.asarray(y); pred=np.asarray(pred)
    precision,recall,f1c,_=precision_recall_fscore_support(y,pred,labels=np.arange(_cfg.NUM_CLASSES),zero_division=0)
    return {
        "accuracy":float(accuracy_score(y,pred)),
        "macro_precision":float(np.mean(precision)),"macro_recall":float(np.mean(recall)),"macro_f1":float(np.mean(f1c)),
        "precision_neg":float(precision[0]),"precision_neu":float(precision[1]),"precision_pos":float(precision[2]),
        "recall_neg":float(recall[0]),"recall_neu":float(recall[1]),"recall_pos":float(recall[2]),
        "f1_neg":float(f1c[0]),"f1_neu":float(f1c[1]),"f1_pos":float(f1c[2]),
    }

def make_criterion(train_y):
    w=compute_class_weight(class_weight="balanced",classes=np.arange(_cfg.NUM_CLASSES),y=np.asarray(train_y,dtype=np.int64))
    return nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32,device=_cfg.DEVICE))

def module_flops(seq_len,h,inter,attn_hidden=None):
    ah=h if attn_hidden is None else attn_hidden
    attn=3.0*seq_len*h*ah + seq_len*ah*h + 2.0*seq_len*seq_len*ah
    ffn=2.0*seq_len*h*inter
    return float(attn),float(ffn)

def full_transformer_flops(seq_len,config):
    a,f=module_flops(seq_len,int(config.hidden_size),int(config.intermediate_size))
    return int(config.num_hidden_layers)*(a+f)

def original_lengths(texts):
    enc=_cfg.ORIG_TOKENIZER(list(map(str,texts)),add_special_tokens=True,truncation=True,max_length=_cfg.MAX_LEN,padding=False)["input_ids"]
    return np.asarray([len(x) for x in enc],dtype=np.int64)

def tokenizer_stats_original(texts):
    raw=_cfg.ORIG_TOKENIZER(list(map(str,texts)),add_special_tokens=False,truncation=False)["input_ids"]
    n=sum(map(len,raw)); unk=sum(sum(int(t==_cfg.ORIG_TOKENIZER.unk_token_id) for t in row) for row in raw)
    return {"unk_pct":100*unk/max(n,1),"length_ratio":1.0,"over_max_compact_pct":100*float(np.mean([len(x)+2>_cfg.MAX_LEN for x in raw]))}

def save_predictions(base_df,y_true,y_pred,probs,path,extra=None):
    p=base_df.copy().reset_index(drop=True)
    p["y_true"]=y_true; p["y_pred"]=y_pred
    p["true_label"]=[_cfg.CLASS_NAMES[int(x)] for x in y_true]; p["pred_label"]=[_cfg.CLASS_NAMES[int(x)] for x in y_pred]
    p["prob_negative"]=probs[:,0]; p["prob_neutral"]=probs[:,1]; p["prob_positive"]=probs[:,2]
    if extra:
        for k,v in extra.items(): p[k]=v
    p.to_csv(path,index=False)

def save_confusion(y_true,y_pred,path):
    cm=confusion_matrix(y_true,y_pred,labels=np.arange(_cfg.NUM_CLASSES))
    pd.DataFrame(cm,index=[f"true_{x}" for x in _cfg.CLASS_NAMES],columns=[f"pred_{x}" for x in _cfg.CLASS_NAMES]).to_csv(path)

def summary_wide(raw):
    numeric=[c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c]) and c!="seed"]
    row={"method":raw["method"].iloc[0],"dataset":raw["dataset"].iloc[0],"dataset_name":raw["dataset_name"].iloc[0]}
    for c in numeric:
        row[c+"_mean"]=raw[c].mean(); row[c+"_std"]=raw[c].std()
    return pd.DataFrame([row])

@torch.no_grad()
def benchmark_callable(fn,loader,max_samples=_cfg.LATENCY_SAMPLES):
    if _cfg.DEVICE.type!="cuda": return np.nan,np.nan
    batches=[]
    for b in loader:
        batches.append(b)
        if len(batches)>=max_samples: break
    if not batches: return np.nan,np.nan
    for b in batches[:10]: fn(b)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0=time.perf_counter()
    for b in batches: fn(b)
    torch.cuda.synchronize()
    return float((time.perf_counter()-t0)*1000/len(batches)),float(torch.cuda.max_memory_allocated()/1024**2)
def initialize_tokenizer():
    pass  # runtime state is held in config
    _cfg.ORIG_TOKENIZER=AutoTokenizer.from_pretrained(_cfg.TOKENIZER_NAME,use_fast=True)
    _cfg.ORIGINAL_VOCAB_SIZE=len(_cfg.ORIG_TOKENIZER)
