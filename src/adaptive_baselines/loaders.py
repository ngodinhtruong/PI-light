"""Adaptive Baselines: loaders. Refactored from the supplied notebooks."""

from .config import AutoTokenizer, DataLoader, Dataset, np, torch
from . import config as _cfg

class TextDataset(Dataset):
    def __init__(self,texts,labels,tokenizer,max_len=_cfg.MAX_LEN):
        enc=tokenizer(
            list(map(str,texts)),
            truncation=True,
            max_length=max_len,
            padding=False,
        )
        self.ids=enc["input_ids"]
        self.mask=enc["attention_mask"]
        self.tt=enc.get("token_type_ids")
        self.y=np.asarray(labels,dtype=np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self,i):
        x={
            "input_ids":self.ids[i],
            "attention_mask":self.mask[i],
            "label":int(self.y[i]),
            "sample_idx":int(i),
        }
        if self.tt is not None:
            x["token_type_ids"]=self.tt[i]
        return x

class DynamicCollator:
    def __init__(self,tokenizer):
        self.tokenizer=tokenizer

    def __call__(self,batch):
        toks=[]
        for x in batch:
            d={"input_ids":x["input_ids"],"attention_mask":x["attention_mask"]}
            if "token_type_ids" in x:
                d["token_type_ids"]=x["token_type_ids"]
            toks.append(d)

        padded=self.tokenizer.pad(toks,padding=True,return_tensors="pt")
        padded["labels"]=torch.tensor([x["label"] for x in batch],dtype=torch.long)
        padded["sample_idx"]=torch.tensor([x["sample_idx"] for x in batch],dtype=torch.long)
        return padded

def make_loader(texts,labels,batch_size,shuffle):
    ds=TextDataset(texts,labels,_cfg.tokenizer)
    return DataLoader(
        ds,batch_size=batch_size,shuffle=shuffle,
        num_workers=_cfg.NUM_WORKERS,pin_memory=False,
        collate_fn=DynamicCollator(_cfg.tokenizer),
    )

def make_loaders(train_batch_size=_cfg.BATCH_SIZE):
    return {
        "train":make_loader(_cfg.split["train"]["text"],_cfg.split["train"]["y"],train_batch_size,True),
        "train_noshuffle":make_loader(_cfg.split["train"]["text"],_cfg.split["train"]["y"],_cfg.ADTP_IG_BATCH_SIZE,False),
        "val":make_loader(_cfg.split["val"]["text"],_cfg.split["val"]["y"],_cfg.EVAL_BATCH_SIZE,False),
        "test":make_loader(_cfg.split["test"]["text"],_cfg.split["test"]["y"],_cfg.EVAL_BATCH_SIZE,False),
        "latency":make_loader(_cfg.split["test"]["text"],_cfg.split["test"]["y"],1,False),
    }

def batch_inputs(batch):
    out={
        "input_ids":batch["input_ids"].to(_cfg.DEVICE),
        "attention_mask":batch["attention_mask"].to(_cfg.DEVICE),
    }
    if "token_type_ids" in batch:
        out["token_type_ids"]=batch["token_type_ids"].to(_cfg.DEVICE)
    return out

def tokenizer_stats(texts):
    texts=list(map(str,texts))
    enc=_cfg.tokenizer(texts,add_special_tokens=False,truncation=False)["input_ids"]
    n_tokens=sum(map(len,enc))
    n_unk=sum(sum(int(x==_cfg.tokenizer.unk_token_id) for x in row) for row in enc)
    return {
        "unk_pct":100*n_unk/max(n_tokens,1),
        "length_ratio":1.0,
        "over_max_compact_pct":float(np.mean([len(x)+2>_cfg.MAX_LEN for x in enc])*100),
    }
def initialize_tokenizer():
    pass  # runtime state is held in config
    _cfg.tokenizer=AutoTokenizer.from_pretrained(_cfg.TOKENIZER_NAME,use_fast=True)
    _cfg.ORIGINAL_VOCAB_SIZE=len(_cfg.tokenizer)

    print("Tokenizer vocab:", _cfg.ORIGINAL_VOCAB_SIZE)
