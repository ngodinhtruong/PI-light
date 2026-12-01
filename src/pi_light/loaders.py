"""Pi Light: loaders. Refactored from the supplied notebooks."""

from .config import DataLoader, Dataset, compute_class_weight, nn, np, torch
from . import config as _cfg

class CompareDataset(Dataset):
    def __init__(self,texts,labels,tokenizer,pi_features,max_len=_cfg.MAX_LEN):
        enc=tokenizer(list(map(str,texts)),truncation=True,max_length=max_len,padding=False)
        self.ids=enc["input_ids"]
        self.mask=enc["attention_mask"]
        self.tt=enc.get("token_type_ids")
        self.y=np.asarray(labels,dtype=np.int64)
        self.pi=np.asarray(pi_features,dtype=np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self,i):
        x={
            "input_ids":self.ids[i],
            "attention_mask":self.mask[i],
            "pi_features":self.pi[i],
            "label":int(self.y[i])
        }
        if self.tt is not None:
            x["token_type_ids"]=self.tt[i]
        return x

class CompareCollator:
    def __init__(self,tokenizer):
        self.tokenizer=tokenizer

    def __call__(self,batch):
        toks=[]
        for x in batch:
            d={"input_ids":x["input_ids"],"attention_mask":x["attention_mask"]}
            if "token_type_ids" in x:
                d["token_type_ids"]=x["token_type_ids"]
            toks.append(d)

        out=self.tokenizer.pad(
            toks,padding=True,
            pad_to_multiple_of=8 if _cfg.DEVICE.type=="cuda" else None,
            return_tensors="pt"
        )
        out["pi_features"]=torch.from_numpy(np.stack([x["pi_features"] for x in batch])).float()
        out["labels"]=torch.tensor([x["label"] for x in batch],dtype=torch.long)
        return out

def make_loader(texts,labels,tok,pi_features,batch_size=_cfg.BATCH_SIZE,shuffle=False):
    return DataLoader(
        CompareDataset(texts,labels,tok,pi_features),
        batch_size=batch_size,shuffle=shuffle,num_workers=_cfg.NUM_WORKERS,pin_memory=False,
        collate_fn=CompareCollator(tok)
    )

def make_loaders(tok=None):
    if tok is None: tok=_cfg.tokenizer
    return {
        "train":make_loader(_cfg.split["train"]["text"],_cfg.split["train"]["y"],tok,_cfg.pi["train"],_cfg.BATCH_SIZE,True),
        "val":make_loader(_cfg.split["val"]["text"],_cfg.split["val"]["y"],tok,_cfg.pi["val"],1,False),
        "test":make_loader(_cfg.split["test"]["text"],_cfg.split["test"]["y"],tok,_cfg.pi["test"],1,False),
        "latency":make_loader(_cfg.split["test"]["text"],_cfg.split["test"]["y"],tok,_cfg.pi["test"],1,False)
    }

def make_criterion(y):
    w=compute_class_weight(class_weight="balanced",classes=np.arange(_cfg.NUM_CLASSES),y=np.asarray(y,dtype=np.int64))
    return nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32,device=_cfg.DEVICE))
