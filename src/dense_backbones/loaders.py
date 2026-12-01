"""Dense Backbones: loaders. Refactored from the supplied notebooks."""

from .config import BACKBONES, DataLoader, Dataset, compute_class_weight, nn, np, torch
from . import config as _cfg

class DenseTextDataset(Dataset):
    def __init__(self,texts,labels,tok,max_len=_cfg.MAX_LEN):
        enc=tok(list(map(str,texts)),truncation=True,max_length=max_len,padding=False)
        self.ids=enc['input_ids']; self.mask=enc['attention_mask']; self.tt=enc.get('token_type_ids')
        self.y=np.asarray(labels,dtype=np.int64)
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        item={'input_ids':self.ids[i],'attention_mask':self.mask[i],'label':int(self.y[i])}
        if self.tt is not None: item['token_type_ids']=self.tt[i]
        return item

class DenseCollator:
    def __init__(self,tok): self.tok=tok
    def __call__(self,batch):
        toks=[]
        for x in batch:
            entry={'input_ids':x['input_ids'],'attention_mask':x['attention_mask']}
            if 'token_type_ids' in x: entry['token_type_ids']=x['token_type_ids']
            toks.append(entry)
        result=self.tok.pad(toks,padding=True,pad_to_multiple_of=8 if _cfg.DEVICE.type=='cuda' else None,return_tensors='pt')
        result['labels']=torch.tensor([x['label'] for x in batch],dtype=torch.long)
        return result

def make_loader(part,bs,shuffle=False):
    return DataLoader(DenseTextDataset(_cfg.split[part]['text'],_cfg.split[part]['y'],_cfg.tokenizer),batch_size=bs,shuffle=shuffle,num_workers=_cfg.NUM_WORKERS,pin_memory=False,collate_fn=DenseCollator(_cfg.tokenizer))

def make_loaders(): return {'train':make_loader('train',_cfg.BATCH_SIZE,True),'val':make_loader('val',1),'test':make_loader('test',1),'latency':make_loader('test',1)}

def make_criterion(y):
    w=compute_class_weight(class_weight='balanced',classes=np.arange(_cfg.NUM_CLASSES),y=np.asarray(y,dtype=np.int64))
    return nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32,device=_cfg.DEVICE))

def batch_inputs(batch):
    out={k:batch[k].to(_cfg.DEVICE) for k in ('input_ids','attention_mask')}
    if 'token_type_ids' in batch: out['token_type_ids']=batch['token_type_ids'].to(_cfg.DEVICE)
    return out

from src.common.backbones import backbone_tokenizer, batch_settings

def activate_backbone(key):
    pass  # runtime state is held in config
    _cfg.BACKBONE_KEY=key
    _cfg.MODEL_NAME=BACKBONES[key]['model']
    _cfg.TOKENIZER_NAME=BACKBONES[key]['tokenizer']
    _cfg.BATCH_SIZE, _cfg.GRAD_ACCUM_STEPS=batch_settings(key,_cfg.BATCH_PROTOCOL)
    _cfg.tokenizer=backbone_tokenizer(key)
    print('Backbone:',key,'|',_cfg.MODEL_NAME,'| batch:',_cfg.BATCH_SIZE,'| gradient accumulation:',_cfg.GRAD_ACCUM_STEPS)
