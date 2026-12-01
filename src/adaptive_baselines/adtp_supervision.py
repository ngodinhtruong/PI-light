"""Adaptive Baselines: adtp supervision. Refactored from the supplied notebooks."""

from .config import math, torch
from . import config as _cfg
from . import loaders as _m_loaders

# ============================================================
# 6. AD-TP: PAD-BASELINE, PER-CLASS IG SUPERVISION CACHE
# Paper: NeurIPS 2025, Sections 4.3--4.5 (adapted to BERT-Mini classification).
# ============================================================
def adtp_cache_path(seed):
    d=_cfg.METHOD_DIR/"ig_cache"
    d.mkdir(parents=True,exist_ok=True)
    return d/f"ig_{_cfg.ADTP_CACHE_VERSION}_seed{seed}.pt"

def adtp_content_mask(ids,mask):
    good=mask.bool()
    for special in (_cfg.tokenizer.cls_token_id,_cfg.tokenizer.sep_token_id,_cfg.tokenizer.pad_token_id):
        if special is not None: good=good & (ids!=special)
    return good

def adtp_dual_normalize(attr,mask):
    # Attr [B,C,T], first L2 normalize each class/sequence, then sum normalize.
    values=attr.float().clamp_min(0)*mask[:,None,:].float()
    values=values/(torch.linalg.vector_norm(values,dim=-1,keepdim=True)+1e-9)
    return values/(values.sum(dim=-1,keepdim=True)+1e-9)

def adtp_arp_target(attr,mask):
    # Paper Eq. 8: number of tokens whose saliency exceeds its sequence mean.
    valid=mask.float(); n=valid.sum(-1).clamp_min(1.)
    sal=attr.mean(dim=1)*valid
    mean=sal.sum(-1)/n
    q=((sal>mean[:,None]) & mask).sum(-1).float()
    frac=q/n
    # Paper Eq. (8): y = round(l*q/n), clipped to candidate indices [0,l-1].
    l=len(_cfg.ADTP_RETENTION_RATIOS)
    return torch.round(l*frac).long().clamp(0,l-1)

def adtp_binary_targets(attr,mask,ratio_idx):
    # Paper Eq. 10: top-rho percent of tokens labeled 1, all others 0.
    B,C,T=attr.shape
    mean_attr=attr.mean(1)
    ratios=_cfg.ADTP_RETENTION_RATIOS
    target=torch.zeros(B,T,device=attr.device,dtype=torch.float32)
    for b in range(B):
        ids=torch.where(mask[b])[0]; n=ids.numel()
        if n:
            k=max(1,min(n,int(math.ceil(float(ratios[int(ratio_idx[b])])*n))))
            ix=mean_attr[b,ids].topk(k).indices
            target[b,ids[ix]]=1.
    return target

def compute_or_load_ig_targets(teacher,seed,L):
    path=adtp_cache_path(seed)
    if path.exists() and not _cfg.FORCE_RETRAIN:
        cache=_cfg.safe_torch_load(path)
        if cache.get("version")==_cfg.ADTP_CACHE_VERSION and cache.get("num_classes")==_cfg.NUM_CLASSES:
            _cfg.log("Using paper-aligned IG cache:",path)
            return cache
    teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    n=len(L["train_noshuffle"].dataset)
    perclass=[None]*n
    pad_id=int(_cfg.tokenizer.pad_token_id)
    _cfg.log("Teacher IG cache: PAD baseline, per class, m=",_cfg.ADTP_IG_STEPS," samples=",n)
    for bi,batch in enumerate(L["train_noshuffle"]):
        x=_m_loaders.batch_inputs(batch); ids=x["input_ids"]; mask=x["attention_mask"]
        with torch.no_grad():
            word=teacher.backbone.embeddings.word_embeddings(ids).detach()
            base=teacher.backbone.embeddings.word_embeddings(torch.full_like(ids,pad_id)).detach()
        per_cls=[]
        for c in range(_cfg.NUM_CLASSES):
            grad_sum=torch.zeros_like(word)
            for step in range(1,_cfg.ADTP_IG_STEPS+1):
                t=step/_cfg.ADTP_IG_STEPS
                interp=(base+t*(word-base)).detach().requires_grad_(True)
                logits=teacher(inputs_embeds=interp,attention_mask=mask,token_type_ids=x.get("token_type_ids"))
                gradient=torch.autograd.grad(logits[:,c].sum(),interp)[0]
                grad_sum+=gradient.detach()
            ig=(word-base)*(grad_sum/_cfg.ADTP_IG_STEPS)
            k=min(_cfg.ADTP_TEACHER_TOPK_DIMS,ig.shape[-1])
            a=ig.abs().topk(k,dim=-1).values.norm(p=2,dim=-1)
            per_cls.append(a)
        attr=torch.stack(per_cls,dim=1)
        valid=adtp_content_mask(ids,mask)
        attr=adtp_dual_normalize(attr,valid).cpu()
        for j,idx in enumerate(batch["sample_idx"].tolist()):
            length=int(mask[j].sum())
            perclass[idx]=attr[j,:,:length].clone()
        if (bi+1)%25==0: _cfg.log("Teacher IG cached:",sum(x is not None for x in perclass),"/",n)
    payload={"per_class":perclass,"version":_cfg.ADTP_CACHE_VERSION,"num_classes":_cfg.NUM_CLASSES,
             "steps":_cfg.ADTP_IG_STEPS,"top_dims":_cfg.ADTP_TEACHER_TOPK_DIMS,"baseline":"PAD"}
    torch.save(payload,path)
    _cfg.log("Saved teacher attribution:",path)
    return payload

def adtp_supervision_for_batch(batch,ig_targets):
    idx=batch["sample_idx"].tolist(); T=batch["input_ids"].shape[1]
    target=torch.zeros(len(idx),_cfg.NUM_CLASSES,T,dtype=torch.float32)
    for j,sample_idx in enumerate(idx):
        sal=ig_targets["per_class"][sample_idx]
        target[j,:,:min(T,sal.shape[1])]=sal[:,:T]
    return target.to(_cfg.DEVICE)
