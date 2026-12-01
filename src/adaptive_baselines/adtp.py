"""Adaptive Baselines: adtp. Refactored from the supplied notebooks."""

from .config import BertConfig, BertModel, F, get_linear_schedule_with_warmup, math, nn, np, pd, time, torch
from . import adtp_supervision as _m_adtp_supervision
from . import common as _m_common
from . import config as _cfg
from . import loaders as _m_loaders

# ============================================================
# 7. AD-TP PAPER-ALIGNED BERT-MINI ADAPTATION
# ARP: CLS -> candidate ratio logits; TSP: Linear-ReLU-Linear.
# Teacher IG (PAD, top-k dimensions); student IG; fused attribution,
# ARP CE + TSP BCE + logit KD + dual-normalized per-class IG alignment.
# ============================================================
class ADTPStyleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        config=BertConfig.from_pretrained(_cfg.MODEL_NAME)
        config._attn_implementation="eager"  # BERT eager attention supports second-order IG gradients and sparse Q/K/V.
        self.backbone=BertModel.from_pretrained(_cfg.MODEL_NAME,config=config)
        h=int(config.hidden_size)
        self.hidden_size=h; self.intermediate_size=int(config.intermediate_size)
        self.num_layers=int(config.num_hidden_layers)
        self.dropout=nn.Dropout(float(config.hidden_dropout_prob))
        self.classifier=nn.Linear(h,_cfg.NUM_CLASSES)
        self.saliency_predictor=nn.Sequential(nn.Linear(h,_cfg.ADTP_SALIENCY_HIDDEN),nn.ReLU(),nn.Linear(_cfg.ADTP_SALIENCY_HIDDEN,1))
        self.ratio_predictor=nn.Linear(h,len(_cfg.ADTP_RETENTION_RATIOS))

    def load_from_teacher(self,teacher):
        self.backbone.load_state_dict(teacher.backbone.state_dict())
        self.classifier.load_state_dict(teacher.classifier.state_dict())

    def _selection(self,input_ids,attention_mask,scores,ratio_idx):
        # Preserve [CLS], [SEP], original position embeddings and original token order.
        selected=[]; lengths=[]; B,T=input_ids.shape
        for b in range(B):
            n=int(attention_mask[b].sum()); ids=input_ids[b,:n]
            valid=(_m_adtp_supervision.adtp_content_mask(ids[None,:],attention_mask[b:b+1,:n])[0]).nonzero().view(-1)
            ratio=_cfg.ADTP_RETENTION_RATIOS[int(ratio_idx[b])]
            k=int(math.ceil(ratio*len(valid)))
            if k>0:
                top=scores[b,valid].topk(min(k,len(valid)),sorted=False).indices
                keep=valid[top].tolist()
            else: keep=[]
            special=(~_m_adtp_supervision.adtp_content_mask(ids[None,:],attention_mask[b:b+1,:n])[0]).nonzero().view(-1).tolist()
            keep=sorted(set(special+keep))
            selected.append(torch.tensor(keep,device=input_ids.device,dtype=torch.long))
            lengths.append(len(keep))
        return selected,torch.tensor(lengths,device=input_ids.device,dtype=torch.long)

    def _encode_with_selection(self,word,input_ids,attention_mask,token_type_ids,selected):
        # BERT embeddings before gathering: position embeddings retain original indices.
        emb=self.backbone.embeddings(inputs_embeds=word,token_type_ids=token_type_ids)
        B,_,H=emb.shape; k=max(len(idx) for idx in selected)
        out=emb.new_zeros(B,k,H)
        mask=torch.zeros(B,k,device=emb.device,dtype=attention_mask.dtype)
        for b,idx in enumerate(selected):
            out[b,:len(idx)]=emb[b].index_select(0,idx)
            mask[b,:len(idx)]=1
        h=self.backbone.encoder(out,attention_mask=_cfg.make_extended_attention_mask(mask,out.dtype),return_dict=True).last_hidden_state
        return self.classifier(self.dropout(h[:,0]))

    def forward(self,input_ids,attention_mask,token_type_ids=None,return_stats=False,inputs_embeds=None):
        word=self.backbone.embeddings.word_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        emb=self.backbone.embeddings(inputs_embeds=word,token_type_ids=token_type_ids)
        sal=self.saliency_predictor(emb).squeeze(-1)
        ratio_logits=self.ratio_predictor(emb[:,0])
        # IMPORTANT: both training and inference use ARP predictions (no label leakage).
        ratio_idx=ratio_logits.detach().argmax(-1)
        chosen,lengths=self._selection(input_ids,attention_mask,sal.detach(),ratio_idx)
        logits=self._encode_with_selection(word,input_ids,attention_mask,token_type_ids,chosen)
        if return_stats:
            return logits,sal,ratio_logits,{"orig_lengths":attention_mask.sum(1).detach(),
                 "kept_lengths":lengths.detach(),"ratio_idx":ratio_idx.detach(),"selected":chosen}
        return logits,sal,ratio_logits

    def student_attribution(self,input_ids,attention_mask,token_type_ids=None):
        # Student IG computed with the actual ARP/TSP-selected sparse sequence.
        # 1-step differentiable IG, all classes; gradients through student parameters.
        # Caller limits batch when running on a single GPU.
        pad_id=int(_cfg.tokenizer.pad_token_id)
        with torch.no_grad():
            word=self.backbone.embeddings.word_embeddings(input_ids).detach()
            base=self.backbone.embeddings.word_embeddings(torch.full_like(input_ids,pad_id)).detach()
            emb=self.backbone.embeddings(inputs_embeds=word,token_type_ids=token_type_ids)
            sal=self.saliency_predictor(emb).squeeze(-1)
            ratio=self.ratio_predictor(emb[:,0]).argmax(-1)
            chosen,_=self._selection(input_ids,attention_mask,sal,ratio)
        valid=_m_adtp_supervision.adtp_content_mask(input_ids,attention_mask)
        attrs=[]
        for c in range(_cfg.NUM_CLASSES):
            interp=(base+(word-base)).detach().requires_grad_(True)
            logits=self._encode_with_selection(interp,input_ids,attention_mask,token_type_ids,chosen)
            grad=torch.autograd.grad(logits[:,c].sum(),interp,create_graph=True)[0]
            ig=(word-base)*grad
            attrs.append(torch.linalg.vector_norm(ig,ord=2,dim=-1))
        return _m_adtp_supervision.adtp_dual_normalize(torch.stack(attrs,dim=1),valid)

def adtp_paths(seed):
    d=_cfg.METHOD_DIR/f"seed_{seed}"; d.mkdir(parents=True,exist_ok=True)
    return {"dir":d,"best":d/"best_checkpoint.pt","last":d/"last_checkpoint.pt",
            "history":d/"history.csv","config":d/"config.json"}

@torch.no_grad()
def evaluate_adtp(model,loader,return_predictions=False):
    model.eval(); ys=[]; preds=[]; all_probs=[]; ratios=[]; retained=[]
    for batch in loader:
        x=_m_loaders.batch_inputs(batch)
        with torch.autocast("cuda",dtype=torch.float16,enabled=False):
            logits,_,_,st=model(**x,return_stats=True)
        ys.extend(batch["labels"].tolist()); preds.extend(logits.argmax(-1).cpu().tolist())
        all_probs.extend(logits.softmax(-1).cpu().tolist())
        for n,k in zip(st["orig_lengths"].tolist(),st["kept_lengths"].tolist()):
            retained.append(k/max(n,1)); ratios.append(_m_common.adtp_flops_ratio(n,k,model.hidden_size,model.intermediate_size,model.num_layers))
    m=_m_common.metric_dict(ys,preds); kept=float(np.mean(retained)) if retained else float('nan')
    f=float(np.mean(ratios)) if ratios else float('nan')
    m.update({"active_ratio":kept,"attn_active_ratio":kept,"ffn_active_ratio":kept,
        "routing_flops_reduction_pct":100*(1-f),"flops_ratio_vs_original_full":f,
        "flops_reduction_vs_original_full_pct":100*(1-f)})
    if return_predictions: return m,np.asarray(ys),np.asarray(preds),np.asarray(all_probs)
    return m

def train_adtp(seed,L,teacher,ig_targets):
    p=adtp_paths(seed)
    _cfg.json_dump({"method":"ad_tp_adapted_v2","dataset":_cfg.DATASET_KEY,"seed":seed,
       "ig_steps":_cfg.ADTP_IG_STEPS,"ig_top_dims":_cfg.ADTP_TEACHER_TOPK_DIMS,
       "student_ig_examples_per_batch":_cfg.ADTP_STUDENT_IG_SAMPLES,
       "student_ig_every":_cfg.ADTP_STUDENT_IG_EVERY,"attribution_weight":_cfg.ADTP_ATTR_WEIGHT,
       "retainer_weight":_cfg.ADTP_RETAINER_WEIGHT,"ratios":_cfg.ADTP_RETENTION_RATIOS},p["config"])
    model=ADTPStyleClassifier().to(_cfg.DEVICE); model.load_from_teacher(teacher)
    if p["best"].exists() and not _cfg.FORCE_RETRAIN:
        _cfg.load_model_checkpoint(model,p["best"]); return model
    teacher.eval()
    for tp in teacher.parameters(): tp.requires_grad_(False)
    crit=_m_common.make_criterion(_cfg.split["train"]["y"])
    opt=torch.optim.AdamW([
      {"params":model.backbone.parameters(),"lr":_cfg.BACKBONE_LR,"weight_decay":_cfg.WEIGHT_DECAY},
      {"params":model.classifier.parameters(),"lr":_cfg.HEAD_LR,"weight_decay":1e-4},
      {"params":list(model.saliency_predictor.parameters())+list(model.ratio_predictor.parameters()),
       "lr":_cfg.ADTP_RETAINER_LR,"weight_decay":1e-4}])
    total=max(1,len(L["train"])*_cfg.MAX_EPOCHS)
    sched=get_linear_schedule_with_warmup(opt,max(1,int(0.1*total)),total)
    scaler=torch.amp.GradScaler("cuda",enabled=False)
    best=-1e9; bad=0; start=1; history=[]
    if _cfg.RESUME_TRAINING and p["last"].exists() and not _cfg.FORCE_RETRAIN:
        ck=_cfg.safe_torch_load(p["last"]); model.load_state_dict(ck["model_state"])
        if "optimizer_state" in ck: opt.load_state_dict(ck["optimizer_state"])
        if "scheduler_state" in ck: sched.load_state_dict(ck["scheduler_state"])
        start=int(ck.get("epoch",0))+1; best=float(ck.get("best_metric",best))
        bad=int(ck.get("extra",{}).get("bad_epochs",0))
        if p["history"].exists(): history=pd.read_csv(p["history"]).to_dict("records")
    global_step=0
    for epoch in range(start,_cfg.MAX_EPOCHS+1):
        model.train(); total_loss=0.; total_ig=0.; ts=time.time()
        for batch in L["train"]:
            global_step+=1; x=_m_loaders.batch_inputs(batch); y=batch["labels"].to(_cfg.DEVICE)
            teacher_attr=_m_adtp_supervision.adtp_supervision_for_batch(batch,ig_targets)
            content=_m_adtp_supervision.adtp_content_mask(x["input_ids"],x["attention_mask"])
            opt.zero_grad(set_to_none=True)
            # Full-batch student self-attribution, computed in small chunks to avoid
            # retaining a second-order graph for all B samples simultaneously.
            fused=teacher_attr.detach().clone();ig_loss_value=0.0
            if global_step%_cfg.ADTP_STUDENT_IG_EVERY==0:
                batch_n=x["input_ids"].shape[0]
                chosen_n=batch_n if _cfg.ADTP_STUDENT_IG_SAMPLES<=0 else min(batch_n,_cfg.ADTP_STUDENT_IG_SAMPLES)
                for left in range(0,chosen_n,_cfg.ADTP_IG_CHUNK_SIZE):
                    right=min(chosen_n,left+_cfg.ADTP_IG_CHUNK_SIZE)
                    sub={key:val[left:right] for key,val in x.items()}
                    student_attr=model.student_attribution(**sub)
                    teacher_sub=_m_adtp_supervision.adtp_dual_normalize(teacher_attr[left:right],content[left:right])
                    ig_part=(student_attr-teacher_sub).flatten(1).norm(p=2,dim=-1).mean()
                    contribution=ig_part*((right-left)/chosen_n)
                    (_cfg.ADTP_ATTR_WEIGHT*contribution).backward()
                    ig_loss_value+=float(contribution.detach())
                    fraction=min(1.,epoch/max(_cfg.MAX_EPOCHS,1))
                    fused[left:right]=(1-fraction)*teacher_sub+fraction*student_attr.detach()
            fused=_m_adtp_supervision.adtp_dual_normalize(fused,content)
            with torch.no_grad(): teacher_logits=teacher(**x)
            logits,sal_logits,ratio_logits=model(**x)
            ratio_labels=_m_adtp_supervision.adtp_arp_target(fused,content)
            sal_labels=_m_adtp_supervision.adtp_binary_targets(fused,content,ratio_labels)
            sal_bce=F.binary_cross_entropy_with_logits(sal_logits,sal_labels,reduction="none")
            tsp_loss=(sal_bce*content.float()).sum()/content.sum().clamp_min(1)
            arp_loss=F.cross_entropy(ratio_logits,ratio_labels)
            ce=crit(logits,y);kd=_m_common.kd_loss(logits,teacher_logits,_cfg.ADTP_KD_T)
            loss=(1-_cfg.ADTP_KD_ALPHA)*ce+_cfg.ADTP_KD_ALPHA*kd+_cfg.ADTP_RETAINER_WEIGHT*(arp_loss+tsp_loss)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();sched.step();total_loss+=float(loss.detach())+_cfg.ADTP_ATTR_WEIGHT*ig_loss_value
            total_ig+=ig_loss_value
        val=evaluate_adtp(model,L["val"])
        row={"epoch":epoch,"train_loss":total_loss/max(1,len(L["train"])),
             "ig_loss":total_ig/max(1,len(L["train"])),"val_macro_f1":val["macro_f1"],
             "val_accuracy":val["accuracy"],"val_active_ratio":val["active_ratio"],
             "val_flops_reduction_pct":val["flops_reduction_vs_original_full_pct"],"epoch_seconds":time.time()-ts}
        history.append(row); pd.DataFrame(history).to_csv(p["history"],index=False)
        if val["macro_f1"]>best+1e-6:
            best=val["macro_f1"];bad=0
            _cfg.save_full_checkpoint(p["best"],model,epoch=epoch,best_metric=best,extra={"method":"ad_tp_adapted_v2"})
        else: bad+=1
        _cfg.save_full_checkpoint(p["last"],model,opt,sched,scaler,epoch,best,extra={"bad_epochs":bad,"method":"ad_tp_adapted_v2"})
        _cfg.log(f"[AD-TP] {epoch:02d} loss={row['train_loss']:.4f} IG={row['ig_loss']:.4f} valF1={val['macro_f1']:.4f} FLOPsRed={val['flops_reduction_vs_original_full_pct']:.2f}%")
        if bad>=_cfg.EARLY_STOPPING_PATIENCE: break
    _cfg.load_model_checkpoint(model,p["best"])
    return model
