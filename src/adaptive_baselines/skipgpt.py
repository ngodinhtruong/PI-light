"""Adaptive Baselines: skipgpt. Refactored from the supplied notebooks."""

from .config import BertConfig, BertModel, F, get_linear_schedule_with_warmup, math, nn, np, pd, time, torch
from . import common as _m_common
from . import config as _cfg
from . import loaders as _m_loaders

# ============================================================
# 8. SkipGPT PAPER-ALIGNED BERT-MINI ADAPTATION (ICML 2025)
# Separate linear skip/execute router before EVERY Attention and FFN.
# ST Gumbel-Softmax hard gates in training, deterministic argmax in eval.
# Router-only tuning, optional LoRA-only recovery (routers frozen).
# ============================================================
class LoRALinear(nn.Module):
    def __init__(self,linear,rank=8,alpha=16,dropout=0.05):
        super().__init__()
        self.base=linear
        for p in self.base.parameters(): p.requires_grad_(False)
        self.rank=int(rank); self.scaling=float(alpha)/max(1,rank)
        # LoRA is attached AFTER the pretrained model has already been moved to CUDA.
        # New modules must inherit the wrapped Linear's device and dtype.
        ref_device,ref_dtype=linear.weight.device,linear.weight.dtype
        self.A=nn.Linear(linear.in_features,self.rank,bias=False,device=ref_device,dtype=ref_dtype)
        self.B=nn.Linear(self.rank,linear.out_features,bias=False,device=ref_device,dtype=ref_dtype)
        self.dropout=nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.A.weight,a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self,x):
        return self.base(x)+self.B(self.A(self.dropout(x)))*self.scaling

class SkipGPTStyleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        config=BertConfig.from_pretrained(_cfg.MODEL_NAME)
        config._attn_implementation="eager"  # BERT eager attention supports second-order IG gradients and sparse Q/K/V.
        self.backbone=BertModel.from_pretrained(_cfg.MODEL_NAME,config=config)
        h=int(config.hidden_size)
        self.hidden_size=h;self.intermediate_size=int(config.intermediate_size)
        self.num_layers=int(config.num_hidden_layers)
        self.dropout=nn.Dropout(float(config.hidden_dropout_prob))
        self.classifier=nn.Linear(h,_cfg.NUM_CLASSES)
        self.routers_attn=nn.ModuleList([nn.Linear(h,2) for _ in range(self.num_layers)])
        self.routers_ffn=nn.ModuleList([nn.Linear(h,2) for _ in range(self.num_layers)])
        # class 0 = SKIP, class 1 = EXECUTE; initialized dense-friendly
        for r in list(self.routers_attn)+list(self.routers_ffn):
            nn.init.zeros_(r.weight); r.bias.data.copy_(torch.tensor([0.,2.]))
        self._lora_attached=False

    def load_from_teacher(self,teacher):
        if self._lora_attached: raise RuntimeError('Load teacher before attaching LoRA')
        self.backbone.load_state_dict(teacher.backbone.state_dict())
        self.classifier.load_state_dict(teacher.classifier.state_dict())

    def attach_lora(self):
        if self._lora_attached:return
        for layer in self.backbone.encoder.layer:
            for obj,attr in ((layer.attention.self,'query'),(layer.attention.self,'value'),
                             (layer.intermediate,'dense'),(layer.output,'dense')):
                orig=getattr(obj,attr)
                setattr(obj,attr,LoRALinear(orig,_cfg.SKIP_LORA_RANK,_cfg.SKIP_LORA_ALPHA,_cfg.SKIP_LORA_DROPOUT))
        self._lora_attached=True

    def lora_params(self):
        return [p for m in self.modules() if isinstance(m,LoRALinear) for p in (m.A.weight,m.B.weight)]

    def router_params(self):
        return list(self.routers_attn.parameters())+list(self.routers_ffn.parameters())

    def _gating(self,router,x,mask,temperature=1.,threshold=.5):
        logits=router(x)  # [B,T,2], skip/execute
        probabilities=torch.softmax(logits,dim=-1)
        if self.training:
            decisions=F.gumbel_softmax(logits,tau=max(temperature,1e-4),hard=True,dim=-1)
            execute=decisions[...,1] # hard-forward, soft-backward
        else:
            execute=(probabilities[...,1]>=threshold).to(x.dtype)
        execute=execute*mask.float()
        # Classification token must remain active: otherwise BERT CLS never updates.
        always=torch.zeros_like(execute); always[:,0]=1.
        execute=torch.where(always.bool(),torch.ones_like(execute),execute)
        return execute,probabilities[...,1]

    def _dense_gated_forward(self,input_ids,attention_mask,token_type_ids=None,temperature=1.,threshold=.5,return_stats=False):
        hidden=self.backbone.embeddings(input_ids=input_ids,token_type_ids=token_type_ids)
        mask=attention_mask.float()
        ext=_cfg.make_extended_attention_mask(attention_mask,hidden.dtype)
        a=[]; f=[]
        for li,layer in enumerate(self.backbone.encoder.layer):
            ga,_=self._gating(self.routers_attn[li],hidden,mask,temperature,threshold)
            out=layer.attention(hidden,attention_mask=ext)[0]
            hidden=hidden+ga.unsqueeze(-1)*(out-hidden)
            gf,_=self._gating(self.routers_ffn[li],hidden,mask,temperature,threshold)
            out=layer.output(layer.intermediate(hidden),hidden)
            hidden=hidden+gf.unsqueeze(-1)*(out-hidden)
            a.append(ga);f.append(gf)
        logits=self.classifier(self.dropout(hidden[:,0]))
        if not return_stats:return logits
        denom=mask.sum().clamp_min(1.)
        attn=torch.stack([(g*mask).sum()/denom for g in a]).mean()
        ffn=torch.stack([(g*mask).sum()/denom for g in f]).mean()
        return logits,{"attn_soft":attn,"ffn_soft":ffn,"skip_fraction":1.-(attn+ffn)/2}

    def _sparse_attention_batch1(self,layer,h,gate):
        # Selected queries, all keys/values (like paper's token-aware attention).
        ix=gate.nonzero().view(-1);n=int(h.shape[1]);k=int(ix.numel())
        if k==0:return h,0
        sa=layer.attention.self
        selected=h[:,ix,:]
        q=sa.query(selected); key=sa.key(h); val=sa.value(h)
        def trans(t):
            z=t.view(*t.size()[:-1],sa.num_attention_heads,sa.attention_head_size)
            return z.permute(0,2,1,3)
        q=trans(q); key=trans(key);val=trans(val)
        p=torch.softmax(q@key.transpose(-1,-2)/math.sqrt(sa.attention_head_size),dim=-1)
        result=(p@val).permute(0,2,1,3).contiguous().reshape(1,k,sa.all_head_size)
        updated=layer.attention.output(result,selected)
        out=h.clone();out[:,ix,:]=updated
        return out,k

    def _sparse_ffn_batch1(self,layer,h,gate):
        ix=gate.nonzero().view(-1);k=int(ix.numel())
        if not k:return h,0
        selected=h[:,ix,:]
        updated=layer.output(layer.intermediate(selected),selected)
        out=h.clone();out[:,ix,:]=updated
        return out,k

    def _hard_forward_batch1(self,input_ids,attention_mask,token_type_ids=None,threshold=.5,return_stats=False):
        if input_ids.shape[0]!=1:raise ValueError('Hard sparse evaluation requires batch_size=1')
        n=int(attention_mask[0].sum());ids=input_ids[:,:n]
        tt=token_type_ids[:,:n] if token_type_ids is not None else None
        h=self.backbone.embeddings(input_ids=ids,token_type_ids=tt)
        a=[];f=[];total=0.;used=0.
        for li,layer in enumerate(self.backbone.encoder.layer):
            ga=(self.routers_attn[li](h).softmax(-1)[0,:,1]>=threshold)
            ga[0]=True
            h,kA=self._sparse_attention_batch1(layer,h,ga)
            gf=(self.routers_ffn[li](h).softmax(-1)[0,:,1]>=threshold)
            gf[0]=True
            h,kF=self._sparse_ffn_batch1(layer,h,gf)
            a.append(kA/max(n,1));f.append(kF/max(n,1))
            total+=_m_common.dense_layer_flops(n,self.hidden_size,self.intermediate_size)
            used+=_m_common.skip_layer_flops(n,kA,kF,self.hidden_size,self.intermediate_size)
        logits=self.classifier(self.dropout(h[:,0]))
        if not return_stats:return logits
        aa=float(np.mean(a));ff=float(np.mean(f))
        return logits,{"active_ratio":(aa+ff)/2,"attn_active_ratio":aa,"ffn_active_ratio":ff,
                        "flops_ratio":used/max(total,1e-12),"orig_length":n}

    def forward(self,input_ids,attention_mask,token_type_ids=None,hard=False,threshold=.5,temperature=1.,return_stats=False):
        if hard:return self._hard_forward_batch1(input_ids,attention_mask,token_type_ids,threshold,return_stats)
        return self._dense_gated_forward(input_ids,attention_mask,token_type_ids,temperature,threshold,return_stats)

def skip_paths(seed):
    d=_cfg.METHOD_DIR/f'seed_{seed}';d.mkdir(parents=True,exist_ok=True)
    return {"dir":d,"stage1_best":d/'router_stage_best.pt',"stage1_last":d/'router_stage_last.pt',
       "best":d/'best_checkpoint.pt',"last":d/'last_checkpoint.pt',
       "history1":d/'router_stage_history.csv',"history2":d/'lora_recovery_history.csv',
       "threshold":d/'selected_threshold.json',"config":d/'config.json'}

@torch.no_grad()
def evaluate_skip(model,loader,threshold=.5,hard=True,return_predictions=False):
    model.eval();ys=[];preds=[];probs=[];a=[];f=[];fr=[]
    for batch in loader:
        x=_m_loaders.batch_inputs(batch)
        with torch.autocast('cuda',dtype=torch.float16,enabled=False):
            if hard: logits,st=model(**x,hard=True,threshold=threshold,return_stats=True)
            else:
                logits,soft=model(**x,hard=False,threshold=threshold,return_stats=True)
                st={"attn_active_ratio":float(soft['attn_soft']),"ffn_active_ratio":float(soft['ffn_soft']),
                    "flops_ratio":np.nan}
        ys.extend(batch['labels'].tolist());preds.extend(logits.argmax(-1).cpu().tolist())
        probs.extend(logits.softmax(-1).cpu().tolist())
        a.append(st['attn_active_ratio']);f.append(st['ffn_active_ratio']);fr.append(st['flops_ratio'])
    m=_m_common.metric_dict(ys,preds);aa=float(np.mean(a));ff=float(np.mean(f))
    flops=float(np.nanmean(fr)) if np.any(np.isfinite(fr)) else np.nan
    m.update({"active_ratio":(aa+ff)/2,"attn_active_ratio":aa,"ffn_active_ratio":ff,
        "routing_flops_reduction_pct":100*(1-flops) if np.isfinite(flops) else np.nan,
        "flops_ratio_vs_original_full":flops,"flops_reduction_vs_original_full_pct":100*(1-flops) if np.isfinite(flops) else np.nan})
    if return_predictions:return m,np.asarray(ys),np.asarray(preds),np.asarray(probs)
    return m

def set_skip_stage(model,stage):
    for p in model.parameters():p.requires_grad_(False)
    if stage=='router':
        for p in model.router_params():p.requires_grad_(True)
        model.backbone.eval();model.classifier.eval();model.dropout.eval()
    elif stage=='lora':
        for p in model.lora_params():p.requires_grad_(True)
        model.backbone.train();model.classifier.eval();model.dropout.eval()
    else:raise ValueError(stage)

def skip_temperature(epoch,total):
    if total<=1:return _cfg.SKIP_TEMP_END
    t=(epoch-1)/(total-1)
    return _cfg.SKIP_TEMP_START*(1-t)+_cfg.SKIP_TEMP_END*t

def train_skip_stage1(model,teacher,seed,L,p):
    if p['stage1_best'].exists() and not _cfg.FORCE_RETRAIN:
        _cfg.load_model_checkpoint(model,p['stage1_best']);return model
    set_skip_stage(model,'router')
    opt=torch.optim.AdamW(model.router_params(),lr=_cfg.SKIP_ROUTER_LR,weight_decay=1e-4)
    total=max(1,len(L['train'])*_cfg.SKIP_ROUTER_EPOCHS)
    sched=get_linear_schedule_with_warmup(opt,max(1,int(0.1*total)),total)
    crit=_m_common.make_criterion(_cfg.split['train']['y'])
    hist=[]; best=1e9
    for epoch in range(1,_cfg.SKIP_ROUTER_EPOCHS+1):
        model.train();model.backbone.eval();model.classifier.eval();model.dropout.eval()
        temp=skip_temperature(epoch,_cfg.SKIP_ROUTER_EPOCHS);total_loss=0.
        for batch in L['train']:
            x=_m_loaders.batch_inputs(batch); y=batch['labels'].to(_cfg.DEVICE)
            opt.zero_grad(set_to_none=True)
            logits,st=model(**x,hard=False,temperature=temp,return_stats=True)
            task=crit(logits,y)
            # Paper Eq. 7--9: global SKIPPED fraction, absolute deviation from target.
            sparse=(st['skip_fraction']-_cfg.SKIP_TARGET_SPARSITY).abs()
            loss=task+_cfg.SKIP_SPARSITY_WEIGHT*sparse
            loss.backward();nn.utils.clip_grad_norm_(model.router_params(),1.)
            opt.step();sched.step();total_loss+=float(loss.detach())
        val=evaluate_skip(model,L['val'],hard=False)
        objective=-val['macro_f1']+abs(1-val['active_ratio']-_cfg.SKIP_TARGET_SPARSITY)
        row={"epoch":epoch,"temperature":temp,"train_loss":total_loss/max(1,len(L['train'])),
            "val_macro_f1":val['macro_f1'],"val_accuracy":val['accuracy'],
            "val_active_ratio":val['active_ratio'],"objective":objective}
        hist.append(row);pd.DataFrame(hist).to_csv(p['history1'],index=False)
        if objective<best:
            best=objective
            _cfg.save_full_checkpoint(p['stage1_best'],model,epoch=epoch,best_metric=-best,
                                 extra={"method":"skipgpt_adapted_v2","stage":"router"})
        _cfg.save_full_checkpoint(p['stage1_last'],model,opt,sched,epoch=epoch,best_metric=-best)
        _cfg.log(f'[SKIP router] {epoch} F1={val["macro_f1"]:.4f} active={val["active_ratio"]:.4f} T={temp:.2f}')
    _cfg.load_model_checkpoint(model,p['stage1_best'])
    return model

def train_skip_stage2(model,teacher,seed,L,p):
    if not _cfg.SKIP_ENABLE_LORA_RECOVERY:return model
    if p['best'].exists() and not _cfg.FORCE_RETRAIN:
        _cfg.load_model_checkpoint(model,p['best']);return model
    set_skip_stage(model,'lora')
    opt=torch.optim.AdamW(model.lora_params(),lr=_cfg.SKIP_LORA_LR,weight_decay=_cfg.WEIGHT_DECAY)
    total=max(1,len(L['train'])*_cfg.SKIP_RECOVERY_EPOCHS)
    sched=get_linear_schedule_with_warmup(opt,max(1,int(.1*total)),total)
    crit=_m_common.make_criterion(_cfg.split['train']['y'])
    best=-1e9;bad=0;history=[];start=1
    if _cfg.RESUME_TRAINING and p['last'].exists() and not _cfg.FORCE_RETRAIN:
        ck=_cfg.safe_torch_load(p['last']);model.load_state_dict(ck['model_state'])
        if 'optimizer_state' in ck:opt.load_state_dict(ck['optimizer_state'])
        if 'scheduler_state' in ck:sched.load_state_dict(ck['scheduler_state'])
        start=int(ck.get('epoch',0))+1;best=float(ck.get('best_metric',best))
        bad=int(ck.get('extra',{}).get('bad_epochs',0))
        if p['history2'].exists():history=pd.read_csv(p['history2']).to_dict('records')
    for epoch in range(start,_cfg.SKIP_RECOVERY_EPOCHS+1):
        model.train();model.classifier.eval();model.dropout.eval()
        temp=_cfg.SKIP_TEMP_END; total_loss=0.;ts=time.time()
        for batch in L['train']:
            x=_m_loaders.batch_inputs(batch);y=batch['labels'].to(_cfg.DEVICE)
            opt.zero_grad(set_to_none=True)
            logits,st=model(**x,hard=False,temperature=temp,return_stats=True)
            loss=crit(logits,y) # LoRA only: router remains frozen; no new router loss
            loss.backward();nn.utils.clip_grad_norm_(model.lora_params(),1.)
            opt.step();sched.step();total_loss+=float(loss.detach())
        val=evaluate_skip(model,L['val'],hard=False)
        row={"epoch":epoch,"train_loss":total_loss/max(1,len(L['train'])),
             "val_macro_f1":val['macro_f1'],"val_accuracy":val['accuracy'],
             "val_active_ratio":val['active_ratio'],"epoch_seconds":time.time()-ts}
        history.append(row);pd.DataFrame(history).to_csv(p['history2'],index=False)
        if val['macro_f1']>best+1e-6:
            best=val['macro_f1'];bad=0
            _cfg.save_full_checkpoint(p['best'],model,epoch=epoch,best_metric=best,
                extra={"method":"skipgpt_adapted_v2","stage":"LoRA","routers_frozen":True})
        else:bad+=1
        _cfg.save_full_checkpoint(p['last'],model,opt,sched,epoch=epoch,best_metric=best,
            extra={"method":"skipgpt_adapted_v2","stage":"LoRA","bad_epochs":bad})
        _cfg.log(f'[SKIP LoRA] {epoch} F1={val["macro_f1"]:.4f} active={val["active_ratio"]:.4f}')
        if bad>=_cfg.EARLY_STOPPING_PATIENCE:break
    if p['best'].exists():_cfg.load_model_checkpoint(model,p['best'])
    return model

def calibrate_skip_threshold(model,L,p):
    # Not used by default: official SkipGPT executes the argmax categorical decision.
    threshold=_cfg.SKIP_INFERENCE_THRESHOLD
    _cfg.json_dump({"threshold":threshold,"selection":"paper two-way categorical argmax; no validation search"},p['threshold'])
    return threshold

def train_skip(seed,L,teacher):
    p=skip_paths(seed)
    _cfg.json_dump({"method":"skipgpt_adapted_v2","dataset":_cfg.DATASET_KEY,"seed":seed,
       "routers":"separate 2-way linear attention/ffn per layer","gating":"hard ST gumbel softmax",
       "target_sparsity":_cfg.SKIP_TARGET_SPARSITY,"sparsity_weight":_cfg.SKIP_SPARSITY_WEIGHT,
       "router_epochs":_cfg.SKIP_ROUTER_EPOCHS,"optional_lora":_cfg.SKIP_ENABLE_LORA_RECOVERY,
       "lora_rank":_cfg.SKIP_LORA_RANK,"lora_lr":_cfg.SKIP_LORA_LR},p['config'])
    model=SkipGPTStyleClassifier().to(_cfg.DEVICE)
    model.load_from_teacher(teacher)
    model.attach_lora()
    model.to(_cfg.DEVICE)  # Defensive: ensure dynamically inserted adapter modules are on the training device.
    model=train_skip_stage1(model,teacher,seed,L,p)
    model=train_skip_stage2(model,teacher,seed,L,p)
    threshold=calibrate_skip_threshold(model,L,p)
    return model,threshold
