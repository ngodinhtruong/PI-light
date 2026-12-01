"""Recent Baselines: dense. Refactored from the supplied notebooks."""

from .config import BertConfig, BertModel, Path, get_linear_schedule_with_warmup, nn, np, pd, time, torch
from . import common as _m_common
from . import config as _cfg

# ============================================================
# 4. Common BERT-Mini model + generic dense training/evaluation
# ============================================================
class BertMiniClassifier(nn.Module):
    def __init__(self,vocab_size=None,custom_embedding_weight=None,pad_token_id=0):
        super().__init__()
        config=BertConfig.from_pretrained(_cfg.MODEL_NAME)
        self.backbone=BertModel.from_pretrained(_cfg.MODEL_NAME,config=config)
        if vocab_size is not None:
            old=self.backbone.embeddings.word_embeddings
            new=nn.Embedding(int(vocab_size),old.embedding_dim,padding_idx=int(pad_token_id))
            nn.init.normal_(new.weight,mean=0.0,std=float(config.initializer_range))
            if custom_embedding_weight is not None:
                if tuple(custom_embedding_weight.shape)!=tuple(new.weight.shape):
                    raise ValueError(f"embedding shape mismatch {custom_embedding_weight.shape} vs {new.weight.shape}")
                with torch.no_grad(): new.weight.copy_(custom_embedding_weight)
            self.backbone.embeddings.word_embeddings=new
            self.backbone.config.vocab_size=int(vocab_size)
            self.backbone.config.pad_token_id=int(pad_token_id)
        self.config=config
        self.dropout=nn.Dropout(float(config.hidden_dropout_prob))
        self.classifier=nn.Linear(int(config.hidden_size),_cfg.NUM_CLASSES)
    def forward(self,input_ids,attention_mask,token_type_ids=None):
        out=self.backbone(input_ids=input_ids,attention_mask=attention_mask,token_type_ids=token_type_ids,return_dict=True)
        return self.classifier(self.dropout(out.last_hidden_state[:,0]))

def optimizer_for(model,lr_backbone=_cfg.BACKBONE_LR,lr_head=_cfg.HEAD_LR):
    bb=[]; head=[]
    for n,p in model.named_parameters():
        if not p.requires_grad: continue
        (head if ("classifier" in n or "exit_heads" in n) else bb).append(p)
    groups=[]
    if bb: groups.append({"params":bb,"lr":lr_backbone,"weight_decay":_cfg.WEIGHT_DECAY})
    if head: groups.append({"params":head,"lr":lr_head,"weight_decay":1e-4})
    return torch.optim.AdamW(groups)

@torch.no_grad()
def evaluate_dense(model,loader,return_predictions=False):
    model.eval(); ys=[]; ps=[]; probs=[]
    for batch in loader:
        with torch.autocast("cuda",dtype=torch.float16,enabled=_cfg.DEVICE.type=="cuda"):
            logits=model(**_m_common.batch_inputs(batch))
        pr=torch.softmax(logits,1); pred=logits.argmax(1)
        ys.extend(batch["labels"].numpy()); ps.extend(pred.cpu().numpy()); probs.extend(pr.cpu().numpy())
    out=_m_common.metric_dict(ys,ps)
    if return_predictions: return out,np.asarray(ys),np.asarray(ps),np.asarray(probs)
    return out

def train_dense(model,train_loader,val_loader,criterion,save_path,history_path,max_epochs=_cfg.MAX_EPOCHS,patience=_cfg.EARLY_STOPPING_PATIENCE):
    save_path=Path(save_path); history_path=Path(history_path)
    if save_path.exists() and not _cfg.FORCE_RETRAIN:
        model.load_state_dict(_cfg.safe_load(save_path)); return model.to(_cfg.DEVICE)
    model=model.to(_cfg.DEVICE); opt=optimizer_for(model)
    steps=max(1,len(train_loader)*max_epochs)
    sched=get_linear_schedule_with_warmup(opt,max(1,int(.1*steps)),steps)
    scaler=torch.amp.GradScaler("cuda",enabled=_cfg.DEVICE.type=="cuda")
    best=-1e9; bad=0; hist=[]
    for ep in range(1,max_epochs+1):
        model.train(); total=0.; t0=time.time()
        for batch in train_loader:
            y=batch["labels"].to(_cfg.DEVICE); opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16,enabled=_cfg.DEVICE.type=="cuda"):
                logits=model(**_m_common.batch_inputs(batch)); loss=criterion(logits,y)
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt); scaler.update(); sched.step(); total+=float(loss.item())
        val=evaluate_dense(model,val_loader)
        row={"epoch":ep,"train_loss":total/max(len(train_loader),1),"val_macro_f1":val["macro_f1"],"val_accuracy":val["accuracy"],"epoch_seconds":time.time()-t0}
        hist.append(row); pd.DataFrame(hist).to_csv(history_path,index=False)
        _cfg.append_log(f"epoch {ep:02d}/{max_epochs} loss={row['train_loss']:.4f} valF1={val['macro_f1']:.6f} valAcc={val['accuracy']:.6f}")
        if val["macro_f1"]>best+1e-6:
            best=val["macro_f1"]; bad=0; torch.save(model.state_dict(),save_path)
        else:
            bad+=1
            if bad>=patience: break
    model.load_state_dict(_cfg.safe_load(save_path)); return model
