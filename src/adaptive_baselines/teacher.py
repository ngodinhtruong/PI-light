"""Adaptive Baselines: teacher. Refactored from the supplied notebooks."""

from .config import BertConfig, BertModel, get_linear_schedule_with_warmup, nn, pd, time, torch
from . import common as _m_common
from . import config as _cfg
from . import loaders as _m_loaders

class DenseBertClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        config=BertConfig.from_pretrained(_cfg.MODEL_NAME)
        config._attn_implementation="eager"  # BERT eager attention supports second-order IG gradients and sparse Q/K/V.
        self.backbone=BertModel.from_pretrained(_cfg.MODEL_NAME,config=config)
        self.hidden_size=int(config.hidden_size)
        self.intermediate_size=int(config.intermediate_size)
        self.num_layers=int(config.num_hidden_layers)
        self.dropout=nn.Dropout(float(config.hidden_dropout_prob))
        self.classifier=nn.Linear(self.hidden_size,_cfg.NUM_CLASSES)

    def forward(self,input_ids=None,attention_mask=None,token_type_ids=None,inputs_embeds=None,return_cls=False):
        out=self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
        )
        cls=out.last_hidden_state[:,0]
        logits=self.classifier(self.dropout(cls))
        if return_cls:
            return logits,cls
        return logits

def teacher_paths(dataset_key,seed):
    d=_cfg.TEACHER_ROOT/dataset_key
    d.mkdir(parents=True,exist_ok=True)
    return {
        "best":d/f"dense_teacher_seed{seed}_best.pt",
        "last":d/f"dense_teacher_seed{seed}_last.pt",
        "history":d/f"dense_teacher_seed{seed}_history.csv",
    }

@torch.no_grad()
def evaluate_dense(model,loader):
    model.eval()
    ys=[]; preds=[]
    for batch in loader:
        with torch.autocast("cuda",dtype=torch.float16,enabled=False):
            logits=model(**_m_loaders.batch_inputs(batch))
        ys.extend(batch["labels"].numpy().tolist())
        preds.extend(logits.argmax(1).cpu().numpy().tolist())
    return _m_common.metric_dict(ys,preds)

def ensure_dense_teacher(seed,L):
    p=teacher_paths(_cfg.DATASET_KEY,seed)
    model=DenseBertClassifier().to(_cfg.DEVICE)

    if p["best"].exists() and not _cfg.FORCE_RETRAIN:
        _cfg.log("Reuse dense teacher:",p["best"])
        _cfg.load_model_checkpoint(model,p["best"])
        return model

    criterion=_m_common.make_criterion(_cfg.split["train"]["y"])
    opt=torch.optim.AdamW([
        {"params":model.backbone.parameters(),"lr":_cfg.BACKBONE_LR,"weight_decay":_cfg.WEIGHT_DECAY},
        {"params":model.classifier.parameters(),"lr":_cfg.HEAD_LR,"weight_decay":1e-4},
    ])
    total_steps=max(1,len(L["train"])*_cfg.TEACHER_MAX_EPOCHS)
    sched=get_linear_schedule_with_warmup(
        opt,max(1,int(.1*total_steps)),total_steps
    )
    scaler=torch.amp.GradScaler("cuda",enabled=False)

    start_epoch=1
    best_f1=-1e9
    bad=0
    history=[]

    if _cfg.RESUME_TRAINING and p["last"].exists() and not _cfg.FORCE_RETRAIN:
        ck=_cfg.safe_torch_load(p["last"])
        model.load_state_dict(ck["model_state"])
        if "optimizer_state" in ck: opt.load_state_dict(ck["optimizer_state"])
        if "scheduler_state" in ck: sched.load_state_dict(ck["scheduler_state"])
        if "scaler_state" in ck: scaler.load_state_dict(ck["scaler_state"])
        start_epoch=int(ck.get("epoch",0))+1
        best_f1=float(ck.get("best_metric",-1e9))
        if p["history"].exists():
            history=pd.read_csv(p["history"]).to_dict("records")
        _cfg.log("Resume dense teacher at epoch",start_epoch)

    for epoch in range(start_epoch,_cfg.TEACHER_MAX_EPOCHS+1):
        model.train()
        total=0.0
        t0=time.time()

        for batch in L["train"]:
            y=batch["labels"].to(_cfg.DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16,enabled=False):
                logits=model(**_m_loaders.batch_inputs(batch))
                loss=criterion(logits,y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt); scaler.update(); sched.step()
            total+=float(loss.item())

        val=evaluate_dense(model,L["val"])
        row={
            "epoch":epoch,
            "train_loss":total/max(len(L["train"]),1),
            "val_macro_f1":val["macro_f1"],
            "val_accuracy":val["accuracy"],
            "epoch_seconds":time.time()-t0,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(p["history"],index=False)

        improved=val["macro_f1"]>best_f1+1e-6
        if improved:
            best_f1=val["macro_f1"]; bad=0
            _cfg.save_full_checkpoint(
                p["best"],model,epoch=epoch,best_metric=best_f1,
                extra={"dataset":_cfg.DATASET_KEY,"seed":seed,"kind":"dense_teacher"}
            )
        else:
            bad+=1

        _cfg.save_full_checkpoint(
            p["last"],model,opt,sched,scaler,epoch,best_f1,
            extra={"dataset":_cfg.DATASET_KEY,"seed":seed,"bad_epochs":bad,"kind":"dense_teacher"}
        )

        _cfg.log(
            f"[TEACHER] {epoch:02d}/{_cfg.TEACHER_MAX_EPOCHS}",
            f"loss={row['train_loss']:.4f}",
            f"valF1={val['macro_f1']:.6f}",
            f"valAcc={val['accuracy']:.6f}",
        )
        if bad>=_cfg.TEACHER_PATIENCE:
            _cfg.log("[TEACHER] Early stopping.")
            break

    _cfg.load_model_checkpoint(model,p["best"])
    model.eval()
    return model
def initialize_reference():
    pass  # runtime state is held in config
    _tmp=DenseBertClassifier()
    _cfg.DENSE_REFERENCE_PARAMS_M=_cfg.params_m(_tmp)
    _cfg.DENSE_H=_tmp.hidden_size
    _cfg.DENSE_DFF=_tmp.intermediate_size
    _cfg.DENSE_LAYERS=_tmp.num_layers
    print("Dense reference params:",_cfg.DENSE_REFERENCE_PARAMS_M,"M")
    print("BERT geometry:",_cfg.DENSE_LAYERS,_cfg.DENSE_H,_cfg.DENSE_DFF)
    del _tmp
    _cfg.cleanup_cuda()
