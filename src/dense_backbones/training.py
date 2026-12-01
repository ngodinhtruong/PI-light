"""Dense Backbones: training. Refactored from the supplied notebooks."""

from .config import Path, get_linear_schedule_with_warmup, math, pd, torch
from . import config as _cfg
from . import loaders as _m_loaders
from . import model as _m_model

def make_optimizer(model):
    backbone,head=[],[]
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        (head if name.startswith('classifier.') else backbone).append(p)
    return torch.optim.AdamW([{'params':backbone,'lr':_cfg.BACKBONE_LR,'weight_decay':_cfg.WEIGHT_DECAY},
                              {'params':head,'lr':_cfg.HEAD_LR,'weight_decay':1e-4}])

def train_one_stage(model,train_loader,val_loader,criterion,ckpt_path,history_path):
    ckpt_path=Path(ckpt_path); history_path=Path(history_path)
    if ckpt_path.exists() and not _cfg.FORCE_RETRAIN:
        print('Reusing:',ckpt_path)
        model.load_state_dict(_cfg.safe_load(ckpt_path),strict=True); return model.to(_cfg.DEVICE)
    model=model.to(_cfg.DEVICE); opt=make_optimizer(model)
    steps_per_epoch=math.ceil(len(train_loader)/_cfg.GRAD_ACCUM_STEPS)
    total_steps=max(1,steps_per_epoch*_cfg.MAX_EPOCHS)
    sched=get_linear_schedule_with_warmup(opt,num_warmup_steps=max(1,int(.1*total_steps)),num_training_steps=total_steps)
    scaler=torch.amp.GradScaler('cuda',enabled=_cfg.AMP_ENABLED and _cfg.DEVICE.type=='cuda')
    best=-1e9; bad=0; history=[]
    for epoch in range(1,_cfg.MAX_EPOCHS+1):
        model.train(); opt.zero_grad(set_to_none=True); total=0.0; n_micro=0
        for i,batch in enumerate(train_loader):
            labels=batch['labels'].to(_cfg.DEVICE)
            with torch.autocast('cuda',dtype=torch.float16,enabled=_cfg.AMP_ENABLED and _cfg.DEVICE.type=='cuda'):
                logits=model(**_m_loaders.batch_inputs(batch)); loss=criterion(logits,labels)
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, batch {i}: {loss}')
            group_start=(i//_cfg.GRAD_ACCUM_STEPS)*_cfg.GRAD_ACCUM_STEPS
            group_size=min(_cfg.GRAD_ACCUM_STEPS,len(train_loader)-group_start)
            scaler.scale(loss/group_size).backward()
            if (i+1)%_cfg.GRAD_ACCUM_STEPS==0 or i+1==len(train_loader):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            total+=float(loss.detach().item()); n_micro+=1
        val=_m_model.evaluate_dense(model,val_loader); score=val['macro_f1']
        history.append({'epoch':epoch,'train_ce_loss':total/max(n_micro,1),'val_macro_f1':score,'val_accuracy':val['accuracy'],
                        'val_weighted_f1':val['weighted_f1'],'lr_backbone':opt.param_groups[0]['lr'],
                        'lr_head':opt.param_groups[1]['lr'],'selection_score':score})
        _cfg.write_csv_atomic(pd.DataFrame(history),history_path)
        print(f'[{_cfg.BACKBONE_KEY}/{_cfg.DATASET_KEY}] epoch {epoch:02d}/{_cfg.MAX_EPOCHS} | CE={history[-1]["train_ce_loss"]:.4f} | val Macro-F1={score:.5f}')
        if score>best+1e-6:
            best=score; bad=0; torch.save(model.state_dict(),ckpt_path)
        else:
            bad+=1
            if bad>=_cfg.EARLY_STOPPING_PATIENCE:
                print('Early stopping at epoch',epoch); break
    model.load_state_dict(_cfg.safe_load(ckpt_path),strict=True)
    return model
