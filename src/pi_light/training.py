"""Pi Light: training. Refactored from the supplied notebooks."""

from .config import Path, get_linear_schedule_with_warmup, math, pd, torch
from . import budget as _m_budget
from . import config as _cfg
from . import evaluation as _m_evaluation

def temperature_at(epoch):
    t=(epoch-1)/max(1,_cfg.MAX_EPOCHS-1)
    return _cfg.TEMP_START+t*(_cfg.TEMP_END-_cfg.TEMP_START)

def make_optimizer(model):
    backbone,head,router=[],[],[]

    for name,p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("routers.") or name.startswith("pi_encoder."):
            router.append(p)
        elif name.startswith("classifier."):
            head.append(p)
        else:
            backbone.append(p)

    return torch.optim.AdamW([
        {"params":backbone,"lr":_cfg.BACKBONE_LR,"weight_decay":_cfg.WEIGHT_DECAY},
        {"params":head,"lr":_cfg.HEAD_LR,"weight_decay":1e-4},
        {"params":router,"lr":_cfg.ROUTER_LR,"weight_decay":1e-4}
    ])

def train_dynamic(
    model,
    train_loader,
    val_loader,
    criterion,
    save_path,
    history_path=None
):
    save_path=Path(save_path)
    history_path=Path(history_path) if history_path is not None else None

    if save_path.exists() and not _cfg.FORCE_RETRAIN:
        print("Load existing checkpoint:",save_path.name)
        model.load_state_dict(_cfg.safe_load(save_path))
        return model.to(_cfg.DEVICE)

    model=model.to(_cfg.DEVICE)
    opt=make_optimizer(model)

    total_steps=max(1,math.ceil(len(train_loader)/_cfg.GRAD_ACCUM_STEPS)*_cfg.MAX_EPOCHS)
    sched=get_linear_schedule_with_warmup(
        opt,
        num_warmup_steps=max(1,int(.1*total_steps)),
        num_training_steps=total_steps
    )
    scaler=torch.amp.GradScaler(
        "cuda",
        enabled=_cfg.DEVICE.type=="cuda"
    )

    best_score=-1e9
    bad=0
    history=[]

    for epoch in range(1,_cfg.MAX_EPOCHS+1):
        model.train()
        temp=temperature_at(epoch)

        total=0.0
        cls_sum=0.0
        budget_sum=0.0
        soft_compute_sum=0.0
        target_sum=0.0
        n_batches=0

        opt.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(train_loader):
            y=batch["labels"].to(_cfg.DEVICE)
            inputs=_m_budget.batch_inputs(batch)

            # Neural forward can safely use mixed precision.
            with torch.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=_cfg.DEVICE.type=="cuda"
            ):
                logits,probs,_=model(
                    **inputs,
                    temperature=temp,
                    threshold=_cfg.HARD_THRESHOLD,
                    hard_skip=False,
                    return_route=True
                )
                cls_loss=criterion(logits,y)

            # --------------------------------------------------
            # Budget path MUST be FLOAT32.
            # FP16 FLOPs arithmetic overflows (~1e7-1e8 values).
            # --------------------------------------------------
            target_budget=_m_budget.target_budget_from_pi(
                inputs["pi_features"].float()
            ).float()

            if _cfg.BUDGET_MODE=="pi_adaptive_flops":
                compute_ratio=_m_budget.soft_flops_ratio(
                    probs,
                    inputs["attention_mask"],
                    model
                )
            else:
                compute_ratio=probs.float().mean(dim=(1,2))

            if not torch.isfinite(target_budget).all():
                raise FloatingPointError(
                    f"Non-finite target_budget detected: "
                    f"{target_budget.detach().cpu().numpy()}"
                )

            if not torch.isfinite(compute_ratio).all():
                raise FloatingPointError(
                    f"Non-finite compute_ratio detected. "
                    f"probs finite={bool(torch.isfinite(probs).all())}"
                )

            budget_loss=(
                (compute_ratio-target_budget).pow(2)
            ).mean()

            if not torch.isfinite(budget_loss):
                raise FloatingPointError(
                    f"Non-finite budget_loss detected: {budget_loss.item()}"
                )

            loss=cls_loss.float()+_cfg.LAMBDA_BUDGET*budget_loss

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite total loss: "
                    f"CE={cls_loss.item()}, budget={budget_loss.item()}"
                )

            group_start=(batch_idx//_cfg.GRAD_ACCUM_STEPS)*_cfg.GRAD_ACCUM_STEPS
            group_size=min(_cfg.GRAD_ACCUM_STEPS,len(train_loader)-group_start)
            scaler.scale(loss/group_size).backward()
            if (batch_idx+1)%_cfg.GRAD_ACCUM_STEPS==0 or batch_idx+1==len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)

            total+=float(loss.item())
            cls_sum+=float(cls_loss.item())
            budget_sum+=float(budget_loss.item())
            soft_compute_sum+=float(compute_ratio.detach().mean().item())
            target_sum+=float(target_budget.detach().mean().item())
            n_batches+=1

        val=_m_evaluation.evaluate_dynamic(
            model,
            val_loader
        )

        # Selection rewards Macro-F1 and penalizes mismatch to each sample's budget.
        score=(
            val["macro_f1"]
            -_cfg.SELECTION_BUDGET_PENALTY*val["budget_mae"]
        )

        epoch_row={
            "epoch":epoch,
            "temperature":temp,
            "train_loss":total/max(n_batches,1),
            "train_cls_loss":cls_sum/max(n_batches,1),
            "train_budget_loss":budget_sum/max(n_batches,1),
            "train_soft_compute_ratio":soft_compute_sum/max(n_batches,1),
            "train_target_budget":target_sum/max(n_batches,1),

            "val_macro_f1":val["macro_f1"],
            "val_accuracy":val["accuracy"],
            "val_macro_precision":val["macro_precision"],
            "val_macro_recall":val["macro_recall"],

            "val_active_ratio":val["active_ratio"],
            "val_attn_active_ratio":val["attn_active_ratio"],
            "val_ffn_active_ratio":val["ffn_active_ratio"],
            "val_flops_ratio":val["transformer_flops_ratio"],

            "val_target_budget_mean":val["target_budget_mean"],
            "val_observed_budget_mean":val["observed_budget_mean"],
            "val_budget_mae":val["budget_mae"],
            "val_budget_rmse":val["budget_rmse"],
            "val_difficulty_compute_corr":val["difficulty_compute_corr"],
            "selection_score":score,
        }
        history.append(epoch_row)

        if history_path is not None:
            pd.DataFrame(history).to_csv(
                history_path,
                index=False
            )

        print(
            f"{epoch:02d}/{_cfg.MAX_EPOCHS} | T={temp:.3f} | "
            f"loss={epoch_row['train_loss']:.4f} | "
            f"CE={epoch_row['train_cls_loss']:.4f} | "
            f"budget={epoch_row['train_budget_loss']:.5f} | "
            f"target={epoch_row['train_target_budget']:.3f} | "
            f"softC={epoch_row['train_soft_compute_ratio']:.3f} | "
            f"valF1={val['macro_f1']:.6f} | "
            f"hardFLOPs={val['transformer_flops_ratio']:.3f} | "
            f"B-MAE={val['budget_mae']:.3f}"
        )

        if score>best_score+1e-6:
            best_score=score
            bad=0
            torch.save(
                model.state_dict(),
                save_path
            )
        else:
            bad+=1
            if bad>=_cfg.EARLY_STOPPING_PATIENCE:
                print("Early stopping.")
                break

    model.load_state_dict(
        _cfg.safe_load(save_path)
    )
    return model
