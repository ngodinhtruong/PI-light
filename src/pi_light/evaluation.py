"""Pi Light: evaluation. Refactored from the supplied notebooks."""

from .config import display, np, pd, time, torch
from . import budget as _m_budget
from . import config as _cfg

@torch.no_grad()
def evaluate_dynamic(model,loader,threshold=_cfg.HARD_THRESHOLD,return_details=False):
    model.eval()

    ys=[]
    ps=[]
    prob_rows=[]

    gate_list=[]
    flops_ratios=[]
    observed_budget_ratios=[]
    target_budgets=[]
    difficulties=[]
    detail_rows=[]

    sample_idx=0

    for batch in loader:
        inputs=_m_budget.batch_inputs(batch)

        with torch.autocast(
            "cuda",
            dtype=torch.float16,
            enabled=_cfg.DEVICE.type=="cuda"
        ):
            logits,_,hard=model(
                **inputs,
                temperature=_cfg.TEMP_END,
                threshold=threshold,
                hard_skip=True,
                return_route=True
            )

        probs_cls=torch.softmax(logits.float(),dim=1)
        pred=logits.argmax(1)

        y_batch=batch["labels"].numpy()
        p_batch=pred.cpu().numpy()

        ys.extend(y_batch.tolist())
        ps.extend(p_batch.tolist())
        prob_rows.extend(probs_cls.cpu().numpy().tolist())

        hard_f=hard.detach().float()
        gates=hard_f[0].cpu().numpy()
        gate_list.append(gates)

        attn_mask=inputs["attention_mask"]
        pi_batch=inputs["pi_features"]

        actual_flops=_m_budget.hard_flops_ratio(
            hard_f,
            attn_mask,
            model
        )
        observed=_m_budget.budget_observed_ratio(
            hard_f,
            attn_mask,
            model
        )
        target=_m_budget.target_budget_from_pi(pi_batch)
        diff=_m_budget.pi_difficulty(pi_batch)

        flops_ratios.extend(actual_flops.float().cpu().numpy().tolist())
        observed_budget_ratios.extend(observed.float().cpu().numpy().tolist())
        target_budgets.extend(target.float().cpu().numpy().tolist())
        difficulties.extend(diff.float().cpu().numpy().tolist())

        if return_details:
            for b in range(len(y_batch)):
                g=hard_f[b].cpu().numpy()
                detail_rows.append({
                    "sample_index":sample_idx,
                    "y_true":int(y_batch[b]),
                    "y_pred":int(p_batch[b]),
                    "prob_negative":float(probs_cls[b,0].cpu()),
                    "prob_neutral":float(probs_cls[b,1].cpu()),
                    "prob_positive":float(probs_cls[b,2].cpu()),
                    "difficulty":float(diff[b].cpu()),
                    "target_budget":float(target[b].cpu()),
                    "observed_budget_ratio":float(observed[b].cpu()),
                    "realized_flops_ratio":float(actual_flops[b].cpu()),
                    "realized_flops_reduction_pct":float((1-actual_flops[b].cpu())*100),
                    "active_ratio":float(g.mean()),
                    "attn_active_ratio":float(g[:,0].mean()),
                    "ffn_active_ratio":float(g[:,1].mean()),
                    "gate_pattern":"|".join(
                        f"{int(a)}{int(f)}" for a,f in g
                    ),
                })
                sample_idx+=1

    gates=np.stack(gate_list)
    flops_ratios=np.asarray(flops_ratios,dtype=float)
    observed_budget_ratios=np.asarray(observed_budget_ratios,dtype=float)
    target_budgets=np.asarray(target_budgets,dtype=float)
    difficulties=np.asarray(difficulties,dtype=float)

    out=_m_budget.metric_dict(ys,ps)

    budget_error=observed_budget_ratios-target_budgets

    out.update({
        "active_ratio":float(gates.mean()),
        "attn_active_ratio":float(gates[:,:,0].mean()),
        "ffn_active_ratio":float(gates[:,:,1].mean()),

        "transformer_flops_ratio":float(np.mean(flops_ratios)),
        "transformer_flops_reduction_pct":float((1-np.mean(flops_ratios))*100),

        "difficulty_mean":float(np.mean(difficulties)),
        "difficulty_std":float(np.std(difficulties)),
        "difficulty_min":float(np.min(difficulties)),
        "difficulty_max":float(np.max(difficulties)),

        "target_budget_mean":float(np.mean(target_budgets)),
        "target_budget_std":float(np.std(target_budgets)),
        "target_budget_min":float(np.min(target_budgets)),
        "target_budget_max":float(np.max(target_budgets)),

        "observed_budget_mean":float(np.mean(observed_budget_ratios)),
        "budget_mae":float(np.mean(np.abs(budget_error))),
        "budget_rmse":float(np.sqrt(np.mean(budget_error**2))),

        "difficulty_compute_corr":_m_budget._safe_corr(difficulties,flops_ratios),
        "target_compute_corr":_m_budget._safe_corr(target_budgets,flops_ratios),
    })

    if return_details:
        return out,pd.DataFrame(detail_rows)
    return out

@torch.no_grad()
def benchmark_dynamic(
    model,
    loader,
    threshold=_cfg.HARD_THRESHOLD,
    max_samples=_cfg.LATENCY_SAMPLES
):
    if _cfg.DEVICE.type!="cuda":
        return np.nan,np.nan

    model.eval()
    batches=[]

    for batch in loader:
        batches.append(batch)
        if len(batches)>=max_samples:
            break

    if not batches:
        return np.nan,np.nan

    for batch in batches[:10]:
        with torch.autocast("cuda",dtype=torch.float16):
            _=model(
                **_m_budget.batch_inputs(batch),
                temperature=_cfg.TEMP_END,
                threshold=threshold,
                hard_skip=True
            )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter()

    for batch in batches:
        with torch.autocast("cuda",dtype=torch.float16):
            _=model(
                **_m_budget.batch_inputs(batch),
                temperature=_cfg.TEMP_END,
                threshold=threshold,
                hard_skip=True
            )

    torch.cuda.synchronize()
    latency=(time.perf_counter()-t0)*1000/len(batches)
    vram=torch.cuda.max_memory_allocated()/1024**2
    return float(latency),float(vram)

def save_budget_profile():
    rows=[]

    for part in ["train","val","test"]:
        arr=torch.tensor(
            _cfg.pi[part],
            dtype=torch.float32
        )

        with torch.no_grad():
            d=_m_budget.pi_difficulty(arr).cpu().numpy()
            b=_m_budget.target_budget_from_pi(arr).cpu().numpy()

        nonzero=(np.abs(_cfg.pi[part]).sum(axis=1)>0)

        for i in range(len(arr)):
            rows.append({
                "split":part,
                "sample_index":i,
                "difficulty":float(d[i]),
                "target_budget":float(b[i]),
                "has_any_pi":int(nonzero[i]),
            })

    profile=pd.DataFrame(rows)
    profile.to_csv(
        _cfg.OUTPUT_DIR/f"budget_profile_{_cfg.BUDGET_MODE}.csv",
        index=False
    )

    summary=(
        profile.groupby("split")
        .agg(
            difficulty_mean=("difficulty","mean"),
            difficulty_std=("difficulty","std"),
            difficulty_min=("difficulty","min"),
            difficulty_max=("difficulty","max"),
            target_budget_mean=("target_budget","mean"),
            target_budget_std=("target_budget","std"),
            target_budget_min=("target_budget","min"),
            target_budget_max=("target_budget","max"),
            pi_coverage=("has_any_pi","mean"),
        )
        .reset_index()
    )

    summary.to_csv(
        _cfg.OUTPUT_DIR/f"budget_profile_{_cfg.BUDGET_MODE}_summary.csv",
        index=False
    )

    print("\nBudget profile:")
    display(summary)
    return profile,summary

def summary_table(raw_df,metrics):
    return pd.DataFrame({
        "dataset":_cfg.DATASET_KEY,
        "budget_mode":_cfg.BUDGET_MODE,
        "metric":metrics,
        "mean":[raw_df[m].mean() for m in metrics],
        "std":[raw_df[m].std() for m in metrics],
    })

# Lightweight internal sanity checks.
