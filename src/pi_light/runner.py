"""Pi Light: runner. Refactored from the supplied notebooks."""

from .config import display, pd, time, torch, traceback
from . import budget as _m_budget
from . import config as _cfg
from . import data as _m_data
from . import evaluation as _m_evaluation
from . import features as _m_features
from . import stages as _m_stages
from . import vocabulary as _m_vocabulary

def preflight():
    # PRE-FLIGHT – verify FLOPs-aware budget arithmetic before long training.
    # This specifically guards against the FP16 overflow that caused budget=NaN.

    _dummy_mask=torch.ones((2,_cfg.MAX_LEN),dtype=torch.long,device=_cfg.DEVICE)
    _dummy_probs=torch.full(
        (2,4,2),
        0.5,
        dtype=torch.float16 if _cfg.DEVICE.type=="cuda" else torch.float32,
        device=_cfg.DEVICE,
        requires_grad=True
    )

    class _DummyCostModel:
        hidden_size=256
        intermediate_size=1024
        num_layers=4

    _dummy_ratio=_m_budget.soft_flops_ratio(
        _dummy_probs,
        _dummy_mask,
        _DummyCostModel()
    )

    print("FLOPs pre-flight ratio:",_dummy_ratio.detach().cpu().numpy())
    print("dtype:",_dummy_ratio.dtype)

    assert torch.isfinite(_dummy_ratio).all(), "FLOPs ratio is not finite."
    assert _dummy_ratio.dtype==torch.float32, "FLOPs ratio must be FP32."
    assert torch.all((_dummy_ratio>=0)&(_dummy_ratio<=1)), "FLOPs ratio outside [0,1]."

    _dummy_ratio.mean().backward()
    assert _dummy_probs.grad is not None
    assert torch.isfinite(_dummy_probs.grad).all()

    print("✓ FP32 FLOPs-budget pre-flight passed.")

    del _dummy_mask,_dummy_probs,_dummy_ratio
    _cfg.cleanup_cuda()


def run_queue():
    pass  # runtime state is held in config
    # Mục 14 – Multi-dataset queue
    # Mỗi dataset hoàn tất + lưu kết quả trước khi sang dataset tiếp theo.

    queue_rows=[]
    all_final_rows=[]

    for queue_idx,dataset_key in enumerate(_cfg.DATASET_KEYS,1):
        print("\n\n"+"█"*110)
        print(
            f"QUEUE {queue_idx}/{len(_cfg.DATASET_KEYS)}",
            "|",dataset_key,
            "|",_cfg.BUDGET_MODE
        )
        print("█"*110)

        t0=time.time()

        try:
            _m_data.activate_dataset(
                dataset_key
            )
            _m_features.prepare_active_pi()

            # Save frozen difficulty / target-budget distribution before training.
            budget_profile,budget_profile_summary=_m_evaluation.save_budget_profile()

            _cfg.TRAIN_TOKEN_COUNTS=_m_vocabulary.token_counts(
                _cfg.split["train"]["text"]
            )

            print("\n[1/3] TRAIN FULL-VOCAB ADAPTIVE MODEL")
            base_raw,base_summary=_m_stages.train_base_stage()

            print("\n[2/3] TRAIN COMPACT WORDPIECE MODEL")
            compact_raw,compact_summary=_m_stages.train_compact_stage()

            print("\n[3/3] FINAL TEST")
            final_df,final_summary=_m_stages.final_test_stage()

            all_final_rows.append(
                final_df
            )

            queue_rows.append({
                "backbone":_cfg.BACKBONE_KEY,
                "model_name":_cfg.MODEL_NAME,
                "batch_protocol":_cfg.BATCH_PROTOCOL,
                "microbatch":_cfg.BATCH_SIZE,
                "grad_accum_steps":_cfg.GRAD_ACCUM_STEPS,
                "dataset":_cfg.DATASET_KEY,
                "dataset_name":_cfg.DATASET_NAME,
                "budget_mode":_cfg.BUDGET_MODE,
                "status":"completed",

                "macro_f1_mean":final_df["macro_f1"].mean(),
                "macro_f1_std":final_df["macro_f1"].std(),
                "accuracy_mean":final_df["accuracy"].mean(),

                "params_m_mean":final_df["params_m"].mean(),
                "param_reduction_mean":final_df["param_reduction_pct"].mean(),

                "active_ratio_mean":final_df["active_ratio"].mean(),
                "routing_flops_reduction_mean":final_df[
                    "routing_flops_reduction_pct"
                ].mean(),
                "flops_reduction_vs_original_full_mean":final_df[
                    "flops_reduction_vs_original_full_pct"
                ].mean(),

                "target_budget_mean":final_df["target_budget_mean"].mean(),
                "observed_budget_mean":final_df["observed_budget_mean"].mean(),
                "budget_mae_mean":final_df["budget_mae"].mean(),
                "difficulty_compute_corr_mean":final_df[
                    "difficulty_compute_corr"
                ].mean(),

                "latency_ms_mean":final_df["latency_ms"].mean(),
                "peak_vram_mb_mean":final_df["peak_vram_mb"].mean(),

                "elapsed_minutes":(
                    time.time()-t0
                )/60,
                "output_dir":str(_cfg.OUTPUT_DIR),
            })

        except Exception as e:
            _cfg.cleanup_cuda()

            error=f"{type(e).__name__}: {e}"

            print("\nFAILED:",dataset_key)
            print(error)
            traceback.print_exc()

            queue_rows.append({
                "dataset":dataset_key,
                "dataset_name":_cfg.DATASET_NAMES.get(
                    dataset_key,
                    dataset_key
                ),
                "budget_mode":_cfg.BUDGET_MODE,
                "status":"failed",
                "error":error,
                "elapsed_minutes":(
                    time.time()-t0
                )/60,
            })

            pd.DataFrame(queue_rows).to_csv(
                _cfg.OUTPUT_ROOT/"queue_status.csv",
                index=False
            )

            if not _cfg.CONTINUE_ON_ERROR:
                raise

            print(
                "CONTINUE_ON_ERROR=True -> sang dataset kế tiếp."
            )

        pd.DataFrame(queue_rows).to_csv(
            _cfg.OUTPUT_ROOT/"queue_status.csv",
            index=False
        )

        _cfg.cleanup_cuda()

    queue_status=pd.DataFrame(
        queue_rows
    )

    print("\n"+"="*110)
    print("ADAPTIVE PI-LIGHT QUEUE FINISHED")
    print("="*110)
    display(queue_status)

    if all_final_rows:
        all_final_df=pd.concat(
            all_final_rows,
            ignore_index=True
        )

        all_final_df.to_csv(
            _cfg.OUTPUT_ROOT
            /f"ALL_DATASETS_40D_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_test_raw.csv",
            index=False
        )

        all_summary=(
            all_final_df
            .groupby("dataset")
            .agg(
                macro_f1_mean=("macro_f1","mean"),
                macro_f1_std=("macro_f1","std"),

                accuracy_mean=("accuracy","mean"),
                accuracy_std=("accuracy","std"),

                params_m_mean=("params_m","mean"),
                param_reduction_mean=("param_reduction_pct","mean"),

                active_ratio_mean=("active_ratio","mean"),

                routing_flops_reduction_mean=(
                    "routing_flops_reduction_pct","mean"
                ),
                flops_reduction_vs_original_full_mean=(
                    "flops_reduction_vs_original_full_pct","mean"
                ),

                target_budget_mean=("target_budget_mean","mean"),
                observed_budget_mean=("observed_budget_mean","mean"),
                budget_mae_mean=("budget_mae","mean"),

                difficulty_compute_corr_mean=(
                    "difficulty_compute_corr","mean"
                ),
                target_compute_corr_mean=(
                    "target_compute_corr","mean"
                ),

                latency_ms_mean=("latency_ms","mean"),
                peak_vram_mb_mean=("peak_vram_mb","mean"),
            )
            .reset_index()
        )

        all_summary.to_csv(
            _cfg.OUTPUT_ROOT
            /f"ALL_DATASETS_40D_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_summary.csv",
            index=False
        )

        print("\nALL DATASETS SUMMARY")
        display(all_summary)
    return not any(row["status"]=="failed" for row in queue_rows)
