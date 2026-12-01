"""Pi Light: stages. Refactored from the supplied notebooks."""

from .config import display, np, pd
from . import compact as _m_compact
from . import config as _cfg
from . import evaluation as _m_evaluation
from . import features as _m_features
from . import loaders as _m_loaders
from . import model as _m_model
from . import training as _m_training
from . import vocabulary as _m_vocabulary

# Mục 9 – Train full-vocab PI-guided router với adaptive compute budget

def train_base_stage():
    rows=[]

    for seed in _cfg.SEEDS:
        print("\n"+"="*90)
        print(
            _cfg.DATASET_KEY.upper(),
            "| BASE PI40",
            "|",_cfg.BUDGET_MODE,
            "| seed",seed
        )
        print("="*90)

        _cfg.set_seed(seed)
        L=_m_loaders.make_loaders(_cfg.tokenizer)
        criterion=_m_loaders.make_criterion(
            _cfg.split["train"]["y"]
        )

        ckpt=_cfg.OUTPUT_DIR/f"base_seed{seed}_{_cfg.BUDGET_MODE}_pi40.pt"
        history_path=_cfg.OUTPUT_DIR/f"base_seed{seed}_{_cfg.BUDGET_MODE}_history.csv"

        model=_m_model.AdaptivePruningBERT()
        model=_m_training.train_dynamic(
            model,
            L["train"],
            L["val"],
            criterion,
            ckpt,
            history_path
        )

        val,details=_m_evaluation.evaluate_dynamic(
            model,
            L["val"],
            return_details=True
        )

        details.to_csv(
            _cfg.OUTPUT_DIR/f"base_seed{seed}_{_cfg.BUDGET_MODE}_val_routes.csv",
            index=False
        )

        row={
            "backbone":_cfg.BACKBONE_KEY,
            "model_name":_cfg.MODEL_NAME,
            "batch_protocol":_cfg.BATCH_PROTOCOL,
            "microbatch":_cfg.BATCH_SIZE,
            "grad_accum_steps":_cfg.GRAD_ACCUM_STEPS,
            "dataset":_cfg.DATASET_KEY,
            "dataset_name":_cfg.DATASET_NAME,
            "budget_mode":_cfg.BUDGET_MODE,
            "pi_dim":_m_features.PI_DIM,
            "seed":seed,

            "val_macro_f1":val["macro_f1"],
            "val_accuracy":val["accuracy"],
            "val_macro_precision":val["macro_precision"],
            "val_macro_recall":val["macro_recall"],

            "val_f1_neg":val["f1_neg"],
            "val_f1_neu":val["f1_neu"],
            "val_f1_pos":val["f1_pos"],

            "params_m":_cfg.params_m(model),

            "active_ratio":val["active_ratio"],
            "attn_active_ratio":val["attn_active_ratio"],
            "ffn_active_ratio":val["ffn_active_ratio"],

            "routing_flops_ratio":val["transformer_flops_ratio"],
            "routing_flops_reduction_pct":val["transformer_flops_reduction_pct"],

            "difficulty_mean":val["difficulty_mean"],
            "target_budget_mean":val["target_budget_mean"],
            "observed_budget_mean":val["observed_budget_mean"],
            "budget_mae":val["budget_mae"],
            "budget_rmse":val["budget_rmse"],
            "difficulty_compute_corr":val["difficulty_compute_corr"],
            "target_compute_corr":val["target_compute_corr"],
        }
        rows.append(row)

        pd.DataFrame(rows).to_csv(
            _cfg.OUTPUT_DIR/f"base_{_cfg.BUDGET_MODE}_validation_raw.csv",
            index=False
        )

        print("BASE VAL RESULT seed",seed)
        display(pd.DataFrame([row]))

        del model,L,criterion
        _cfg.cleanup_cuda()

    raw=pd.DataFrame(rows)

    metrics=[
        "val_macro_f1","val_accuracy",
        "val_macro_precision","val_macro_recall",
        "val_f1_neg","val_f1_neu","val_f1_pos",
        "params_m",
        "active_ratio","attn_active_ratio","ffn_active_ratio",
        "routing_flops_ratio","routing_flops_reduction_pct",
        "difficulty_mean","target_budget_mean","observed_budget_mean",
        "budget_mae","budget_rmse",
        "difficulty_compute_corr","target_compute_corr",
    ]

    summary=_m_evaluation.summary_table(raw,metrics)

    raw.to_csv(
        _cfg.OUTPUT_DIR/f"base_{_cfg.BUDGET_MODE}_validation_raw.csv",
        index=False
    )
    summary.to_csv(
        _cfg.OUTPUT_DIR/f"base_{_cfg.BUDGET_MODE}_validation_summary.csv",
        index=False
    )

    print("\nBASE VALIDATION SUMMARY:",_cfg.DATASET_KEY)
    display(raw)
    display(summary)

    return raw,summary

# Mục 12 – Train compact K=4000 với adaptive compute budget

def train_compact_stage():
    rows=[]

    for seed in _cfg.SEEDS:
        print("\n"+"="*90)
        print(
            _cfg.DATASET_KEY.upper(),
            "| COMPACT PI40",
            "|",_cfg.BUDGET_MODE,
            "| seed",seed,
            "| K",_cfg.VOCAB_BUDGET
        )
        print("="*90)

        _cfg.set_seed(seed)

        keep_path=_cfg.OUTPUT_DIR/f"keep_seed{seed}_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_pi40.npy"
        compact_ckpt=_cfg.OUTPUT_DIR/f"compact_seed{seed}_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_pi40.pt"
        history_path=_cfg.OUTPUT_DIR/f"compact_seed{seed}_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_history.csv"

        if (
            keep_path.exists()
            and compact_ckpt.exists()
            and not _cfg.FORCE_RETRAIN
        ):
            keep_ids=np.load(keep_path)
            print(
                "Resume compact assets:",
                keep_path.name,
                compact_ckpt.name
            )
        else:
            score=_m_vocabulary.build_vocab_score(seed)
            keep_ids=_m_vocabulary.select_vocab(
                score,
                _cfg.VOCAB_BUDGET
            )
            np.save(
                keep_path,
                keep_ids
            )

        compact_tok=_m_compact.build_compact_tokenizer(
            seed,
            keep_ids
        )
        stats=_m_compact.tokenization_stats(
            compact_tok,
            _cfg.split["val"]["text"]
        )

        L=_m_compact.make_wp_loaders(
            compact_tok
        )
        criterion=_m_loaders.make_criterion(
            _cfg.split["train"]["y"]
        )

        model=_m_compact.build_compact_model(
            seed,
            keep_ids,
            compact_tok
        )

        before=model.full_params_m
        after=_cfg.params_m(model)

        model=_m_training.train_dynamic(
            model,
            L["train"],
            L["val"],
            criterion,
            compact_ckpt,
            history_path
        )

        val,details=_m_evaluation.evaluate_dynamic(
            model,
            L["val"],
            return_details=True
        )

        details.to_csv(
            _cfg.OUTPUT_DIR/f"compact_seed{seed}_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_val_routes.csv",
            index=False
        )

        abs_ratio,abs_reduction=_m_compact.evaluate_compact_vs_original_full(
            model,
            L["val"],
            _cfg.split["val"]["text"]
        )

        row={
            "backbone":_cfg.BACKBONE_KEY,
            "model_name":_cfg.MODEL_NAME,
            "batch_protocol":_cfg.BATCH_PROTOCOL,
            "microbatch":_cfg.BATCH_SIZE,
            "grad_accum_steps":_cfg.GRAD_ACCUM_STEPS,
            "dataset":_cfg.DATASET_KEY,
            "dataset_name":_cfg.DATASET_NAME,
            "budget_mode":_cfg.BUDGET_MODE,
            "pi_dim":_m_features.PI_DIM,
            "seed":seed,
            "vocab_budget":_cfg.VOCAB_BUDGET,

            "val_macro_f1":val["macro_f1"],
            "val_accuracy":val["accuracy"],
            "val_macro_precision":val["macro_precision"],
            "val_macro_recall":val["macro_recall"],

            "val_f1_neg":val["f1_neg"],
            "val_f1_neu":val["f1_neu"],
            "val_f1_pos":val["f1_pos"],

            "params_m":after,
            "param_reduction_pct":(
                1-after/before
            )*100,

            "unk_pct":stats["unk_pct"],
            "length_ratio":stats["length_ratio"],
            "over_max_compact_pct":stats["over_max_compact"]*100,

            "active_ratio":val["active_ratio"],
            "attn_active_ratio":val["attn_active_ratio"],
            "ffn_active_ratio":val["ffn_active_ratio"],

            "routing_flops_ratio":val["transformer_flops_ratio"],
            "routing_flops_reduction_pct":val["transformer_flops_reduction_pct"],

            "flops_ratio_vs_original_full":abs_ratio,
            "flops_reduction_vs_original_full_pct":abs_reduction,

            "difficulty_mean":val["difficulty_mean"],
            "target_budget_mean":val["target_budget_mean"],
            "observed_budget_mean":val["observed_budget_mean"],
            "budget_mae":val["budget_mae"],
            "budget_rmse":val["budget_rmse"],
            "difficulty_compute_corr":val["difficulty_compute_corr"],
            "target_compute_corr":val["target_compute_corr"],
        }
        rows.append(row)

        pd.DataFrame(rows).to_csv(
            _cfg.OUTPUT_DIR/f"compact_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_validation_raw.csv",
            index=False
        )

        print("COMPACT VAL RESULT seed",seed)
        display(pd.DataFrame([row]))

        del model,L,criterion,compact_tok
        _cfg.cleanup_cuda()

    raw=pd.DataFrame(rows)

    metrics=[
        "val_macro_f1","val_accuracy",
        "val_macro_precision","val_macro_recall",
        "val_f1_neg","val_f1_neu","val_f1_pos",
        "params_m","param_reduction_pct",
        "unk_pct","length_ratio","over_max_compact_pct",
        "active_ratio","attn_active_ratio","ffn_active_ratio",
        "routing_flops_ratio","routing_flops_reduction_pct",
        "flops_ratio_vs_original_full",
        "flops_reduction_vs_original_full_pct",
        "difficulty_mean","target_budget_mean","observed_budget_mean",
        "budget_mae","budget_rmse",
        "difficulty_compute_corr","target_compute_corr",
    ]

    summary=_m_evaluation.summary_table(raw,metrics)

    raw.to_csv(
        _cfg.OUTPUT_DIR/f"compact_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_validation_raw.csv",
        index=False
    )
    summary.to_csv(
        _cfg.OUTPUT_DIR/f"compact_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_validation_summary.csv",
        index=False
    )

    print("\nCOMPACT VALIDATION SUMMARY:",_cfg.DATASET_KEY)
    display(raw)
    display(summary)

    return raw,summary

# Mục 13 – Final test
# Lưu classification + efficiency + adaptive-budget diagnostics.

def final_test_stage():
    rows=[]
    progressive_path=(
        _cfg.OUTPUT_DIR
        /f"pi_light_40D_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_test_raw.csv"
    )

    for seed in _cfg.SEEDS:
        print("\n"+"-"*90)
        print(
            _cfg.DATASET_KEY.upper(),
            "| FINAL TEST",
            "|",_cfg.BUDGET_MODE,
            "| seed",seed
        )
        print("-"*90)

        keep_ids=np.load(
            _cfg.OUTPUT_DIR
            /f"keep_seed{seed}_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_pi40.npy"
        )

        compact_tok=_m_compact.build_compact_tokenizer(
            seed,
            keep_ids
        )
        L=_m_compact.make_wp_loaders(
            compact_tok
        )

        model=_m_compact.build_compact_model(
            seed,
            keep_ids,
            compact_tok
        ).to(_cfg.DEVICE)

        model.load_state_dict(
            _cfg.safe_load(
                _cfg.OUTPUT_DIR
                /f"compact_seed{seed}_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_pi40.pt"
            )
        )

        test,route_details=_m_evaluation.evaluate_dynamic(
            model,
            L["test"],
            return_details=True
        )

        lat,vram=_m_evaluation.benchmark_dynamic(
            model,
            L["latency"]
        )

        stats=_m_compact.tokenization_stats(
            compact_tok,
            _cfg.split["test"]["text"]
        )

        abs_ratio,abs_reduction=_m_compact.evaluate_compact_vs_original_full(
            model,
            L["test"],
            _cfg.split["test"]["text"]
        )

        # ------------------------------------------------------
        # Per-sample prediction + routing evidence
        # ------------------------------------------------------
        sample_df=_cfg.split["test"]["df"].copy().reset_index(drop=True)
        route_details=route_details.reset_index(drop=True)

        sample_df=pd.concat(
            [sample_df,route_details],
            axis=1
        )

        sample_df["true_label"]=[
            _cfg.CLASS_NAMES[int(x)]
            for x in sample_df["y_true"]
        ]
        sample_df["pred_label"]=[
            _cfg.CLASS_NAMES[int(x)]
            for x in sample_df["y_pred"]
        ]

        sample_df.to_csv(
            _cfg.OUTPUT_DIR
            /f"seed{seed}_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_test_predictions_routes.csv",
            index=False
        )

        row={
            "backbone":_cfg.BACKBONE_KEY,
            "model_name":_cfg.MODEL_NAME,
            "batch_protocol":_cfg.BATCH_PROTOCOL,
            "microbatch":_cfg.BATCH_SIZE,
            "grad_accum_steps":_cfg.GRAD_ACCUM_STEPS,
            "dataset":_cfg.DATASET_KEY,
            "dataset_name":_cfg.DATASET_NAME,
            "budget_mode":_cfg.BUDGET_MODE,
            "pi_dim":_m_features.PI_DIM,
            "seed":seed,
            "vocab_budget":_cfg.VOCAB_BUDGET,

            # Classification
            "macro_f1":test["macro_f1"],
            "accuracy":test["accuracy"],
            "macro_precision":test["macro_precision"],
            "macro_recall":test["macro_recall"],

            "precision_neg":test["precision_neg"],
            "precision_neu":test["precision_neu"],
            "precision_pos":test["precision_pos"],

            "recall_neg":test["recall_neg"],
            "recall_neu":test["recall_neu"],
            "recall_pos":test["recall_pos"],

            "f1_neg":test["f1_neg"],
            "f1_neu":test["f1_neu"],
            "f1_pos":test["f1_pos"],

            # Params/vocabulary
            "params_m":_cfg.params_m(model),
            "param_reduction_pct":(
                1-_cfg.params_m(model)/model.full_params_m
            )*100,

            "unk_pct":stats["unk_pct"],
            "length_ratio":stats["length_ratio"],
            "over_max_compact_pct":stats["over_max_compact"]*100,

            # Actual routing
            "active_ratio":test["active_ratio"],
            "attn_active_ratio":test["attn_active_ratio"],
            "ffn_active_ratio":test["ffn_active_ratio"],

            "routing_flops_ratio":test["transformer_flops_ratio"],
            "routing_flops_reduction_pct":test["transformer_flops_reduction_pct"],

            # Combined compact-tokenizer + routing FLOPs
            "flops_ratio_vs_original_full":abs_ratio,
            "flops_reduction_vs_original_full_pct":abs_reduction,

            # Adaptive-budget evidence
            "difficulty_mean":test["difficulty_mean"],
            "difficulty_std":test["difficulty_std"],
            "difficulty_min":test["difficulty_min"],
            "difficulty_max":test["difficulty_max"],

            "target_budget_mean":test["target_budget_mean"],
            "target_budget_std":test["target_budget_std"],
            "target_budget_min":test["target_budget_min"],
            "target_budget_max":test["target_budget_max"],

            "observed_budget_mean":test["observed_budget_mean"],
            "budget_mae":test["budget_mae"],
            "budget_rmse":test["budget_rmse"],
            "difficulty_compute_corr":test["difficulty_compute_corr"],
            "target_compute_corr":test["target_compute_corr"],

            # Runtime
            "latency_ms":lat,
            "peak_vram_mb":vram,
            "n_test":len(route_details),
        }
        rows.append(row)

        # Save after EACH seed.
        pd.DataFrame(rows).to_csv(
            progressive_path,
            index=False
        )

        print("\nRESULT seed",seed)
        display(pd.DataFrame([row]))

        del model,L,compact_tok
        _cfg.cleanup_cuda()

    raw=pd.DataFrame(rows)

    metrics=[
        "macro_f1","accuracy",
        "macro_precision","macro_recall",

        "precision_neg","precision_neu","precision_pos",
        "recall_neg","recall_neu","recall_pos",
        "f1_neg","f1_neu","f1_pos",

        "params_m","param_reduction_pct",
        "unk_pct","length_ratio","over_max_compact_pct",

        "active_ratio","attn_active_ratio","ffn_active_ratio",
        "routing_flops_ratio","routing_flops_reduction_pct",
        "flops_ratio_vs_original_full",
        "flops_reduction_vs_original_full_pct",

        "difficulty_mean","difficulty_std",
        "target_budget_mean","target_budget_std",
        "observed_budget_mean",
        "budget_mae","budget_rmse",
        "difficulty_compute_corr","target_compute_corr",

        "latency_ms","peak_vram_mb","n_test",
    ]

    summary=_m_evaluation.summary_table(
        raw,
        metrics
    )

    raw.to_csv(
        progressive_path,
        index=False
    )
    summary.to_csv(
        _cfg.OUTPUT_DIR
        /f"pi_light_40D_k{_cfg.VOCAB_BUDGET}_{_cfg.BUDGET_MODE}_test_summary.csv",
        index=False
    )

    print("\n"+"="*100)
    print(
        "FINAL DATASET RESULT:",
        _cfg.DATASET_NAME,
        "|",
        _cfg.BUDGET_MODE
    )
    print("="*100)
    display(raw)
    display(summary)

    return raw,summary
