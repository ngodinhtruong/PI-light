"""Recent Baselines: runner. Refactored from the supplied notebooks."""

from .config import display, json, load_financial_dataset, np, pd, time, traceback
from . import apt as _m_apt
from . import ceebert as _m_ceebert
from . import common as _m_common
from . import config as _cfg
from . import dense as _m_dense
from . import ig_pruning as _m_ig_pruning
from . import pickybpe as _m_pickybpe

# ============================================================
# 6. Per-method runner – train/evaluate one method on one dataset
# ============================================================
def _reference_params():
    pass  # runtime state is held in config
    if _cfg.FULL_REF_PARAMS_M is None:
        m=_m_dense.BertMiniClassifier(); _cfg.FULL_REF_PARAMS_M=_cfg.params_m(m); del m
    return _cfg.FULL_REF_PARAMS_M

def _common_row(method,seed,metrics,model,latency,vram,param_ref,extra=None):
    flops_ratio=metrics.get("flops_ratio_vs_original_full",1.0)
    flops_red=metrics.get("flops_reduction_vs_original_full_pct",0.0)
    row={"method":method,"method_name":_cfg.METHOD_NAMES[method],"dataset":_cfg.DATASET_KEY,"dataset_name":_cfg.DATASET_NAME,"seed":seed,
         **{k:metrics.get(k,np.nan) for k in ["macro_f1","accuracy","macro_precision","macro_recall","precision_neg","precision_neu","precision_pos","recall_neg","recall_neu","recall_pos","f1_neg","f1_neu","f1_pos"]},
         "params_m":_cfg.params_m(model),"param_reduction_pct":100*(1-_cfg.params_m(model)/param_ref),
         "vocab_size":_cfg.ORIGINAL_VOCAB_SIZE,"vocab_budget":_cfg.ORIGINAL_VOCAB_SIZE,"vocab_reduction_pct":0.0,
         "unk_pct":np.nan,"length_ratio":1.0,"over_max_compact_pct":np.nan,
         "active_ratio":metrics.get("active_ratio",1.0),"attn_active_ratio":metrics.get("attn_active_ratio",1.0),"ffn_active_ratio":metrics.get("ffn_active_ratio",1.0),
         "routing_flops_ratio":flops_ratio if method in {"ceebert_adapted","ig_pruning_adapted"} else np.nan,
         "routing_flops_reduction_pct":flops_red if method in {"ceebert_adapted","ig_pruning_adapted"} else np.nan,
         "flops_ratio_vs_original_full":flops_ratio,"flops_reduction_vs_original_full_pct":flops_red,
         # PI-Light-only adaptive-budget fields are kept for schema compatibility.
         "difficulty_mean":np.nan,"difficulty_std":np.nan,"target_budget_mean":np.nan,"target_budget_std":np.nan,
         "observed_budget_mean":np.nan,"budget_mae":np.nan,"budget_rmse":np.nan,"difficulty_compute_corr":np.nan,"target_compute_corr":np.nan,
         "latency_ms":latency,"peak_vram_mb":vram,"n_test":len(_cfg.split["test"]["y"])}
    if extra: row.update(extra)
    return row

def run_full_seed(seed,method_dir):
    _cfg.set_seed(seed); L=_m_common.make_original_loaders(); criterion=_m_common.make_criterion(_cfg.split["train"]["y"]); model=_m_dense.BertMiniClassifier()
    ckpt=method_dir/f"seed{seed}.pt"; hist=method_dir/f"seed{seed}_history.csv"; model=_m_dense.train_dense(model,L["train"],L["val"],criterion,ckpt,hist)
    test,y,p,probs=_m_dense.evaluate_dense(model,L["test"],True); test.update({"active_ratio":1.,"attn_active_ratio":1.,"ffn_active_ratio":1.,"flops_ratio_vs_original_full":1.,"flops_reduction_vs_original_full_pct":0.})
    lat,vram=_m_common.benchmark_callable(lambda b:model(**_m_common.batch_inputs(b)),L["latency"])
    _m_common.save_predictions(_cfg.split["test"]["df"],y,p,probs,method_dir/f"seed{seed}_test_predictions.csv"); _m_common.save_confusion(y,p,method_dir/f"seed{seed}_confusion_matrix.csv")
    return _common_row(_cfg.METHOD_KEY,seed,test,model,lat,vram,_reference_params()),model

def run_ceebert_seed(seed,method_dir):
    _cfg.set_seed(seed); L=_m_common.make_original_loaders(); criterion=_m_common.make_criterion(_cfg.split["train"]["y"]); model=_m_ceebert.CeeBertMini()
    ckpt=method_dir/f"seed{seed}.pt"; hist=method_dir/f"seed{seed}_history.csv"; model=_m_ceebert.train_ceebert(model,L["train"],L["val"],criterion,ckpt,hist)
    threshold,tab=_m_ceebert.select_cee_threshold(model,L["val"]); tab.to_csv(method_dir/f"seed{seed}_threshold_search.csv",index=False)
    test,y,p,probs,depths=_m_ceebert.eval_ceebert(model,L["test"],threshold,True)
    lat,vram=_m_common.benchmark_callable(lambda b:model.forward_early_exit(**_m_common.batch_inputs(b),threshold=threshold)[0],L["latency"])
    _m_common.save_predictions(_cfg.split["test"]["df"],y,p,probs,method_dir/f"seed{seed}_test_predictions.csv",{"exit_layer":depths}); _m_common.save_confusion(y,p,method_dir/f"seed{seed}_confusion_matrix.csv")
    extra={"cee_threshold":threshold,"exit_layer_mean":test["exit_layer_mean"],"exit_layer_std":test["exit_layer_std"],"vocab_size":_cfg.ORIGINAL_VOCAB_SIZE,"length_ratio":1.0,"unk_pct":_m_common.tokenizer_stats_original(_cfg.split["test"]["text"])["unk_pct"]}
    return _common_row(_cfg.METHOD_KEY,seed,test,model,lat,vram,_reference_params(),extra),model

def run_apt_seed(seed,method_dir):
    _cfg.set_seed(seed); L=_m_common.make_original_loaders(); criterion=_m_common.make_criterion(_cfg.split["train"]["y"])
    dense=_m_dense.BertMiniClassifier(); warm=method_dir/f"seed{seed}_dense_warm.pt"; warmhist=method_dir/f"seed{seed}_dense_history.csv"
    dense=_m_dense.train_dense(dense,L["train"],L["val"],criterion,warm,warmhist)
    plan_path=method_dir/f"seed{seed}_prune_plan.json"
    if plan_path.exists() and not _cfg.FORCE_RETRAIN: plan=json.load(open(plan_path))
    else:
        plan=_m_apt.compute_structured_plan(dense); json.dump(plan,open(plan_path,"w"),indent=2)
    model=_m_apt.apply_structured_plan(dense.cpu(),plan).to(_cfg.DEVICE)
    pruned_ckpt=method_dir/f"seed{seed}_pruned.pt"; pruned_hist=method_dir/f"seed{seed}_pruned_history.csv"
    model=_m_dense.train_dense(model,L["train"],L["val"],criterion,pruned_ckpt,pruned_hist,max_epochs=_cfg.APT_POST_PRUNE_EPOCHS,patience=_cfg.APT_POST_PRUNE_PATIENCE)
    test,y,p,probs=_m_dense.evaluate_dense(model,L["test"],True)
    seq_lens=_m_common.original_lengths(_cfg.split["test"]["text"]); ratio=_m_apt.apt_flops_ratio(model,seq_lens); test.update({"active_ratio":1.0,"attn_active_ratio":1.0,"ffn_active_ratio":1.0,
        "flops_ratio_vs_original_full":ratio,"flops_reduction_vs_original_full_pct":100*(1-ratio)})
    lat,vram=_m_common.benchmark_callable(lambda b:model(**_m_common.batch_inputs(b)),L["latency"])
    _m_common.save_predictions(_cfg.split["test"]["df"],y,p,probs,method_dir/f"seed{seed}_test_predictions.csv"); _m_common.save_confusion(y,p,method_dir/f"seed{seed}_confusion_matrix.csv")
    extra={"vocab_size":_cfg.ORIGINAL_VOCAB_SIZE,"length_ratio":1.0,"unk_pct":_m_common.tokenizer_stats_original(_cfg.split["test"]["text"])["unk_pct"],"apt_head_keep_ratio":_cfg.APT_HEAD_KEEP_RATIO,"apt_ffn_keep_ratio":_cfg.APT_FFN_KEEP_RATIO}
    return _common_row(_cfg.METHOD_KEY,seed,test,model,lat,vram,_reference_params(),extra),model

def run_ig_seed(seed,method_dir):
    _cfg.set_seed(seed); L=_m_common.make_original_loaders(); criterion=_m_common.make_criterion(_cfg.split["train"]["y"]); model=_m_ig_pruning.MaskedLayerBertMini()
    ckpt=method_dir/f"seed{seed}.pt"; hist=method_dir/f"seed{seed}_history.csv"; model=_m_dense.train_dense(model,L["train"],L["val"],criterion,ckpt,hist)
    meta_path=method_dir/f"seed{seed}_ig_meta.json"
    if meta_path.exists() and not _cfg.FORCE_RETRAIN: meta=json.load(open(meta_path)); discovery=pd.DataFrame()
    else:
        meta,discovery=_m_ig_pruning.discover_ig_masks(model,L["val"],_cfg.split["val"]["text"]); json.dump(meta,open(meta_path,"w"),indent=2); discovery.to_csv(method_dir/f"seed{seed}_mask_discovery.csv",index=False)
    test,y,p,probs,masks=_m_ig_pruning.eval_ig_dynamic(model,L["test"],_cfg.split["test"]["text"],meta,True)
    centers=np.asarray(meta["centers"],dtype=np.float32); V=_m_ig_pruning.cheap_semantic_vectors(model,_cfg.split["test"]["text"]); cl=((V[:,None,:]-centers[None,:,:])**2).sum(-1).argmin(1)
    def infer_one_factory():
        idx={"i":0}
        def fn(b):
            i=idx["i"]%len(cl); idx["i"]+=1; mask=meta["cluster_masks"][str(int(cl[i]))]
            return model.forward_masked(**_m_common.batch_inputs(b),layer_mask=mask)
        return fn
    lat,vram=_m_common.benchmark_callable(infer_one_factory(),L["latency"])
    _m_common.save_predictions(_cfg.split["test"]["df"],y,p,probs,method_dir/f"seed{seed}_test_predictions.csv",{"layer_mask":masks}); _m_common.save_confusion(y,p,method_dir/f"seed{seed}_confusion_matrix.csv")
    extra={"vocab_size":_cfg.ORIGINAL_VOCAB_SIZE,"length_ratio":1.0,"unk_pct":_m_common.tokenizer_stats_original(_cfg.split["test"]["text"])["unk_pct"],"ig_unique_masks":test["unique_masks"],"ig_num_clusters":len(meta["centers"])}
    return _common_row(_cfg.METHOD_KEY,seed,test,model,lat,vram,_reference_params(),extra),model

def run_picky_seed(seed,method_dir,prepared=None):
    _cfg.set_seed(seed)
    if prepared is None: prepared=_m_pickybpe.make_picky_loaders(method_dir/"tokenizer")
    L,emb,stats,model_json=prepared; criterion=_m_common.make_criterion(_cfg.split["train"]["y"]); model=_m_dense.BertMiniClassifier(vocab_size=emb.shape[0],custom_embedding_weight=emb,pad_token_id=0)
    ckpt=method_dir/f"seed{seed}.pt"; hist=method_dir/f"seed{seed}_history.csv"; model=_m_dense.train_dense(model,L["train"],L["val"],criterion,ckpt,hist)
    test,y,p,probs=_m_dense.evaluate_dense(model,L["test"],True)
    cfg=model.config; ratios=[]
    for no,nnn in zip(stats["orig_test_lengths"],stats["new_test_lengths"]): ratios.append(_m_common.full_transformer_flops(int(nnn),cfg)/max(_m_common.full_transformer_flops(int(no),cfg),1e-12))
    ratio=float(np.mean(ratios)); test.update({"active_ratio":1.,"attn_active_ratio":1.,"ffn_active_ratio":1.,"flops_ratio_vs_original_full":ratio,"flops_reduction_vs_original_full_pct":100*(1-ratio)})
    lat,vram=_m_common.benchmark_callable(lambda b:model(**_m_common.batch_inputs(b)),L["latency"])
    _m_common.save_predictions(_cfg.split["test"]["df"],y,p,probs,method_dir/f"seed{seed}_test_predictions.csv"); _m_common.save_confusion(y,p,method_dir/f"seed{seed}_confusion_matrix.csv")
    extra={"vocab_size":stats["vocab_size"],"length_ratio":stats["length_ratio"],"unk_pct":stats["unk_pct"],"over_max_compact_pct":stats["over_max_compact_pct"],"picky_ios_threshold":_cfg.PICKY_IOS_THRESHOLD}
    return _common_row(_cfg.METHOD_KEY,seed,test,model,lat,vram,_reference_params(),extra),model

RUNNERS={"full_bert_mini":run_full_seed,"ceebert_adapted":run_ceebert_seed,"apt_style_adapted":run_apt_seed,"ig_pruning_adapted":run_ig_seed}


def activate_method_dataset(method_key,dataset_key):
    pass  # runtime state is held in config
    _cfg.METHOD_KEY=method_key; _cfg.METHOD_NAME=_cfg.METHOD_NAMES[method_key]
    _cfg.DATASET_KEY=dataset_key; _cfg.DATASET_NAME=_cfg.DATASET_NAMES[dataset_key]
    _cfg.OUTPUT_DIR=_cfg.OUTPUT_ROOT/method_key/dataset_key; _cfg.OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    # dataset loader from the original protocol writes to OUTPUT_DIR/data only indirectly via DATA_DIR
    _cfg.df,_cfg.split=load_financial_dataset(dataset_key, _cfg.DATA_DIR, _cfg.OUTPUT_DIR)
    _cfg.append_log("="*100); _cfg.append_log(f"METHOD={_cfg.METHOD_NAME} | DATASET={_cfg.DATASET_NAME}")
    for part in ["train","val","test"]:
        counts=np.bincount(_cfg.split[part]["y"],minlength=_cfg.NUM_CLASSES); _cfg.append_log(f"{part}: n={len(_cfg.split[part]['y'])}, counts={counts.tolist()}")
        if (counts==0).any(): raise RuntimeError(f"{_cfg.DATASET_NAME}/{part} missing class: {counts}")
    with open(_cfg.OUTPUT_DIR/"config.json","w",encoding="utf-8") as f:
        json.dump({"method":method_key,"dataset":dataset_key,"seeds":_cfg.SEEDS,"model":_cfg.MODEL_NAME,"tokenizer":_cfg.TOKENIZER_NAME,"max_len":_cfg.MAX_LEN,
                   "batch_size":_cfg.BATCH_SIZE,"max_epochs":_cfg.MAX_EPOCHS,"created":_cfg.now()},f,indent=2)


def run_queue():
    all_raw_parts=[]; method_summary_parts=[]; queue_rows=[]

    for mi,method_key in enumerate(_cfg.METHOD_KEYS,1):
        method_raw=[]
        print("\n\n"+"█"*110); print(f"METHOD {mi}/{len(_cfg.METHOD_KEYS)}: {_cfg.METHOD_NAMES[method_key]}"); print("█"*110)
        for di,dataset_key in enumerate(_cfg.DATASET_KEYS,1):
            t0=time.time()
            try:
                activate_method_dataset(method_key,dataset_key)
                prepared=None
                if method_key=="pickybpe_adapted": prepared=_m_pickybpe.make_picky_loaders(_cfg.OUTPUT_DIR/"tokenizer")
                seed_rows=[]
                for seed in _cfg.SEEDS:
                    _cfg.append_log(f"--- seed {seed} ---")
                    if method_key=="pickybpe_adapted": row,model=run_picky_seed(seed,_cfg.OUTPUT_DIR,prepared)
                    else: row,model=RUNNERS[method_key](seed,_cfg.OUTPUT_DIR)
                    seed_rows.append(row); pd.DataFrame(seed_rows).to_csv(_cfg.OUTPUT_DIR/"test_raw.csv",index=False)
                    display(pd.DataFrame([row]))
                    del model; _cfg.cleanup_cuda()
                raw=pd.DataFrame(seed_rows); summary=_m_common.summary_wide(raw)
                raw.to_csv(_cfg.OUTPUT_DIR/"test_raw.csv",index=False); summary.to_csv(_cfg.OUTPUT_DIR/"test_summary.csv",index=False)
                print("\nFINAL DATASET RESULT:",_cfg.METHOD_NAMES[method_key],"|",_cfg.DATASET_NAMES[dataset_key]); display(raw); display(summary)
                method_raw.append(raw); all_raw_parts.append(raw)
                queue_rows.append({"method":method_key,"dataset":dataset_key,"status":"completed","macro_f1_mean":raw["macro_f1"].mean(),
                                   "accuracy_mean":raw["accuracy"].mean(),"params_m_mean":raw["params_m"].mean(),"flops_reduction_mean":raw["flops_reduction_vs_original_full_pct"].mean(),
                                   "latency_ms_mean":raw["latency_ms"].mean(),"elapsed_minutes":(time.time()-t0)/60,"output_dir":str(_cfg.OUTPUT_DIR)})
            except Exception as e:
                _cfg.cleanup_cuda(); err=f"{type(e).__name__}: {e}"; print("FAILED",method_key,dataset_key,err); traceback.print_exc()
                queue_rows.append({"method":method_key,"dataset":dataset_key,"status":"failed","error":err,"elapsed_minutes":(time.time()-t0)/60})
                if not _cfg.CONTINUE_ON_ERROR: raise
            pd.DataFrame(queue_rows).to_csv(_cfg.OUTPUT_ROOT/"queue_status.csv",index=False)

        if method_raw:
            mraw=pd.concat(method_raw,ignore_index=True); msum=pd.concat([_m_common.summary_wide(g) for _,g in mraw.groupby("dataset")],ignore_index=True)
            mdir=_cfg.OUTPUT_ROOT/method_key; mraw.to_csv(mdir/"ALL_DATASETS_raw.csv",index=False); msum.to_csv(mdir/"ALL_DATASETS_summary.csv",index=False)
            method_summary_parts.append(msum)
            print("\n"+"="*110); print("METHOD SUMMARY:",_cfg.METHOD_NAMES[method_key]); print("="*110); display(msum)

    print("\n"+"="*110); print("ALL METHODS FINISHED"); print("="*110)
    queue_status=pd.DataFrame(queue_rows); display(queue_status)

    if all_raw_parts:
        all_raw=pd.concat(all_raw_parts,ignore_index=True); all_raw.to_csv(_cfg.OUTPUT_ROOT/"ALL_METHODS_ALL_DATASETS_raw.csv",index=False)
        all_summary=pd.concat([_m_common.summary_wide(g) for _,g in all_raw.groupby(["method","dataset"],sort=False)],ignore_index=True)
        all_summary.to_csv(_cfg.OUTPUT_ROOT/"ALL_METHODS_ALL_DATASETS_summary.csv",index=False)
        cols=[c for c in ["method","dataset","macro_f1_mean","macro_f1_std","accuracy_mean","accuracy_std","params_m_mean","param_reduction_pct_mean",
                          "active_ratio_mean","flops_reduction_vs_original_full_pct_mean","latency_ms_mean","peak_vram_mb_mean","length_ratio_mean","unk_pct_mean"] if c in all_summary.columns]
        comparison=all_summary[cols].copy(); comparison.to_csv(_cfg.OUTPUT_ROOT/"FINAL_COMPARISON_TABLE.csv",index=False)
        print("\nFINAL COMPARISON TABLE"); display(comparison)

    return not any(row["status"]=="failed" for row in queue_rows)
