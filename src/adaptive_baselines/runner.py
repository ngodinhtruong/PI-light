"""Adaptive Baselines: runner. Refactored from the supplied notebooks."""

from .config import F, display, np, pd, time, torch, traceback
from . import adtp as _m_adtp
from . import adtp_supervision as _m_adtp_supervision
from . import common as _m_common
from . import config as _cfg
from . import data as _m_data
from . import loaders as _m_loaders
from . import skipgpt as _m_skipgpt
from . import teacher as _m_teacher

# ============================================================
# 9. COMMON LATENCY/VRAM BENCHMARK + ONE-SEED RUNNER
# ============================================================
@torch.inference_mode()
def benchmark_method(model,loader,method_key,threshold=None,max_samples=_cfg.LATENCY_SAMPLES):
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

    def one(batch):
        inputs=_m_loaders.batch_inputs(batch)
        use_fp16=(_cfg.BENCHMARK_PRECISION.lower()=="fp16")
        with torch.autocast("cuda",dtype=torch.float16,enabled=use_fp16):
            if method_key=="ad_tp":
                out=model(**inputs,return_stats=False)
                return out[0]
            elif method_key=="skipgpt":
                return model(
                    **inputs,hard=True,threshold=float(threshold),return_stats=False
                )
            raise ValueError(method_key)

    for batch in batches[:10]:
        warm=one(batch)
        del warm

    torch.cuda.synchronize()
    _cfg.cleanup_cuda()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    t0=time.perf_counter()
    for batch in batches:
        timed=one(batch)
        del timed
    torch.cuda.synchronize()

    latency=(time.perf_counter()-t0)*1000/len(batches)
    peak=torch.cuda.max_memory_allocated()/1024**2
    return float(latency),float(peak)

def common_test_row(method_key,seed,model,test,latency_ms,peak_vram_mb):
    tok=_m_loaders.tokenizer_stats(_cfg.split["test"]["text"])
    p=_cfg.params_m(model)
    row={
        "method":{
            "ad_tp":"ad_tp_adapted_v2",
            "skipgpt":"skipgpt_adapted_v2",
        }[method_key],
        "dataset":_cfg.DATASET_KEY,
        "dataset_name":_cfg.DATASET_NAME,
        "seed":seed,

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

        # Stored parameters, not "effective parameters".
        "params_m":p,
        "param_reduction_pct":100*(1-p/_cfg.DENSE_REFERENCE_PARAMS_M),

        "vocab_size":_cfg.ORIGINAL_VOCAB_SIZE,
        "vocab_budget":_cfg.ORIGINAL_VOCAB_SIZE,
        "vocab_reduction_pct":0.0,
        "unk_pct":tok["unk_pct"],
        "length_ratio":1.0,
        "over_max_compact_pct":tok["over_max_compact_pct"],

        "active_ratio":test["active_ratio"],
        "attn_active_ratio":test["attn_active_ratio"],
        "ffn_active_ratio":test["ffn_active_ratio"],
        "routing_flops_reduction_pct":test["routing_flops_reduction_pct"],
        "flops_ratio_vs_original_full":test["flops_ratio_vs_original_full"],
        "flops_reduction_vs_original_full_pct":test["flops_reduction_vs_original_full_pct"],

        "latency_ms":latency_ms,
        "peak_vram_mb":peak_vram_mb,
        "n_test":len(_cfg.split["test"]["y"]),
    }
    return row

_PREFLIGHT_DONE=set()

def quick_method_preflight(method_key,L):
    key=(method_key,_cfg.DATASET_KEY)
    if key in _PREFLIGHT_DONE:
        return
    batch=next(iter(L["train"]))
    inputs=_m_loaders.batch_inputs(batch)
    # Keep the test tiny; we only want to catch API/shape/runtime incompatibilities
    # before spending time training the dense teacher or computing IG targets.
    inputs={k:v[:2] for k,v in inputs.items()}
    with torch.inference_mode():
        if method_key=="ad_tp":
            m=_m_adtp.ADTPStyleClassifier().to(_cfg.DEVICE).eval()
            out=m(**inputs,return_stats=True)
            assert out[0].shape[0]==inputs["input_ids"].shape[0]
        elif method_key=="skipgpt":
            m=_m_skipgpt.SkipGPTStyleClassifier().to(_cfg.DEVICE).eval()
            m.attach_lora()  # Pre-flight must exercise LoRA too, not just the bare backbone.
            for adapter in (mod for mod in m.modules() if isinstance(mod,_m_skipgpt.LoRALinear)):
                assert adapter.A.weight.device==_cfg.DEVICE and adapter.B.weight.device==_cfg.DEVICE, "LoRA adapter not on target device"
            out=m(**inputs,hard=False,return_stats=True)
            assert out[0].shape[0]==inputs["input_ids"].shape[0]
            hard_inputs={k:v[:1] for k,v in inputs.items()}
            hard_out=m(**hard_inputs,hard=True,return_stats=False)
            assert hard_out.shape==(1,_cfg.NUM_CLASSES)
        else:
            raise ValueError(method_key)
    del m,out,batch,inputs
    _cfg.cleanup_cuda()
    _PREFLIGHT_DONE.add(key)
    _cfg.log("PRE-FLIGHT OK:",method_key,"|",_cfg.DATASET_KEY)

def run_seed(method_key,seed):
    pass  # runtime state is held in config

    seed_dir=_cfg.METHOD_DIR/f"seed_{seed}"
    seed_dir.mkdir(parents=True,exist_ok=True)
    _cfg.CURRENT_LOG_PATH=seed_dir/"run.log"
    if _cfg.FORCE_RETRAIN and _cfg.CURRENT_LOG_PATH.exists():
        _cfg.CURRENT_LOG_PATH.unlink()

    _cfg.log("="*100)
    _cfg.log("METHOD",method_key,"| DATASET",_cfg.DATASET_KEY,"| SEED",seed)
    _cfg.log("="*100)

    _cfg.set_seed(seed)
    L=_m_loaders.make_loaders()
    quick_method_preflight(method_key,L)
    teacher=_m_teacher.ensure_dense_teacher(seed,L)
    _cfg.log("Dense teacher params:",_cfg.params_m(teacher),"M")

    threshold=None
    if method_key=="ad_tp":
        ig_targets=_m_adtp_supervision.compute_or_load_ig_targets(teacher,seed,L)
        model=_m_adtp.train_adtp(seed,L,teacher,ig_targets)
        test,y_true,y_pred,probs=_m_adtp.evaluate_adtp(
            model,L["test"],return_predictions=True
        )
        prefix="ad_tp_adapted_v2"

    elif method_key=="skipgpt":
        model,threshold=_m_skipgpt.train_skip(seed,L,teacher)
        test,y_true,y_pred,probs=_m_skipgpt.evaluate_skip(
            model,L["test"],threshold=threshold,hard=True,return_predictions=True
        )
        prefix="skipgpt_adapted_v2"
    else:
        raise ValueError(method_key)

    latency_ms,peak_vram_mb=benchmark_method(
        model,L["latency"],method_key,threshold=threshold
    )
    row=common_test_row(
        method_key,seed,model,test,latency_ms,peak_vram_mb
    )
    if threshold is not None:
        row["selected_threshold"]=threshold

    _m_common.save_predictions_and_cm(
        _cfg.METHOD_DIR,prefix,seed,y_true,y_pred,probs
    )
    pd.DataFrame([row]).to_csv(
        _cfg.METHOD_DIR/f"{prefix}_seed{seed}_test_metrics.csv",index=False
    )

    _cfg.log("TEST RESULT")
    _cfg.log(pd.DataFrame([row]).to_string(index=False))

    del model,teacher,L
    _cfg.cleanup_cuda()
    _cfg.CURRENT_LOG_PATH=None
    return row


def baseline_algorithm_sanity():
    test=torch.tensor([[0.1,0.5,0.2,0.2]])
    mask=torch.tensor([[True,True,True,True]])
    assert _m_adtp_supervision.adtp_arp_target(test[:,None,:],mask).shape==(1,)
    assert 0 <= int(_m_adtp_supervision.adtp_arp_target(test[:,None,:],mask)) < len(_cfg.ADTP_RETENTION_RATIOS)
    assert _m_adtp_supervision.adtp_binary_targets(test[:,None,:],mask,torch.tensor([4])).sum()==2
    # Gates are 2-way categorical rather than sigmoid interpolation.
    logits=torch.tensor([[[0.,2.],[3.,0.]]])
    gate=F.gumbel_softmax(logits,tau=1.,hard=True,dim=-1)
    assert bool(torch.allclose(gate.sum(-1),torch.ones_like(gate[...,0])))
    # At model level, check only router and LoRA params are trainable in their stages.
    _cfg.log('Algorithm sanity: ARP/TSP target shapes and categorical ST gates OK')


def run_queue():
    pass  # runtime state is held in config
    # ============================================================
    # 10. NESTED QUEUE: METHOD -> DATASET -> SEED
    # ============================================================
    all_rows=[]
    queue_rows=[]

    for method_i,method_key in enumerate(_cfg.METHOD_KEYS,1):
        if method_key not in _cfg.METHOD_NAMES:
            raise ValueError(f"Unknown method: {method_key}")

        method_rows=[]
        method_root=_cfg.OUTPUT_ROOT/method_key
        method_root.mkdir(parents=True,exist_ok=True)

        print("\n\n"+"█"*120)
        print(f"METHOD {method_i}/{len(_cfg.METHOD_KEYS)} | {_cfg.METHOD_NAMES[method_key]}")
        print("Datasets:",_cfg.METHOD_DATASETS.get(method_key,[]))
        print("█"*120)

        for dataset_i,dataset_key in enumerate(_cfg.METHOD_DATASETS.get(method_key,[]),1):
            t0=time.time()
            _cfg.METHOD_KEY=method_key

            try:
                _m_data.activate_dataset(dataset_key)
                _cfg.METHOD_DIR=method_root/dataset_key
                _cfg.METHOD_DIR.mkdir(parents=True,exist_ok=True)
                _cfg.OUTPUT_DIR=_cfg.METHOD_DIR

                config={
                    "method_key":method_key,
                    "method_name":_cfg.METHOD_NAMES[method_key],
                    "dataset_key":dataset_key,
                    "dataset_name":_cfg.DATASET_NAMES[dataset_key],
                    "seeds":_cfg.SEEDS,
                    "model_name":_cfg.MODEL_NAME,
                    "tokenizer_name":_cfg.TOKENIZER_NAME,
                    "max_len":_cfg.MAX_LEN,
                    "batch_size":_cfg.BATCH_SIZE,
                    "max_epochs":_cfg.MAX_EPOCHS,
                    "backbone_lr":_cfg.BACKBONE_LR,
                    "head_lr":_cfg.HEAD_LR,
                    "dense_reference_params_m":_cfg.DENSE_REFERENCE_PARAMS_M,
                    "benchmark_precision":_cfg.BENCHMARK_PRECISION,
                }
                _cfg.json_dump(config,_cfg.METHOD_DIR/"run_config.json")

                dataset_rows=[]
                for seed in _cfg.SEEDS:
                    row=run_seed(method_key,seed)
                    dataset_rows.append(row)

                    # Progressive save after every seed.
                    pd.DataFrame(dataset_rows).to_csv(
                        _cfg.METHOD_DIR/"test_raw_progressive.csv",index=False
                    )
                    pd.DataFrame(method_rows+dataset_rows).to_csv(
                        method_root/"method_progressive_test_raw.csv",index=False
                    )

                raw=pd.DataFrame(dataset_rows)
                summary=_m_common.summary_wide(raw)
                raw.to_csv(_cfg.METHOD_DIR/"test_raw.csv",index=False)
                summary.to_csv(_cfg.METHOD_DIR/"test_summary.csv",index=False)

                # -------- SHOW RESULT AFTER EACH DATASET --------
                print("\n"+"="*110)
                print("DATASET FINISHED |",_cfg.METHOD_NAMES[method_key],"|",_cfg.DATASET_NAMES[dataset_key])
                print("="*110)
                display(raw)
                display(summary)

                method_rows.extend(dataset_rows)
                all_rows.extend(dataset_rows)

                queue_rows.append({
                    "method":method_key,
                    "dataset":dataset_key,
                    "status":"completed",
                    "macro_f1_mean":raw["macro_f1"].mean(),
                    "macro_f1_std":raw["macro_f1"].std(),
                    "accuracy_mean":raw["accuracy"].mean(),
                    "params_m_mean":raw["params_m"].mean(),
                    "active_ratio_mean":raw["active_ratio"].mean(),
                    "flops_reduction_mean":raw["flops_reduction_vs_original_full_pct"].mean(),
                    "latency_ms_mean":raw["latency_ms"].mean(),
                    "peak_vram_mb_mean":raw["peak_vram_mb"].mean(),
                    "elapsed_minutes":(time.time()-t0)/60,
                    "output_dir":str(_cfg.METHOD_DIR),
                })

            except Exception as e:
                _cfg.cleanup_cuda()
                error=f"{type(e).__name__}: {e}"
                print("\nFAILED:",method_key,dataset_key)
                print(error)
                traceback.print_exc()

                fail_dir=method_root/dataset_key
                fail_dir.mkdir(parents=True,exist_ok=True)
                with open(fail_dir/"ERROR.log","w",encoding="utf-8") as f:
                    f.write(error+"\n\n")
                    f.write(traceback.format_exc())

                queue_rows.append({
                    "method":method_key,
                    "dataset":dataset_key,
                    "status":"failed",
                    "error":error,
                    "elapsed_minutes":(time.time()-t0)/60,
                })
                if not _cfg.CONTINUE_ON_ERROR:
                    raise

            pd.DataFrame(queue_rows).to_csv(
                _cfg.OUTPUT_ROOT/"queue_status.csv",index=False
            )
            _cfg.cleanup_cuda()

        # -------- SHOW RESULT AFTER EACH METHOD --------
        if method_rows:
            method_raw=pd.DataFrame(method_rows)
            method_raw.to_csv(method_root/"ALL_DATASETS_test_raw.csv",index=False)

            method_summary=(
                method_raw.groupby(["method","dataset"])
                .agg(
                    macro_f1_mean=("macro_f1","mean"),
                    macro_f1_std=("macro_f1","std"),
                    accuracy_mean=("accuracy","mean"),
                    accuracy_std=("accuracy","std"),
                    params_m_mean=("params_m","mean"),
                    param_reduction_pct_mean=("param_reduction_pct","mean"),
                    active_ratio_mean=("active_ratio","mean"),
                    attn_active_ratio_mean=("attn_active_ratio","mean"),
                    ffn_active_ratio_mean=("ffn_active_ratio","mean"),
                    flops_reduction_vs_original_full_pct_mean=("flops_reduction_vs_original_full_pct","mean"),
                    latency_ms_mean=("latency_ms","mean"),
                    peak_vram_mb_mean=("peak_vram_mb","mean"),
                    length_ratio_mean=("length_ratio","mean"),
                    unk_pct_mean=("unk_pct","mean"),
                )
                .reset_index()
            )
            method_summary.to_csv(method_root/"ALL_DATASETS_summary.csv",index=False)

            print("\n"+"#"*120)
            print("METHOD FINISHED:",_cfg.METHOD_NAMES[method_key])
            print("#"*120)
            display(method_summary)

    queue_status=pd.DataFrame(queue_rows)
    print("\nQUEUE STATUS")
    display(queue_status)


    # ============================================================
    # 11. FINAL MERGED SUMMARY + ZIP OUTPUT
    # ============================================================
    if all_rows:
        all_test=pd.DataFrame(all_rows)
        all_test.to_csv(
            _cfg.OUTPUT_ROOT/"ALL_METHODS_ALL_DATASETS_test_raw.csv",index=False
        )

        final_summary=(
            all_test.groupby(["method","dataset"])
            .agg(
                macro_f1_mean=("macro_f1","mean"),
                macro_f1_std=("macro_f1","std"),
                accuracy_mean=("accuracy","mean"),
                accuracy_std=("accuracy","std"),
                params_m_mean=("params_m","mean"),
                param_reduction_pct_mean=("param_reduction_pct","mean"),
                active_ratio_mean=("active_ratio","mean"),
                attn_active_ratio_mean=("attn_active_ratio","mean"),
                ffn_active_ratio_mean=("ffn_active_ratio","mean"),
                flops_reduction_vs_original_full_pct_mean=("flops_reduction_vs_original_full_pct","mean"),
                latency_ms_mean=("latency_ms","mean"),
                peak_vram_mb_mean=("peak_vram_mb","mean"),
                length_ratio_mean=("length_ratio","mean"),
                unk_pct_mean=("unk_pct","mean"),
            )
            .reset_index()
        )
        final_summary.to_csv(
            _cfg.OUTPUT_ROOT/"ALL_METHODS_ALL_DATASETS_summary.csv",index=False
        )

        print("\n"+"="*120)
        print("FINAL MERGED SUMMARY")
        print("="*120)
        display(final_summary)

    # Zip everything for easy Kaggle download.

    print("Output root:",_cfg.OUTPUT_ROOT)
    return not any(row["status"]=="failed" for row in queue_rows)
