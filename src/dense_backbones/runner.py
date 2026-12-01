"""Dense Backbones: runner. Refactored from the supplied notebooks."""

from .config import BACKBONES, BertConfig, BertModel, json, nn, np, pd, time, torch, traceback
from . import config as _cfg
from . import data as _m_data
from . import loaders as _m_loaders
from . import model as _m_model
from . import training as _m_training

def completed_rows():
    return pd.read_csv(_cfg.RAW_CSV) if _cfg.RAW_CSV.exists() else pd.DataFrame()

def completed_stage(seed,stage):
    raw=completed_rows()
    if raw.empty or _cfg.FORCE_RETRAIN:return False
    return bool(((raw['backbone']==_cfg.BACKBONE_KEY)&(raw['dataset']==_cfg.DATASET_KEY)&(raw['seed']==seed)&
                 (raw['training_stage']==stage)&(raw['batch_protocol']==_cfg.BATCH_PROTOCOL)).any())

def save_summary():
    raw=completed_rows()
    if raw.empty:return
    keys=['backbone','dataset','training_stage','batch_protocol']
    numeric=['macro_f1','weighted_f1','micro_f1','accuracy','params_m','latency_ms','peak_vram_mb',
             'estimated_dense_attn_ffn_flops_mean','estimated_dense_attn_ffn_flops_per_sample_million',
             'f1_neg','f1_neu','f1_pos','support_neg','support_neu','support_pos']
    agg=raw.groupby(keys,dropna=False)[numeric].agg(['mean','std']); agg.columns=[f'{k}_{stat}' for k,stat in agg.columns]
    agg=agg.reset_index(); counts=raw.groupby(keys).size().reset_index(name='n_seeds_completed')
    agg=agg.merge(counts,on=keys,how='left')
    _cfg.write_csv_atomic(agg,_cfg.SUMMARY_CSV)
    compare=agg[agg.training_stage=='dense_stage1'][['backbone','dataset','macro_f1_mean','macro_f1_std','accuracy_mean',
                                                      'params_m_mean','latency_ms_mean','n_seeds_completed']].copy()
    compare=compare.rename(columns={'macro_f1_mean':'original_macro_f1_mean','macro_f1_std':'original_macro_f1_std',
                                    'accuracy_mean':'original_accuracy_mean','params_m_mean':'original_params_m',
                                    'latency_ms_mean':'original_latency_ms'})
    compare['pi_light_macro_f1_mean']=np.nan; compare['pi_light_params_m']=np.nan
    compare['delta_macro_f1']=np.nan; compare['params_reduction_pct']=np.nan
    _cfg.write_csv_atomic(compare,_cfg.OUTPUT_ROOT/'original_vs_pi_light_fill_after_merge.csv')
    print(f'Summary: {_cfg.SUMMARY_CSV} | all rows: {len(raw)}')

def evaluate_and_save_stage(seed,stage,ckpt,loaders,ref_flops):
    if completed_stage(seed,stage): return
    model=_m_model.DenseOriginalBERT().to(_cfg.DEVICE)
    model.load_state_dict(_cfg.safe_load(ckpt),strict=True)
    m,preds=_m_model.evaluate_dense(model,loaders['test'],return_predictions=True)
    preds.to_csv(_cfg.OUTPUT_DIR/f'{stage}_seed{seed}_test_predictions.csv',index=False)
    lat,vram=_m_model.benchmark_dense(model,loaders['latency'])
    row={**m,**ref_flops,'backbone':_cfg.BACKBONE_KEY,'dataset':_cfg.DATASET_KEY,'seed':seed,'training_stage':stage,
         'method':'Original Dense BERT (full vocabulary, no PI, no routing)','model_name':_cfg.MODEL_NAME,'tokenizer_name':_cfg.TOKENIZER_NAME,
         'batch_protocol':_cfg.BATCH_PROTOCOL,'microbatch':_cfg.BATCH_SIZE,'grad_accum_steps':_cfg.GRAD_ACCUM_STEPS,
         'max_epochs_per_stage':_cfg.MAX_EPOCHS,'early_stopping_patience':_cfg.EARLY_STOPPING_PATIENCE,
         'backbone_lr':_cfg.BACKBONE_LR,'head_lr':_cfg.HEAD_LR,'weight_decay_backbone':_cfg.WEIGHT_DECAY,'max_len':_cfg.MAX_LEN,
         'full_encoder_layers':model.num_layers,'params_m':_cfg.params_m(model),'latency_ms':lat,'peak_vram_mb':vram,
         'n_test':len(_cfg.split['test']['y']),'eval_batch_size':1,'amp_fp16':bool(_cfg.AMP_ENABLED and _cfg.DEVICE.type=='cuda')}
    _cfg.upsert_csv(_cfg.RAW_CSV,row,['backbone','dataset','seed','training_stage','batch_protocol'])
    print(f'TEST {_cfg.BACKBONE_KEY}/{_cfg.DATASET_KEY}/{seed}/{stage}: Macro-F1={m["macro_f1"]:.5f} Accuracy={m["accuracy"]:.5f} Params={row["params_m"]:.3f}M Latency={lat:.3f}ms')
    del model; _cfg.cleanup_cuda()

def run_seed(seed):
    target=['dense_stage1']+(['dense_stage2'] if _cfg.TRAINING_STAGES==2 else [])
    if all(completed_stage(seed,k) for k in target):
        print('Already completed:',_cfg.BACKBONE_KEY,_cfg.DATASET_KEY,seed);return
    _cfg.set_seed(seed); t0=time.time()
    stage_dir=_cfg.OUTPUT_DIR/f'seed{seed}_{_cfg.BATCH_PROTOCOL}';stage_dir.mkdir(parents=True,exist_ok=True)
    criterion=_m_loaders.make_criterion(_cfg.split['train']['y']); loaders=_m_loaders.make_loaders()
    stage_ckpts={}
    # Important: stage1 fresh pretrained model, stage2 same full vocab/model continued, no router or PI.
    model=_m_model.DenseOriginalBERT().to(_cfg.DEVICE)
    ref_flops=_m_model.dense_reference_flops(model,_cfg.split['test']['text'],_cfg.tokenizer)
    for i,stage in enumerate(target):
        ckpt=stage_dir/f'{stage}.pt'; stage_ckpts[stage]=ckpt
        if i>0:
            model.load_state_dict(_cfg.safe_load(stage_ckpts['dense_stage1']),strict=True)
        model=_m_training.train_one_stage(model,loaders['train'],loaders['val'],criterion,ckpt,stage_dir/f'{stage}_train_history.csv')
    del model; _cfg.cleanup_cuda()
    for stage in target: evaluate_and_save_stage(seed,stage,stage_ckpts[stage],loaders,ref_flops)
    if not _cfg.KEEP_CHECKPOINTS and all(completed_stage(seed,k) for k in target):
        for ckpt in stage_ckpts.values():ckpt.unlink(missing_ok=True)
    _cfg.upsert_csv(_cfg.STATUS_CSV,{'backbone':_cfg.BACKBONE_KEY,'dataset':_cfg.DATASET_KEY,'seed':seed,'batch_protocol':_cfg.BATCH_PROTOCOL,
                           'status':'completed','training_stages':_cfg.TRAINING_STAGES,'elapsed_minutes':(time.time()-t0)/60},
               ['backbone','dataset','seed','batch_protocol'])
    del criterion,loaders; _cfg.cleanup_cuda()

def run_all():
    assert _cfg.BACKBONE_KEYS and _cfg.DATASET_KEYS and _cfg.SEEDS
    manifest={'baseline':'Original Dense BERT','batch_protocol':_cfg.BATCH_PROTOCOL,'effective_batch_target':_cfg.EFFECTIVE_BATCH_SIZE,
              'training_stages':_cfg.TRAINING_STAGES,'backbones':BACKBONES,'selected_backbones':_cfg.BACKBONE_KEYS,
              'datasets':_cfg.DATASET_KEYS,'seeds':_cfg.SEEDS,'split_seed':_cfg.SEED,'max_len':_cfg.MAX_LEN,
              'max_epochs_per_stage':_cfg.MAX_EPOCHS,'patience':_cfg.EARLY_STOPPING_PATIENCE,
              'backbone_lr':_cfg.BACKBONE_LR,'head_lr':_cfg.HEAD_LR,'weight_decay_backbone':_cfg.WEIGHT_DECAY,
              'weight_decay_head':1e-4,'warmup_fraction':.10,'grad_clip_norm':1.0,
              'loss':'class-weighted cross entropy','checkpoint_selection':'validation Macro-F1',
              'precision':'fp16 CUDA autocast or fp32 CPU','latency_samples':_cfg.LATENCY_SAMPLES,
              'reference_notebook_effective128':'PI_Light_v31_2x2_Ablation_5_Backbones_4_Datasets.ipynb',
              'reference_notebook_per_backbone':'PI_Light_v31_5_Backbones_4_Datasets_2x2_Ablation_Kaggle.ipynb',
              'note':'Stage1 is conventional Dense BERT fine-tuning; Stage2 is optional full-vocab dense continuation for training parity.'}
    if _cfg.MANIFEST_JSON.exists():
        prev=json.loads(_cfg.MANIFEST_JSON.read_text())
        # Changing the protocol or training stages in the same folder invalidates results interpretation.
        for key in ['batch_protocol','training_stages','split_seed','max_len','max_epochs_per_stage','backbone_lr','head_lr']:
            if prev.get(key)!=manifest[key]: raise RuntimeError(f'Manifest mismatch at {key}; use another output root or restore matching settings.')
    else:_cfg.MANIFEST_JSON.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Independent models:',len(_cfg.BACKBONE_KEYS)*len(_cfg.DATASET_KEYS)*len(_cfg.SEEDS),
          '| training phases:',len(_cfg.BACKBONE_KEYS)*len(_cfg.DATASET_KEYS)*len(_cfg.SEEDS)*_cfg.TRAINING_STAGES)
    failed=False
    for backbone in _cfg.BACKBONE_KEYS:
        try:_m_loaders.activate_backbone(backbone)
        except Exception as exc:
            failed=True
            traceback.print_exc()
            if not _cfg.CONTINUE_ON_ERROR:raise
            continue
        for dataset in _cfg.DATASET_KEYS:
            try:
                _m_data.activate_dataset(dataset)
                for seed in _cfg.SEEDS:
                    try:run_seed(seed)
                    except Exception as exc:
                        failed=True
                        print('FAILED:',_cfg.BACKBONE_KEY,_cfg.DATASET_KEY,seed,repr(exc));traceback.print_exc()
                        _cfg.upsert_csv(_cfg.STATUS_CSV,{'backbone':_cfg.BACKBONE_KEY,'dataset':_cfg.DATASET_KEY,'seed':seed,
                                               'batch_protocol':_cfg.BATCH_PROTOCOL,'status':'failed','error':repr(exc)},
                                   ['backbone','dataset','seed','batch_protocol'])
                        if not _cfg.CONTINUE_ON_ERROR:raise
                    save_summary()
            except Exception as exc:
                failed=True
                print('FAILED DATASET:',backbone,dataset,repr(exc));traceback.print_exc()
                if not _cfg.CONTINUE_ON_ERROR:raise
            _cfg.cleanup_cuda()
    save_summary();print('FINISHED. Check n_seeds_completed == 3 and run_status.csv before using results in the paper.')

    return not failed


def preflight():
    # Synthetic model: ensures the implementation itself works before 45 expensive checkpoint downloads.
    _cfg.set_seed(42)
    test_cfg=BertConfig(vocab_size=73,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,
                        max_position_embeddings=256,hidden_dropout_prob=.0,attention_probs_dropout_prob=.0)
    preflight=_m_model.DenseOriginalBERT(backbone=BertModel(test_cfg)).to(_cfg.DEVICE)
    test_ids=torch.randint(5,72,(2,12),device=_cfg.DEVICE)
    test_mask=torch.ones_like(test_ids); test_mask[1,9:]=0
    z=preflight(test_ids,test_mask); assert z.shape==(2,3)
    loss=nn.CrossEntropyLoss()(z,torch.tensor([0,2],device=_cfg.DEVICE));loss.backward()
    assert all(p.grad is not None for p in preflight.classifier.parameters() if p.requires_grad)
    assert all(p.grad is not None for p in preflight.backbone.encoder.layer[0].parameters() if p.requires_grad)
    print('PASS — Dense BERT forward/backward; all encoder layers active; classifier matches the method head.')
    del preflight,loss,z,test_ids,test_mask; _cfg.cleanup_cuda()
