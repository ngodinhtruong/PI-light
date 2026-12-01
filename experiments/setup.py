"""Apply a job before importing implementation modules with configuration defaults."""
import importlib.metadata
import json
import platform
from pathlib import Path
import traceback


def configure(cfg, job):
    import torch
    if job['device']=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable.')
    cfg.DEVICE=torch.device('cuda:0' if job['device']!='cpu' and torch.cuda.is_available() else 'cpu')
    cfg.SEEDS=job['seeds']
    cfg.MAX_EPOCHS=job['max_epochs']
    cfg.EARLY_STOPPING_PATIENCE=job['patience']
    cfg.OUTPUT_ROOT=Path(job['output_dir'])
    cfg.DATA_DIR=Path(job['data_dir'])
    cfg.OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
    cfg.DATA_DIR.mkdir(parents=True,exist_ok=True)
    cfg.FORCE_RETRAIN=job['force_retrain']
    cfg.CONTINUE_ON_ERROR=not job['fail_fast']
    cfg.set_seed(cfg.SEED)
    # Explicitly distinguish actual CPU/CUDA and package versions on resume.
    versions={}
    for name in ('torch','transformers','datasets','numpy','pandas','scikit-learn','tokenizers','huggingface-hub'):
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]=None
    frozen={k:v for k,v in job.items() if k not in ('force_retrain','keep_checkpoints','fail_fast','skip_preflight')}
    frozen['actual_device']=str(cfg.DEVICE)
    frozen['cuda_device']=torch.cuda.get_device_name(cfg.DEVICE) if cfg.DEVICE.type=='cuda' else None
    frozen['python']=platform.python_version()
    frozen['versions']=versions
    # Capture all scalar/list/dict research hyperparameters in the config, excluding mutable runtime fields.
    # Serialize after job overrides in each experiment with finalize_config below.
    manifest=cfg.OUTPUT_ROOT/'job_manifest.json'
    if manifest.exists():
        old=json.loads(manifest.read_text(encoding='utf-8'))
        if old!=frozen:
            raise RuntimeError(f'Job environment differs from {manifest}; use a new --run-name.')
    else: manifest.write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    print('Device:',cfg.DEVICE,'| Seeds:',cfg.SEEDS,'| Output:',cfg.OUTPUT_ROOT,flush=True)


def finalize_config(cfg):
    def serializable(value):
        try: json.dumps(value); return True
        except (TypeError,ValueError): return False
    excluded={'CONTINUE_ON_ERROR','FORCE_RETRAIN','KEEP_CHECKPOINTS','RESUME_TRAINING','INSTALL_EXTERNAL_REPOS',
              'BACKBONE_KEY','DATASET_KEY','DATASET_NAME','OUTPUT_DIR','METHOD_KEY','METHOD_NAME','METHOD_DIR',
              'CURRENT_LOG_PATH','ROOT_OUTPUT','OUTPUT_ROOT','DATA_DIR','REPO_DIR','TEACHER_ROOT','RAW_CSV',
              'SUMMARY_CSV','STATUS_CSV','MANIFEST_JSON','VOCAB_SIZE','ORIGINAL_VOCAB_SIZE','ORIG_ID_TO_TOKEN',
              'PI_TOKEN_IDS','SPECIAL_IDS','ATOMIC_IDS','FORCED_IDS','DENSE_REFERENCE_PARAMS_M','DENSE_H',
              'DENSE_DFF','DENSE_LAYERS','FULL_REF_PARAMS_M','TRAIN_TOKEN_COUNTS'}
    values={k:v for k,v in vars(cfg).items() if k.isupper() and k not in excluded and serializable(v)}
    path=cfg.OUTPUT_ROOT/'hyperparameters.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=json.loads(json.dumps(values)):
        raise RuntimeError(f'Hyperparameters differ from {path}; use a new --run-name.')
    path.write_text(json.dumps(values,indent=2,sort_keys=True),encoding='utf-8')
