"""Dense Backbones: data. Refactored from the supplied notebooks."""

from .config import hashlib, json, load_financial_dataset, np
from . import config as _cfg

def activate_dataset(dataset_key):
    pass  # runtime state is held in config
    _cfg.DATASET_KEY=dataset_key; _cfg.DATASET_NAME=_cfg.DATASET_NAMES[dataset_key]
    _cfg.OUTPUT_DIR=_cfg.OUTPUT_ROOT/_cfg.BACKBONE_KEY/dataset_key; _cfg.OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    _cfg.df,_cfg.split=load_financial_dataset(dataset_key, _cfg.DATA_DIR, _cfg.OUTPUT_DIR)
    fp={}; counts={}
    for phase in ('train','val','test'):
        part=_cfg.split[phase]
        counts[phase]={'n':int(len(part['y'])),'counts':np.bincount(part['y'],minlength=_cfg.NUM_CLASSES).tolist()}
        if min(counts[phase]['counts'])==0: raise ValueError(f'Class missing in {dataset_key}/{phase}: {counts[phase]}')
        digest=hashlib.sha256()
        for text,y in zip(part['text'],part['y']):
            digest.update(json.dumps([str(text),int(y)],ensure_ascii=False).encode('utf-8')+b'\n')
        fp[phase]=digest.hexdigest()
    marker=_cfg.OUTPUT_ROOT/'dataset_fingerprints'/f'{dataset_key}.json'; marker.parent.mkdir(parents=True,exist_ok=True)
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved['fingerprints']!=fp: raise RuntimeError(f'Split/data fingerprint changed for {dataset_key}! Do not mix results from different data snapshots. Inspect {marker}.')
    else: marker.write_text(json.dumps({'dataset':dataset_key,'fingerprints':fp,'counts':counts,'split_seed':_cfg.SEED},indent=2),encoding='utf-8')
    print('Dataset:',dataset_key,'| split sizes:',counts)
    return _cfg.split
