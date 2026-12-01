"""Independent unmodified Dense BERT backbone fine-tuning."""
from experiments.cli import direct
from experiments.setup import configure, finalize_config


def run(job):
    from src.dense_backbones import config as cfg
    from src.common.backbones import BACKBONES, batch_settings
    configure(cfg,job)
    cfg.BACKBONE_KEYS=[job['backbone']]
    cfg.DATASET_KEYS=job['datasets']
    cfg.BATCH_PROTOCOL=job['batch_protocol']
    cfg.TRAINING_STAGES=job['dense_stages']
    cfg.KEEP_CHECKPOINTS=job['keep_checkpoints']
    cfg.RAW_CSV=cfg.OUTPUT_ROOT/'original_dense_test_raw.csv'
    cfg.SUMMARY_CSV=cfg.OUTPUT_ROOT/'original_dense_test_summary.csv'
    cfg.STATUS_CSV=cfg.OUTPUT_ROOT/'run_status.csv'
    cfg.MANIFEST_JSON=cfg.OUTPUT_ROOT/'experiment_manifest.json'
    # Set values before capturing manifest and importing defaults.
    cfg.BACKBONE_KEY=job['backbone']
    cfg.MODEL_NAME=BACKBONES[cfg.BACKBONE_KEY]['model']
    cfg.TOKENIZER_NAME=BACKBONES[cfg.BACKBONE_KEY]['tokenizer']
    cfg.BATCH_SIZE,cfg.GRAD_ACCUM_STEPS=batch_settings(cfg.BACKBONE_KEY,cfg.BATCH_PROTOCOL)
    finalize_config(cfg)
    from src.dense_backbones import runner
    if not job['skip_preflight']: runner.preflight()
    return runner.run_all()


if __name__=='__main__': raise SystemExit(direct('dense'))
