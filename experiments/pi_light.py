"""PI-Light v3.1 full-vocabulary routing, compact vocabulary, held-out evaluation."""
from experiments.cli import direct
from experiments.setup import configure, finalize_config


def run(job):
    from src.pi_light import config as cfg
    from src.common.backbones import BACKBONES, batch_settings, backbone_tokenizer
    configure(cfg,job)
    cfg.DATASET_KEYS=job['datasets']
    cfg.BUDGET_MODE=job['budget_mode']
    cfg.BACKBONE_KEY=job['backbone']
    cfg.BATCH_PROTOCOL=job['batch_protocol']
    cfg.MODEL_NAME=BACKBONES[cfg.BACKBONE_KEY]['model']
    cfg.TOKENIZER_NAME=BACKBONES[cfg.BACKBONE_KEY]['tokenizer']
    cfg.BATCH_SIZE,cfg.GRAD_ACCUM_STEPS=batch_settings(cfg.BACKBONE_KEY,cfg.BATCH_PROTOCOL)
    finalize_config(cfg)
    from src.pi_light import runner, vocabulary
    if not job['skip_preflight']: runner.preflight()
    cfg.tokenizer=backbone_tokenizer(cfg.BACKBONE_KEY)
    vocabulary.initialize_vocabulary()
    if len(cfg.FORCED_IDS)>cfg.VOCAB_BUDGET or cfg.VOCAB_SIZE<cfg.VOCAB_BUDGET:
        raise ValueError('Compact vocabulary budget incompatible with backbone vocabulary/forced tokens.')
    return runner.run_queue()


if __name__=='__main__': raise SystemExit(direct('pi_light'))
