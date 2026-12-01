"""AD-TP and SkipGPT paper-aligned BERT-Mini adaptations, FP32."""
from experiments.setup import configure, finalize_config


def run(job):
    from src.adaptive_baselines import config as cfg
    configure(cfg,job)
    cfg.METHOD_KEYS=[job['experiment']]
    cfg.METHOD_DATASETS={job['experiment']:job['datasets']}
    cfg.TEACHER_ROOT=cfg.OUTPUT_ROOT/'_dense_teachers'
    cfg.TEACHER_ROOT.mkdir(parents=True,exist_ok=True)
    cfg.TEACHER_MAX_EPOCHS=cfg.MAX_EPOCHS
    cfg.TEACHER_PATIENCE=cfg.EARLY_STOPPING_PATIENCE
    cfg.SKIP_RECOVERY_EPOCHS=cfg.MAX_EPOCHS
    finalize_config(cfg)
    from src.adaptive_baselines import loaders, teacher, runner
    if not job['skip_preflight']: runner.baseline_algorithm_sanity()
    loaders.initialize_tokenizer()
    teacher.initialize_reference()
    return runner.run_queue()
