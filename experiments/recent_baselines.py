"""CeeBERT, APT, IG-Pruning, PickyBPE and the original baseline-specific Dense Mini."""
from experiments.setup import configure, finalize_config

METHODS={'ceebert':'ceebert_adapted','apt':'apt_style_adapted','ig_pruning':'ig_pruning_adapted',
         'pickybpe':'pickybpe_adapted','full_bert_mini':'full_bert_mini'}


def run(job):
    from src.recent_baselines import config as cfg
    configure(cfg,job)
    cfg.METHOD_KEYS=[METHODS[job['experiment']]]
    cfg.DATASET_KEYS=job['datasets']
    cfg.REPO_DIR=cfg.OUTPUT_ROOT/'repos'
    cfg.REPO_DIR.mkdir(parents=True,exist_ok=True)
    finalize_config(cfg)
    from src.recent_baselines import common, runner, ceebert
    common.initialize_tokenizer()
    if job['experiment']=='ceebert' and not job['skip_preflight']: ceebert.preflight_ceebert()
    return runner.run_queue()
