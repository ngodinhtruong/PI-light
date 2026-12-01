"""CLI and experiment plan; each job is isolated in a fresh Python process."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from src.common.backbones import BACKBONES

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = json.loads((ROOT / 'configs/defaults.json').read_text(encoding='utf-8'))
BASELINES = ('ceebert', 'apt', 'ig_pruning', 'pickybpe', 'ad_tp', 'skipgpt')
EXPERIMENTS = ('pi_light', 'dense', 'full_bert_mini', *BASELINES, 'baselines', 'all')
DATASETS = ('ds100', 'fiqa2018', 'twitterfin', 'sentfin')


def parser():
    p = argparse.ArgumentParser(description='PI-Light v3.1 research experiments',
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--experiment', choices=EXPERIMENTS, default='pi_light')
    p.add_argument('--backbone', '--backbones', nargs='+', choices=[*BACKBONES, 'all'],
                   help='PI-Light or Dense backbones. Default: Mini for PI-Light; all five for Dense/all.')
    p.add_argument('--dataset', '--datasets', nargs='+', choices=[*DATASETS, 'all'],
                   help='Override source defaults: 3 datasets for PI-Light/Dense, 4 for external baselines.')
    p.add_argument('--seed', '--seeds', nargs='+', type=int, default=DEFAULTS['seeds'])
    p.add_argument('--budget-mode', choices=['pi_adaptive_flops','pi_adaptive_gate','fixed_gate'], default=DEFAULTS['budget_mode'])
    p.add_argument('--batch-protocol', choices=['effective128','per_backbone'], default=DEFAULTS['batch_protocol'],
                   help='PI-Light/Dense only. External baselines retain their original BERT-Mini protocol.')
    p.add_argument('--dense-stages', type=int, choices=[1,2], default=DEFAULTS['dense_stages'])
    p.add_argument('--max-epochs', type=int, default=DEFAULTS['max_epochs'], help='Override main training epoch cap; algorithm-specific schedules remain as documented.')
    p.add_argument('--patience', type=int, default=DEFAULTS['patience'])
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--output-root', type=Path, default=ROOT/'results')
    p.add_argument('--data-dir', type=Path, default=ROOT/'data')
    p.add_argument('--run-name', default='default', help='Optional independent replicate namespace, letters/numbers/-/_ only.')
    p.add_argument('--force-retrain', action='store_true', help='Rebuild model checkpoints (existing results in the same job may be replaced).')
    p.add_argument('--keep-checkpoints', action='store_true', help='Retain Dense checkpoint files after evaluation.')
    p.add_argument('--fail-fast', action='store_true')
    p.add_argument('--skip-preflight', action='store_true', help='Skip built-in model sanity checks.')
    p.add_argument('--dry-run', action='store_true', help='Print jobs without importing PyTorch or downloading assets.')
    return p


def unique(xs):
    return list(dict.fromkeys(xs))


def expand(args):
    if args.max_epochs < 1 or args.patience < 1:
        raise ValueError('Epochs and patience must be positive.')
    if any(s < 0 or s > 2**32-1 for s in args.seed):
        raise ValueError('Seeds must be unsigned 32-bit integers.')
    if not args.run_name or not all(c.isascii() and (c.isalnum() or c in '-_') for c in args.run_name):
        raise ValueError('Invalid --run-name.')
    exps = list(BASELINES) if args.experiment == 'baselines' else (
        ['pi_light','dense','full_bert_mini',*BASELINES] if args.experiment == 'all' else [args.experiment])
    if args.backbone and not any(e in ('pi_light','dense') for e in exps):
        if args.backbone != ['bert_mini']:
            raise ValueError('External baselines were supplied only as BERT-Mini adaptations; choose bert_mini.')
    jobs = []
    for exp in exps:
        cross = exp in ('pi_light','dense')
        bbs = (list(BACKBONES) if args.backbone and 'all' in args.backbone else unique(args.backbone)) if cross and args.backbone else (
            list(BACKBONES) if cross and (exp == 'dense' or args.experiment == 'all') else ['bert_mini'])
        if args.dataset:
            ds = list(DATASETS) if 'all' in args.dataset else unique(args.dataset)
            # Dense source excluded SEntFiN. An explicit all expands its supported set.
            if exp == 'dense' and 'all' in args.dataset: ds = list(DEFAULTS['datasets'])
        else:
            ds = list(DEFAULTS['datasets' if cross else 'baseline_datasets'])
        if exp == 'dense' and 'sentfin' in ds:
            raise ValueError('Dense source protocol excludes SEntFiN; use ds100, fiqa2018, twitterfin.')
        for backbone in bbs:
            # Namespace by all settings relevant to training and evaluation; subset runs never overwrite a larger grid.
            spec = {'experiment':exp, 'backbone':backbone, 'datasets':ds,
                    'seeds':unique(args.seed), 'max_epochs':args.max_epochs, 'patience':args.patience,
                    'device':args.device, 'batch_protocol':args.batch_protocol if cross else 'source_baseline',
                    'budget_mode':args.budget_mode if exp=='pi_light' else None,
                    'dense_stages':args.dense_stages if exp=='dense' else None,
                    'data_dir':str(args.data_dir.resolve()), 'run_name':args.run_name}
            digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
            protocol = spec['batch_protocol']
            group = args.output_root.resolve()/exp/backbone/protocol
            if exp == 'pi_light': group /= args.budget_mode
            dest = group/f'{args.run_name}-{digest}'
            job = {**spec, 'output_dir':str(dest), 'force_retrain':args.force_retrain,
                   'keep_checkpoints':args.keep_checkpoints, 'fail_fast':args.fail_fast,
                   'skip_preflight':args.skip_preflight}
            jobs.append(job)
    return jobs


def main(argv=None):
    p=parser()
    if argv is None: argv=sys.argv[1:]
    if not argv:
        p.print_help(); return 0
    args=p.parse_args(argv)
    try: jobs=expand(args)
    except ValueError as e: p.error(str(e))
    if args.dry_run:
        print(json.dumps(jobs,indent=2)); return 0
    failures=[]
    for i,job in enumerate(jobs,1):
        print(f"[{i}/{len(jobs)}] {job['experiment']}/{job['backbone']} -> {job['output_dir']}",flush=True)
        result=subprocess.run([sys.executable,'-m','experiments.worker',json.dumps(job)],cwd=ROOT)
        if result.returncode:
            failures.append((job['experiment'],job['backbone'],result.returncode))
            if args.fail_fast: break
    print(f'Jobs planned: {len(jobs)} | Failed: {len(failures)}')
    if failures: print('Failed jobs:', failures)
    return int(bool(failures))


def direct(experiment):
    return main(['--experiment',experiment,*sys.argv[1:]])
