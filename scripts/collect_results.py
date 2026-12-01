"""Collect held-out result rows without silently merging incompatible jobs.

Usage: python scripts/collect_results.py --results-root results
"""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd


def raw_file(root, experiment):
    if experiment=='pi_light':
        candidates=sorted(root.glob('ALL_DATASETS_40D_*_test_raw.csv'))
    elif experiment=='dense':
        candidates=[root/'original_dense_test_raw.csv']
    elif experiment in ('ad_tp','skipgpt'):
        candidates=[root/'ALL_METHODS_ALL_DATASETS_test_raw.csv']
    else:
        candidates=[root/'ALL_METHODS_ALL_DATASETS_raw.csv']
    files=[p for p in candidates if p.is_file()]
    if len(files)!=1: raise RuntimeError(f'Expected one final raw result for {root}; found {files}')
    return files[0]


def collect(root):
    parts=[]; skipped=[]
    for marker in sorted(root.rglob('job_manifest.json')):
        job=marker.parent
        manifest=json.loads(marker.read_text(encoding='utf-8'))
        status=job/'job_status.json'
        if not status.exists() or json.loads(status.read_text(encoding='utf-8')).get('status')!='completed':
            skipped.append(str(job)); continue
        path=raw_file(job,manifest['experiment'])
        table=pd.read_csv(path)
        if not {'dataset','seed','macro_f1','accuracy'}.issubset(table.columns):
            raise ValueError(f'Missing expected result columns: {path}')
        table['experiment']=manifest['experiment']
        table['backbone']=manifest['backbone']
        table['batch_protocol']=manifest['batch_protocol']
        table['budget_mode']=manifest.get('budget_mode') or 'not_applicable'
        if 'training_stage' not in table: table['training_stage']='final'
        for key in ('run_name','max_epochs','patience','actual_device','cuda_device'):
            table[key]=manifest.get(key)
        table['job_id']=str(job.relative_to(root))
        table['result_file']=str(path.relative_to(root))
        # Include dataset fingerprint to aid cross-job provenance checking.
        hashes={}
        for audit in sorted(job.rglob('data_manifest.json')):
            info=json.loads(audit.read_text(encoding='utf-8'))
            digest=hashlib.sha256(json.dumps(info['splits'],sort_keys=True).encode()).hexdigest()
            if info['dataset'] in hashes and hashes[info['dataset']]!=digest:
                raise RuntimeError(f'Conflicting split fingerprints in {job}')
            hashes[info['dataset']]=digest
        table['split_fingerprint']=table['dataset'].map(hashes)
        table['environment_fingerprint']=hashlib.sha256(json.dumps(manifest.get('versions',{}),sort_keys=True).encode()).hexdigest()
        if table.duplicated(['dataset','seed','training_stage']).any():
            raise RuntimeError(f'Duplicate dataset/seed/stage rows: {path}')
        parts.append(table)
    if not parts: raise RuntimeError('No completed jobs found. Run experiments first.')
    raw=pd.concat(parts,ignore_index=True,sort=False)
    # Keep job_id and environment in grouping; do not pool different seeds/replicates automatically.
    keys=['experiment','backbone','dataset','training_stage','batch_protocol','budget_mode','run_name','job_id',
          'split_fingerprint','environment_fingerprint','max_epochs','patience','actual_device','cuda_device']
    grouped=raw.groupby(keys,dropna=False)
    columns=[c for c in ('macro_f1','weighted_f1','accuracy','params_m','latency_ms','peak_vram_mb',
                        'flops_reduction_vs_original_full_pct','param_reduction_pct','budget_mae') if c in raw]
    agg=grouped[columns].agg(['mean','std']); agg.columns=[f'{x}_{y}' for x,y in agg.columns]
    summary=agg.join(grouped['seed'].nunique().rename('n_seeds_completed')).reset_index()
    return raw,summary,skipped


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root',type=Path,default=Path('results'))
    p.add_argument('--output-dir',type=Path,default=Path('results/collected'))
    a=p.parse_args(); root=a.results_root.resolve(); dest=a.output_dir.resolve()
    raw,summary,skipped=collect(root)
    dest.mkdir(parents=True,exist_ok=True)
    raw.to_csv(dest/'all_test_raw.csv',index=False)
    summary.to_csv(dest/'all_test_summary.csv',index=False)
    (dest/'skipped_incomplete_jobs.json').write_text(json.dumps(skipped,indent=2),encoding='utf-8')
    print(f'Collected {len(raw)} rows, {len(summary)} groups; skipped {len(skipped)} incomplete jobs.')
    print('Do not merge groups unless split, model/training protocol, device and environment are comparable.')

if __name__=='__main__': main()
