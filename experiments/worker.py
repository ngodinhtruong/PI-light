"""Run one planned job with an isolated module state and explicit exit code."""
import importlib
import json
import sys
from pathlib import Path
import traceback


def main():
    job=json.loads(sys.argv[1])
    module='dense_backbones' if job['experiment']=='dense' else job['experiment']
    path=Path(job['output_dir'])
    path.mkdir(parents=True,exist_ok=True)
    status={'experiment':job['experiment'],'backbone':job['backbone'],'status':'running'}
    marker=path/'job_status.json'
    def save(): marker.write_text(json.dumps(status,indent=2),encoding='utf-8')
    save()
    try:
        ok=importlib.import_module('experiments.'+module).run(job)
        status['status']='completed' if ok else 'failed'
        return int(not ok)
    except Exception as e:
        status.update(status='failed', error=f'{type(e).__name__}: {e}')
        traceback.print_exc()
        return 1
    finally: save()

if __name__=='__main__': raise SystemExit(main())
