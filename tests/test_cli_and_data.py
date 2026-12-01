import json
from collections import Counter

import numpy as np
import pytest

from experiments.cli import parser, expand
from src.common.backbones import BACKBONES, batch_settings
from src.common.data import load_financial_dataset, _score_to_label


def plan(*args):
    return expand(parser().parse_args(args))


def test_all_grid():
    jobs=plan('--experiment','all','--backbone','all','--dataset','ds100','--seed','42')
    assert len(jobs)==17
    assert Counter(j['experiment'] for j in jobs)['pi_light']==5
    assert Counter(j['experiment'] for j in jobs)['dense']==5
    assert len({j['output_dir'] for j in jobs})==17


def test_source_defaults():
    p=plan('--experiment','pi_light')[0]
    assert p['backbone']=='bert_mini' and len(p['datasets'])==3
    assert p['seeds']==[42,123,2026]
    assert len(plan('--experiment','dense'))==5
    assert len(plan('--experiment','baselines'))==6
    assert plan('--experiment','ad_tp')[0]['datasets'][-1]=='sentfin'
    with pytest.raises(ValueError): plan('--experiment','skipgpt','--backbone','bert_medium')
    with pytest.raises(ValueError): plan('--experiment','dense','--dataset','sentfin')


def test_separate_output_namespaces():
    a=plan('--experiment','pi_light')[0]
    b=plan('--experiment','pi_light','--seed','42')[0]
    c=plan('--experiment','pi_light','--budget-mode','fixed_gate')[0]
    assert len({x['output_dir'] for x in (a,b,c)})==3
    for k in BACKBONES:
        micro,accum=batch_settings(k,'effective128')
        assert micro*accum==128
        assert batch_settings(k,'per_backbone')[1]==1


def test_ds100_stratified_split_and_manifest(tmp_path):
    source=tmp_path/'Sentences_AllAgree.txt'
    source.write_text('\n'.join(f'{label} example {i}@{label}' for label in ('negative','neutral','positive') for i in range(100)),encoding='latin-1')
    audit=tmp_path/'audit'
    frame,split=load_financial_dataset('ds100',tmp_path,audit)
    assert len(frame)==300
    assert [len(split[k]['y']) for k in ('train','val','test')]==[270,15,15]
    for k in split: assert len(np.unique(split[k]['y']))==3
    sets=[set(split[k]['text']) for k in ('train','val','test')]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    first=json.loads((audit/'data_manifest.json').read_text())
    load_financial_dataset('ds100',tmp_path,audit)
    assert first==json.loads((audit/'data_manifest.json').read_text())
    source.write_text(source.read_text(encoding='latin-1').replace('positive example 0','changed example 0'),encoding='latin-1')
    with pytest.raises(RuntimeError,match='Dataset split changed'): load_financial_dataset('ds100',tmp_path,audit)


def test_fiqa_threshold_boundaries():
    assert [_score_to_label(x) for x in (-.21,-.2,0,.2,.21)]==['negative','neutral','neutral','neutral','positive']
