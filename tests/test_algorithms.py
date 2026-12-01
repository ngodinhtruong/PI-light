"""Offline checks; no pretrained checkpoint or public dataset download."""
import numpy as np
import pytest
import torch

# Implementation configuration imports Transformers; make missing dependency explicit.
pytest.importorskip('transformers')


def test_frozen_pi_features():
    from src.pi_light.features import PI_DIM, build_pi_matrix
    from src.pi_light.budget import pi_difficulty, target_budget_from_pi
    from src.pi_light import config as cfg
    texts=['Profits rose and revenue increased.', 'The company missed expectations.', 'abcxyz']
    a=build_pi_matrix(texts)
    assert PI_DIM==40 and a.shape==(3,40) and np.isfinite(a).all()
    assert np.array_equal(a,build_pi_matrix(texts))
    cfg.BUDGET_MODE='pi_adaptive_flops'
    d=pi_difficulty(torch.from_numpy(a))
    b=target_budget_from_pi(torch.from_numpy(a))
    assert torch.isfinite(d).all() and torch.isfinite(b).all()
    assert bool((b>=cfg.BUDGET_MIN).all() and (b<=cfg.BUDGET_MAX).all())
    assert target_budget_from_pi(torch.zeros(1,40)).item()==pytest.approx(.5)


def test_fp32_flops_budget_and_gradients():
    from src.pi_light.budget import soft_flops_ratio
    class Geometry:
        hidden_size=768; intermediate_size=3072; num_layers=12
    p=torch.full((2,12,2),.5,dtype=torch.float16,requires_grad=True)
    r=soft_flops_ratio(p,torch.ones((2,160),dtype=torch.long),Geometry())
    assert r.dtype==torch.float32 and torch.isfinite(r).all()
    assert torch.allclose(r,torch.full_like(r,.5))
    r.mean().backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()


def test_adtp_and_skipgpt_sanity():
    from src.adaptive_baselines.runner import baseline_algorithm_sanity
    from src.adaptive_baselines.skipgpt import LoRALinear
    baseline_algorithm_sanity()
    devices=['cpu']+(['cuda'] if torch.cuda.is_available() else [])
    for device in devices:
        base=torch.nn.Linear(8,4,device=device,dtype=torch.float32)
        lora=LoRALinear(base,rank=2)
        assert lora.A.weight.device==base.weight.device==lora.B.weight.device
        assert lora.A.weight.dtype==base.weight.dtype
        x=torch.randn(2,8,device=device)
        assert torch.allclose(lora(x),base(x))
        lora(x).sum().backward()
        assert lora.B.weight.grad is not None


def test_import_all_implementations_without_downloads():
    import importlib
    import pathlib
    root=pathlib.Path(__file__).resolve().parents[1]
    for path in (root/'src').rglob('*.py'):
        module='.'.join(path.relative_to(root).with_suffix('').parts)
        importlib.import_module(module)


def test_tiny_random_bert_routing_and_dense():
    from transformers import BertConfig, BertModel
    from src.pi_light.model import AdaptivePruningBERT
    from src.pi_light import config as pcfg
    from src.dense_backbones.model import DenseOriginalBERT
    pcfg.DEVICE=torch.device('cpu')
    config=BertConfig(vocab_size=73,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,
                      hidden_dropout_prob=0.,attention_probs_dropout_prob=0.)
    model=AdaptivePruningBERT(backbone=BertModel(config))
    ids=torch.randint(5,72,(2,12)); mask=torch.ones_like(ids); mask[1,9:]=0
    pi=torch.zeros(2,40)
    logits,probs,hard=model(ids,mask,pi_features=pi,return_route=True)
    assert logits.shape==(2,3) and probs.shape==hard.shape==(2,2,2)
    logits.sum().backward()
    assert model.classifier[1].weight.grad is not None
    model.eval()
    with torch.no_grad():
        z=model(ids[:1],mask[:1],pi_features=pi[:1],hard_skip=True)
    assert z.shape==(1,3)
    dense=DenseOriginalBERT(backbone=BertModel(config))
    assert dense(ids,mask).shape==(2,3)
