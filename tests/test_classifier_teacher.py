from dataclasses import replace
from itertools import product
import math

import pytest
import torch

from benchmarks.nasbench101 import ACTION_SIZES
from conditional_transfer.classifier import ClassifierTeacher, improvement_labels, validation_key
from conditional_transfer.classifier_panel import _uniform_solutions
from main_olco import Config


def config(**overrides):
    defaults = dict(algorithm='teacher-nll',n=6,epistasis=1,hidden=5,layers=1,embedding_dim=3,
                    classifier_hidden=8,classifier_steps=2,classifier_batch_size=8,
                    classifier_warmup_fe=5,teacher_candidates=8,teacher_uniform_prob=.5,
                    batch_size=5,budget=12,ppo_epochs=2,device='cpu')
    return Config(**({'classifier_margin_schedule':'fixed'} | defaults | overrides)).validate()


def test_default_classifier_margin_freezes_first_warmup_range():
    cfg = Config(n=3,problem='nasbench101',classifier_warmup_fe=4,budget=12)
    teacher = ClassifierTeacher(cfg,(2,)*3,'cpu')
    teacher.observe(torch.tensor([[0,0,0],[0,0,1],[0,1,0],[0,1,1],[1,0,0]]),
                    torch.tensor([0.,.8,.85,.9,1.]))
    assert teacher.margin==pytest.approx(.0045)
    teacher.observe(torch.tensor([[1,0,1],[1,1,0],[1,1,1]]),torch.tensor([.2,.6,.8]))
    assert teacher.margin==pytest.approx(.003)
    thresholds,_ = teacher.thresholds(torch.tensor([.85]))
    assert thresholds.item()==pytest.approx(.853)
    restored = ClassifierTeacher(cfg,(2,)*3,'cpu')
    restored.load_state_dict(teacher.state_dict())
    assert restored.margin==teacher.margin


def rng(seed=7):
    return torch.Generator().manual_seed(seed)


def test_warmup_threshold_labels_and_frozen_stats():
    cfg = config(n=4,problem='nk',classifier_warmup_fe=6)
    classifier = ClassifierTeacher(cfg,(2,)*4,'cpu')
    X = torch.tensor(list(product((0,1),repeat=4)))
    low = torch.full((8,),.6,dtype=torch.double)
    anchors = torch.tensor([.59,.60,.65],dtype=torch.double)
    labels = improvement_labels(torch.full_like(anchors,.60),anchors)
    assert labels.tolist()==[1.,0.,0.]
    assert classifier.fit(anchors,rng(),rng(8))['transfer_classifier_status']=='warmup'
    classifier.observe(X[:8],low)
    assert classifier.fit(anchors,rng(),rng(8))['transfer_classifier_status']=='no_fitness_dispersion'
    higher = torch.linspace(.61,.68,8,dtype=torch.double)
    classifier.observe(X[8:],higher)
    metrics = classifier.fit(anchors,rng(),rng(8))
    assert metrics['transfer_classifier_ready'] and metrics['transfer_classifier_steps']==2
    assert all(math.isfinite(metrics[f'transfer_classifier_{split}_{stat}'])
               for split in ('train','validation') for stat in ('bce','brier','accuracy'))
    assert classifier.mu0==pytest.approx(torch.cat((low,higher)).mean().item())
    assert classifier.s0==pytest.approx(torch.cat((low,higher)).std(unbiased=False).item())
    assert classifier.s0<1.
    assert all(not validation_key(key) for key,_ in classifier.training)
    assert all(validation_key(key) for key,_ in classifier.validation)
    with pytest.raises(ValueError,match='Conflicting fitness'):
        classifier.observe(X[:1],torch.tensor([.61]))
    before = (classifier.mu0,classifier.s0)
    classifier.observe(X[:8],low)
    classifier.fit(anchors+.1,rng(),rng(8))
    assert (classifier.mu0,classifier.s0)==before and classifier.past_fe==24
    assert {int(item['step']) for item in classifier.optimizer.state.values()}=={4}
    other = ClassifierTeacher(cfg,(2,)*4,'cpu')
    other.load_state_dict(classifier.state_dict())
    torch.testing.assert_close(other.logits(X[:3],anchors),classifier.logits(X[:3],anchors))
    assert other.training==classifier.training and other.validation==classifier.validation


def test_classifier_accuracy_uses_half_probability_cutoff(monkeypatch):
    classifier = ClassifierTeacher(config(),(2,)*6,'cpu')
    logits = torch.tensor([0.,1.,-2.,-3.],requires_grad=True)
    labels = torch.tensor([1.,0.,1.,0.])
    monkeypatch.setattr(classifier,'_sample_pairs',lambda *args:(None,None,labels))
    monkeypatch.setattr(classifier,'logits',lambda *args:logits)
    bce,brier,accuracy = classifier._pair_metrics(None,None,None,None)
    torch.testing.assert_close(bce,torch.nn.functional.binary_cross_entropy_with_logits(logits,labels))
    torch.testing.assert_close(brier,(logits.detach().sigmoid()-labels).square().mean())
    assert accuracy.item()==.5 and not accuracy.requires_grad


def test_rank_quantile_thresholds_use_recent_attempts_and_midrank_ties():
    cfg = config(n=4,classifier_signal='rank',classifier_rank_window=4,classifier_rank_rho=.25)
    clf = ClassifierTeacher(cfg,(2,)*4,'cpu')
    X = torch.tensor(list(product((0,1),repeat=4)))
    anchors = torch.arange(6,dtype=torch.double)
    empty,metrics = clf.thresholds(anchors)
    torch.testing.assert_close(empty,anchors)
    assert metrics['transfer_classifier_rank_reference_size']==0
    clf.observe(X[[0,1,2,2,3]],torch.tensor([10.,1.,2.,2.,4.]))
    thresholds,metrics = clf.thresholds(anchors)
    torch.testing.assert_close(thresholds,torch.tensor([1.,2.,2.,4.,4.,5.],dtype=torch.double))
    assert metrics['transfer_classifier_rank_percentile_mean']==pytest.approx((0+.125+.5+.75+.875+1)/6)
    assert metrics['transfer_classifier_rank_reference_size']==4
    assert len(clf.known_fitness)==4 and clf.past_fe==5
    assert not improvement_labels(thresholds,thresholds).any()
    _,sampled,_ = clf._sample_pairs(clf.training,thresholds,rng(),torch.tensor([99.]))
    assert torch.isin(sampled,thresholds).all()
    restored = ClassifierTeacher(cfg,(2,)*4,'cpu')
    restored.load_state_dict(clf.state_dict())
    torch.testing.assert_close(restored.thresholds(anchors)[0],thresholds)
    clf.observe(X[4:5],torch.tensor([9.]))
    assert list(clf.rank_history)==[2.,2.,4.,9.]
    assert list(restored.rank_history)==[1.,2.,2.,4.]
    with pytest.raises(ValueError,match='rank settings mismatch'):
        ClassifierTeacher(replace(cfg,classifier_rank_window=5),(2,)*4,'cpu').load_state_dict(restored.state_dict())


def test_mixed_cardinalities_and_stochastic_repeats():
    cfg = config(n=26,problem='nasbench101',teacher_uniform_prob=1.)
    classifier = ClassifierTeacher(cfg,ACTION_SIZES,'cpu')
    X = torch.zeros((2,26),dtype=torch.long)
    X[:,21] = 2
    classifier.observe(X,torch.tensor([.75,.875]))
    assert classifier.past_fe==2 and len(classifier.training)+len(classifier.validation)==2
    assert classifier.known_fitness[bytes(X[0].tolist())]==.75
    draws = _uniform_solutions(32,classifier.action_sizes,'cpu',rng(3))
    assert len(draws)==32 and (draws<torch.tensor(ACTION_SIZES)).all()
    assert (draws[:,21:]==2).any()
