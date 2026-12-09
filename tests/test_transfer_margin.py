from dataclasses import replace

import pytest
import torch

from conditional_transfer.margin import RetainedMassMargin
from conditional_transfer.teacher import ConditionalTransferContext
from main_olco import Config


def test_retained_mass_warmup_strict_grid_smoothing_and_reset():
    config = Config(transfer_margin_schedule='retained-mass',transfer_margin_warmup_fe=200).validate()
    schedule = RetainedMassMargin(config)
    gaps = torch.tensor([[10,20,40,80,90],[20,30,50,70,90],[30,40,60,80,100]],dtype=torch.double)
    prior = torch.zeros(5,dtype=torch.double)
    assert schedule.advance(200,gaps,prior)['transfer_margin_status']=='warmup'
    metrics = schedule.advance(3,gaps,prior)
    assert metrics['transfer_margin_target']==10 and metrics['transfer_margin']==2
    assert metrics['transfer_margin_protected_fraction']==1
    saved = RetainedMassMargin(config)
    saved.load_state_dict(schedule.state_dict())
    assert saved.advance(3,gaps,prior)==schedule.advance(3,gaps,prior)
    assert schedule.margin==pytest.approx(3.6)
    assert schedule.advance(3,gaps/10,prior)['transfer_margin']==1
    assert schedule.advance(3,-gaps,prior)['transfer_margin_status']=='no_base_teacher'
    assert schedule.margin==0


def test_teacher_reuses_actual_prior_and_counts_unique_endpoints():
    cfg = Config(transfer_margin_schedule='retained-mass',transfer_margin_warmup_fe=0,
                 transfer_margin_rise=1.,transfer_teacher_normalization='raw',replay_temperature=10.,
                 transfer_samples=32).validate()
    # Middle and high fitness dominate the low endpoint under the actual prior.
    X = torch.tensor([[0,0],[0,1],[1,0]])
    elites = [dict(solution=x,fitness=f) for x,f in zip(X,[1.,100.,101.],strict=True)]
    diagnostics = {}
    teacher = ConditionalTransferContext.prepare(torch.tensor([0.,101.]),torch.empty(2,0),elites,cfg,
        torch.Generator().manual_seed(7),diagnostics,margin_schedule=RetainedMassMargin(cfg))
    assert diagnostics['transfer_margin_base_anchors']==1
    assert diagnostics['transfer_margin']==1
    assert diagnostics['transfer_unique_endpoints']==2
    assert set(teacher.columns.flatten().tolist())=={1,2}
    assert replace(cfg,transfer_margin_schedule='fixed',transfer_delta=2.).validate().transfer_delta==2.


@pytest.mark.parametrize('problem,values', [('nk',[.2,.4,.8,1.]),('qubo',[2.,4.,8.,10.]),
                                         ('nasbench101',[0.,.8,.85,.9])])
def test_positive_half_scale_shared_by_replay_and_classifier(problem,values):
    from conditional_transfer.margin import WarmupRangeMargin
    from conditional_transfer.classifier import ClassifierTeacher
    cfg = Config(problem=problem,n=3,budget=12,transfer_margin_warmup_fe=4,classifier_warmup_fe=4)
    schedule = WarmupRangeMargin(cfg)
    classifier = ClassifierTeacher(cfg,(2,)*3,'cpu')
    rewards = torch.tensor(values,dtype=torch.double)
    assert schedule.margin==classifier.margin==cfg.margin_floor
    schedule.observe(rewards)
    classifier.observe(torch.tensor([[0,0,0],[0,0,1],[0,1,0],[0,1,1]]),rewards)
    valid = [x for x in values if problem!='nasbench101' or x>0]
    span = max(valid)-min(valid)
    assert schedule.margin==pytest.approx(.05*span)
    assert classifier.margin==schedule.margin
    # A later outlier must not change the range frozen from warmup.
    schedule.observe(torch.full((8,),100.))
    assert schedule.margin==pytest.approx(.01*span)
    restored = WarmupRangeMargin(cfg)
    restored.load_state_dict(schedule.state_dict())
    assert restored.state_dict()==schedule.state_dict()
    assert restored.margin==schedule.margin


def test_positive_margin_degenerate_range_and_strict_empirical_cutoff():
    from conditional_transfer.margin import WarmupRangeMargin
    cfg = Config(n=2,transfer_margin_warmup_fe=2,budget=10).validate()
    schedule = WarmupRangeMargin(cfg)
    schedule.observe(torch.tensor([1.,1.]))
    assert schedule.margin>0
    # At FE=2, range is zero but the positive floor still excludes equal fitness.
    elites = [dict(solution=torch.tensor([0,0]),fitness=1.)]
    metrics = {}
    context = ConditionalTransferContext.prepare(torch.tensor([1.]),torch.empty(1,0),elites,cfg,
        torch.Generator().manual_seed(7),metrics,margin_schedule=schedule)
    assert context is None and metrics['transfer_margin']==cfg.margin_floor
    assert schedule.fe==2  # prepare must not consume/observe current-round fitness


def test_replay_default_filters_using_same_positive_margin_for_every_anchor():
    from conditional_transfer.margin import WarmupRangeMargin
    cfg = Config(n=2,transfer_margin_warmup_fe=2,budget=10).validate()
    schedule = WarmupRangeMargin(cfg)
    schedule.observe(torch.tensor([0.,100.]))
    elites = [dict(solution=torch.tensor([0,0]),fitness=10.),
              dict(solution=torch.tensor([1,0]),fitness=11.)]
    metrics = {}
    context = ConditionalTransferContext.prepare(torch.tensor([5.,6.]),torch.empty(2,0),elites,cfg,
        torch.Generator().manual_seed(7),metrics,margin_schedule=schedule)
    assert metrics['transfer_margin']==5.
    assert context.anchor_rows.tolist()==[0]
    assert context.columns.unique().tolist()==[1]  # gap equal to tau is excluded
