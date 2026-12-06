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
                 transfer_samples=0).validate()
    # Middle and high fitness dominate the low endpoint under the actual prior.
    X = torch.tensor([[0,0],[0,1],[1,0]])
    elites = [dict(solution=x,fitness=f) for x,f in zip(X,[1.,100.,101.],strict=True)]
    diagnostics = {}
    teacher = ConditionalTransferContext.prepare(X[:2],torch.tensor([0.,101.]),elites,cfg,
        torch.Generator(),prior_diagnostics=diagnostics,margin_schedule=RetainedMassMargin(cfg))
    assert diagnostics['transfer_margin_base_anchors']==1
    assert diagnostics['transfer_margin']==1
    assert diagnostics['transfer_unique_endpoints']==2
    assert teacher.eligible.tolist()==[[False,True,True]]
    assert replace(cfg,transfer_margin_schedule='fixed',transfer_delta=2.).validate().transfer_delta==2.
    with pytest.raises(ValueError,match='requires --transfer-teacher empirical'):
        replace(cfg,transfer_teacher='classifier').validate()
