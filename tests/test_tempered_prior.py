"""Tempered sequential teacher target (q_s * s)^tau with proposal q_s."""
import csv
import itertools
import json
import math

import pytest
import torch

from conditional_transfer.classifier import PairwiseClassifierTeacher
from conditional_transfer.improvement_teacher import (SampledTeacherContext, joint_log_probs,
    target_kl, tempered_prior_log_mass)
from environment.runner import train
from main_olco import Config, parser
from utils.checkpoints import load_checkpoint
from utils.olco_utils import make_policy, policy_metadata


def sequential(**overrides):
    settings = dict(algorithm='sequential-ct-nll',n=5,epistasis=1,hidden=5,teacher_candidates=32,
                    classifier_margin_schedule='fixed',teacher_audit=False,device='cpu')
    settings.update(overrides)
    return Config(**settings).validate()


def fitted_classifier(config):
    classifier = PairwiseClassifierTeacher(config,(2,)*config.n,'cpu')
    classifier.mu0,classifier.s0 = 0.,1.
    return classifier


def test_log_mass_is_the_entropy_regularized_improvement_step():
    log_s = torch.tensor([[0.,1.,2.]],dtype=torch.double)
    log_q = torch.tensor([-1.,-2.,-4.],dtype=torch.double)
    tau = .75
    mass = tempered_prior_log_mass(log_s,log_q,tau)
    # (q * s)^tau / q, normalized over the panel.
    expected = ((log_q.exp()*log_s.exp())**tau/log_q.exp())
    torch.testing.assert_close(mass.softmax(1),expected/expected.sum(1,keepdim=True))
    torch.testing.assert_close(tempered_prior_log_mass(log_s,log_q,1.),log_s)


def test_target_kl_estimate():
    assert target_kl(torch.full((2,4),.25,dtype=torch.double))==pytest.approx(0.)
    one_hot = torch.tensor([[1.,0.,0.,0.]],dtype=torch.double)
    assert target_kl(one_hot)==pytest.approx(math.log(4))
    assert target_kl(torch.empty(0,4))is None


@pytest.mark.parametrize('tau',[1.,.8,.5])
def test_classifier_panel_weights_match_closed_form(tau):
    config = sequential(teacher_prior_temperature=tau)
    classifier = fitted_classifier(config)
    policy = make_policy(config,2,'cpu').eval().requires_grad_(False)
    anchors = torch.tensor([[0,1,0,1,0],[1,1,1,0,0]])
    panel = SampledTeacherContext.prepare(classifier,policy,anchors,None,
                                          torch.Generator().manual_seed(3),torch.Generator().manual_seed(4))
    log_score = config.teacher_score_power*panel.scores
    log_q = joint_log_probs(policy,panel.pool).double()
    expected = (tau*log_score+(tau-1)*log_q).softmax(1)
    torch.testing.assert_close(panel.weights,expected)
    assert panel.metrics['teacher_target_kl']==pytest.approx(target_kl(expected))


@pytest.mark.parametrize('tau',[1.,.7])
def test_empirical_panel_tempers_only_the_post_ppo_factor(tau):
    config = sequential(sequential_teacher='empirical',teacher_prior_temperature=tau,teacher_candidates=64)
    classifier = fitted_classifier(config)
    for x in itertools.product((0,1),repeat=5):
        classifier.known_fitness[bytes(x)] = float(sum(x))
    policy = make_policy(config,2,'cpu').eval().requires_grad_(False)
    rewards = torch.tensor([1.,3.,5.])
    panel = SampledTeacherContext.from_known_fitness(classifier,policy,None,rewards,torch.Generator().manual_seed(5))
    fitness = panel.pool.sum(1).double()
    eligible = fitness[None,:]>=rewards.double()[:,None]+classifier.margin
    rows = eligible.any(1).nonzero(as_tuple=True)[0]
    assert torch.equal(panel.anchor_indices,rows)
    log_q = joint_log_probs(policy,panel.pool).double()
    mass = torch.where(eligible[rows],(tau-1)*log_q,torch.tensor(-torch.inf,dtype=torch.double))
    torch.testing.assert_close(panel.weights,mass.softmax(1))
    assert torch.equal(panel.scores,eligible[rows].double())


@pytest.mark.parametrize('overrides',[dict(teacher_prior_temperature=0.),dict(teacher_prior_temperature=-.5),
    dict(teacher_prior_temperature=1.5),dict(teacher_prior_temperature=float('nan')),
    dict(algorithm='classifier-ct-nll',teacher_prior_temperature=.9),
    dict(algorithm='replay-ct-nll',teacher_prior_temperature=.9)])
def test_invalid_temperature_is_rejected(overrides):
    with pytest.raises(ValueError):
        Config(**{'algorithm':'sequential-ct-nll',**overrides}).validate()


def test_default_keeps_config_and_metadata_unchanged():
    default = sequential()
    assert 'teacher_prior_temperature' not in default.to_dict()
    assert sequential(teacher_prior_temperature=.9).to_dict()['teacher_prior_temperature']==.9
    assert parser().parse_args(['--teacher-prior-temperature','0.9']).teacher_prior_temperature==.9
    policy = make_policy(default,2,'cpu')
    assert 'teacher_weight' not in policy_metadata(policy,default)
    tempered = sequential(teacher_prior_temperature=.9)
    assert policy_metadata(policy,tempered)['teacher_target']=='(post-ppo-times-classifier-score)^0.9'


@pytest.mark.parametrize('source',['classifier','empirical'])
def test_tempered_runs_are_finite_and_resumable(tmp_path,source):
    config = sequential(sequential_teacher=source,teacher_prior_temperature=.9,budget=24,batch_size=4,
        ppo_epochs=2,sequential_nll_epochs=2,sequential_kl_samples=3,classifier_steps=2,classifier_warmup_fe=4,
        classifier_batch_size=6,teacher_candidates=64,classifier_margin_schedule='warmup-range',
        out=str(tmp_path/source))
    result = train(config)
    assert result['fe']==result['objective_evaluations']==24
    with (tmp_path/source/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    active = [row for row in rows if row['teacher_status']=='active']
    assert active
    for row in active:
        for key in ('teacher_target_kl','teacher_weight_ess','transfer_nll_after','grad_norm'):
            assert math.isfinite(float(row[key]))
        assert float(row['teacher_target_kl'])>=-1e-12
    saved = json.loads((tmp_path/source/'config.json').read_text())
    assert saved['teacher_prior_temperature']==.9
    _,payload = load_checkpoint(tmp_path/source/'checkpoint.pt')
    assert payload['resolved_config'].teacher_prior_temperature==.9
