"""Latent-conditioned sequential-ct-nll: panel, endpoint and KL latents."""
import csv
import json
import math
from types import SimpleNamespace

import pytest
import torch

from conditional_transfer.classifier import PairwiseClassifierTeacher
from conditional_transfer.improvement_teacher import SampledTeacherContext, joint_log_probs
from conditional_transfer.strategy import ConditionalOLCO
from conditional_transfer.trainer import train_sequential_nll
from environment.runner import train
from main_olco import Config, parser
from utils.checkpoints import load_checkpoint
from utils.loss import sampled_endpoint_nll
from utils.olco_utils import make_policy, policy_metadata


def sequential(**overrides):
    settings = dict(algorithm='sequential-ct-nll',n=5,epistasis=1,hidden=5,latent_dim=3,teacher_candidates=32,
                    classifier_margin_schedule='fixed',teacher_audit=False,device='cpu')
    settings.update(overrides)
    return Config(**settings).validate()


def fitted_classifier(config):
    classifier = PairwiseClassifierTeacher(config,(2,)*config.n,'cpu')
    classifier.mu0,classifier.s0 = 0.,1.
    return classifier


def latent_policy(config):
    policy = make_policy(config,2,'cpu')
    with torch.no_grad():
        # Make the latent visibly change the conditionals.
        policy.latent_weight.normal_(std=2.,generator=torch.Generator().manual_seed(9))
    return policy.eval().requires_grad_(False)


def test_config_accepts_latent_sequential_and_keeps_old_tags():
    assert sequential().latent_dim==3
    assert sequential(sequential_latent='panel').to_dict()['sequential_latent']=='panel'
    assert sequential().to_dict()['sequential_latent']=='anchor'
    assert 'sequential_latent' not in sequential(latent_dim=0).to_dict()
    assert parser().parse_args(['--sequential-latent','panel']).sequential_latent=='panel'


@pytest.mark.parametrize('overrides',[
    dict(latent_dim=0,sequential_latent='panel'),
    dict(algorithm='classifier-ct-nll',latent_dim=3),
    dict(algorithm='replay-ct-nll',latent_dim=3,sequential_latent='panel'),
    dict(teacher_prior_temperature=.9),
    dict(sequential_latent='generation')])
def test_invalid_latent_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        Config(**{'algorithm':'sequential-ct-nll','latent_dim':3,**overrides}).validate()


def test_metadata_describes_latents_only_when_conditioned():
    config = sequential(sequential_latent='panel')
    meta = policy_metadata(make_policy(config,2,'cpu'),config)
    assert meta['teacher_endpoint_latent']=='panel-candidate'
    assert meta['teacher_panel_latent']=='fresh-gaussian-per-candidate'
    plain = sequential(latent_dim=0)
    assert 'teacher_endpoint_latent' not in policy_metadata(make_policy(plain,2,'cpu'),plain)


@pytest.mark.parametrize('source',['classifier','empirical'])
def test_panel_is_drawn_at_recorded_fresh_latents(source):
    config = sequential(sequential_teacher=source)
    classifier = fitted_classifier(config)
    for value in range(32):
        classifier.known_fitness[bytes((value>>i)&1 for i in range(5))] = float(value)
    policy = latent_policy(config)
    anchors = torch.tensor([[0,1,0,1,0],[1,1,1,0,0]])
    if source=='classifier':
        panel = SampledTeacherContext.prepare(classifier,policy,anchors,None,torch.Generator().manual_seed(3),
                                              torch.Generator().manual_seed(4),latent_rng=torch.Generator().manual_seed(5))
    else:
        panel = SampledTeacherContext.from_known_fitness(classifier,policy,anchors,torch.tensor([3.,10.]),
            torch.Generator().manual_seed(3),latent_rng=torch.Generator().manual_seed(5))
    expected = torch.randn(32,3,generator=torch.Generator().manual_seed(5))
    torch.testing.assert_close(panel.latents,expected)
    torch.testing.assert_close(panel.pool,policy.sample(expected,generator=torch.Generator().manual_seed(3)))
    with pytest.raises(ValueError,match='latent RNG'):
        SampledTeacherContext.prepare(classifier,policy,anchors,None,torch.Generator(),torch.Generator())


def test_unconditional_panel_keeps_empty_latents():
    config = sequential(latent_dim=0)
    policy = make_policy(config,2,'cpu').eval()
    panel = SampledTeacherContext.prepare(fitted_classifier(config),policy,torch.tensor([[0,1,0,1,0]]),None,
                                          torch.Generator().manual_seed(3),torch.Generator().manual_seed(4))
    assert panel.latents.shape==(32,0)


@pytest.mark.parametrize('mode',['anchor','panel'])
def test_endpoint_latents_follow_the_selected_mode(mode):
    strategy = ConditionalOLCO(sequential(sequential_latent=mode),2,'cpu')
    generation = torch.arange(12.).reshape(4,3)
    panel = SimpleNamespace(anchor_indices=torch.tensor([1,3]),latents=-torch.arange(30.).reshape(10,3))
    indices = torch.tensor([[0,2,5],[9,9,1]])
    latents = strategy._sequential_endpoint_latents(panel,generation)(indices)
    if mode=='anchor':
        expected = generation[[1,1,1,3,3,3]]
    else:
        expected = panel.latents[[0,2,5,9,9,1]]
    assert torch.equal(latents,expected)
    assert ConditionalOLCO(sequential(latent_dim=0),2,'cpu')._sequential_endpoint_latents(panel,generation) is None


def test_nll_and_kl_are_scored_at_the_given_latents():
    config = sequential(sequential_nll_epochs=1,transfer_samples=2)
    policy = latent_policy(config).requires_grad_(True)
    pool = torch.tensor([[1,0,1,1,0],[0,0,1,0,1]])
    panel = SimpleNamespace(pool=pool,sample_indices=lambda count,_: torch.tensor([[0,1]]))
    endpoint = torch.randn(2,3,generator=torch.Generator().manual_seed(1))
    reg_latent = torch.randn(4,3,generator=torch.Generator().manual_seed(2))
    reg = policy.sample(reg_latent,generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        old = policy.action_logits(reg,reg_latent).log_softmax(-1)
        expected = sampled_endpoint_nll(joint_log_probs(policy,pool,endpoint),dimension=5).item()
        unconditional = sampled_endpoint_nll(joint_log_probs(policy,pool,torch.zeros(2,3)),dimension=5).item()
    _,metrics = train_sequential_nll(policy,torch.optim.SGD(policy.parameters(),lr=0.),panel,config,
        torch.Generator(),reg,old,reg_latent=reg_latent,endpoint_latents=lambda indices: endpoint)
    assert metrics['transfer_nll_before']==pytest.approx(expected)
    assert metrics['transfer_nll_before']!=pytest.approx(unconditional)
    # The frozen post-PPO conditionals match at the same latents, so KL starts at zero.
    assert metrics['sequential_nll_kl_before']==pytest.approx(0.,abs=1e-7)


@pytest.mark.parametrize('source,mode',[('classifier','anchor'),('classifier','panel'),('empirical','anchor')])
def test_latent_runs_train_the_latent_weights_and_resume(tmp_path,source,mode):
    config = sequential(sequential_teacher=source,sequential_latent=mode,budget=24,batch_size=4,ppo_epochs=2,
        sequential_nll_epochs=2,sequential_kl_samples=3,classifier_steps=2,classifier_warmup_fe=4,
        classifier_batch_size=6,teacher_candidates=64,classifier_margin_schedule='warmup-range',
        out=str(tmp_path/mode))
    result = train(config)
    assert result['fe']==result['objective_evaluations']==24
    with (tmp_path/mode/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    active = [row for row in rows if row['teacher_status']=='active']
    if source=='classifier':
        assert active
    for row in active:
        for key in ('transfer_nll_after','sequential_nll_kl_after','grad_norm'):
            assert math.isfinite(float(row[key]))
    saved = json.loads((tmp_path/mode/'config.json').read_text())
    assert saved['latent_dim']==3 and saved['sequential_latent']==mode
    policy,payload = load_checkpoint(tmp_path/mode/'checkpoint.pt')
    assert payload['resolved_config'].sequential_latent==mode
    initial = make_policy(config,2,'cpu').latent_weight
    assert not torch.equal(policy.latent_weight,initial)
