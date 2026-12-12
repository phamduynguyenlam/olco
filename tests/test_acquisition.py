"""Evaluated conditional teacher acquisition (acquisition-ppo / acquisition-nll)."""
import csv
import json
import math

import pytest
import torch

from conditional_transfer import acquisition as acquisition_module
from conditional_transfer.acquisition import AcquisitionOLCO, rank_nll_weights
from conditional_transfer.improvement_teacher import SampledTeacherContext, joint_log_probs
from environment.runner import train
from main_olco import Config, parser
from utils.checkpoints import load_checkpoint
from utils.olco_utils import make_policy, policy_metadata
from utils.rewards import rank_advantages


def acquisition(algorithm='acquisition-ppo', **overrides):
    settings = dict(algorithm=algorithm,n=6,epistasis=1,hidden=5,teacher_candidates=32,classifier_warmup_fe=10,
                    classifier_steps=2,classifier_batch_size=6,ppo_epochs=3,device='cpu')
    settings.update(overrides)
    return Config(**settings).validate()


def fitness(X):
    # Deterministic toy objective: weighted bit count.
    return (X.double()*torch.arange(1,X.shape[1]+1,dtype=torch.double)).sum(1)


def run_round(strategy, count=None):
    X = strategy.sample_solutions(count)
    acquired = strategy._acquisition
    rewards = fitness(X)
    return X,acquired,strategy.updateDistribution(X,rewards)


@pytest.mark.parametrize('algorithm',['acquisition-ppo','acquisition-nll'])
def test_defaults_follow_the_specification(algorithm):
    config = Config(algorithm=algorithm).validate()
    assert (config.classifier_type,config.teacher_score_transform,config.teacher_score_power)==('pairwise','identity',1.)
    assert (config.classifier_warmup_fe,config.teacher_candidates,config.batch_size)==(200,128,10)
    assert (config.ppo_epochs,config.lr,config.ppo_clip,config.grad_clip,config.ppo_kl_coef)==(50,.001,.2,10.,1.)
    assert (config.hidden,config.layers,config.acquisition_warmup_update)==(20,1,'skip')
    settings = config.to_dict()
    for name in ('transfer_samples','teacher_audit','teacher_warmup_actor','fresh_ppo_coef','replay_coef'):
        assert name not in settings
    assert ('ppo_clip' in settings)==(algorithm=='acquisition-ppo')
    assert parser().parse_args(['--algorithm',algorithm,'--acquisition-warmup-update','train']).acquisition_warmup_update=='train'


def test_existing_algorithms_keep_their_config():
    for algorithm in ('replay-ct-nll','sequential-ct-nll','classifier-ct-nll','teacher-nll'):
        assert 'acquisition_warmup_update' not in Config(algorithm=algorithm).validate().to_dict()


@pytest.mark.parametrize('overrides',[dict(classifier_type='threshold'),dict(reward='raw'),
    dict(teacher_prior='uniform'),dict(teacher_proposal='mixture'),dict(latent_dim=4),
    dict(teacher_prior_temperature=.9),dict(algorithm='sequential-ct-nll',acquisition_warmup_update='train')])
def test_invalid_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        Config(**{'algorithm':'acquisition-ppo',**overrides}).validate()


def test_rank_nll_weights():
    reference = torch.tensor([2.,4.,6.,8.])
    rewards = torch.tensor([1.,4.,9.,4.])
    expected = torch.tensor([0.,.5,1.,.5],dtype=torch.double)
    torch.testing.assert_close(rank_nll_weights(rewards,reference),(10*expected).softmax(0))
    torch.testing.assert_close(rank_nll_weights(rewards,reference,beta=0),torch.full((4,),.25,dtype=torch.double))
    torch.testing.assert_close(rank_nll_weights(torch.tensor([1.]),reference),torch.ones(1,dtype=torch.double))
    assert torch.isfinite(rank_nll_weights(rewards,reference,beta=1e6)).all()


def test_warmup_selects_uniformly_and_skips_updates():
    strategy = AcquisitionOLCO(acquisition(),2,'cpu')
    before = [p.clone() for p in strategy.policy.parameters()]
    X,acquired,update = run_round(strategy)
    assert X.shape==(10,6) and acquired['anchors'] is None
    assert update['acquisition_status']=='warmup' and update['acquisition_update']=='skipped'
    assert update['generator_updates']==0
    assert all(torch.equal(a,b) for a,b in zip(before,strategy.policy.parameters()))
    # Evaluated endpoints still enter the classifier archive.
    assert strategy.classifier.past_fe==10


def test_warmup_can_train_when_requested():
    strategy = AcquisitionOLCO(acquisition(acquisition_warmup_update='train'),2,'cpu')
    _,_,update = run_round(strategy)
    assert update['acquisition_update']=='trained' and update['generator_updates']==3


def ready_strategy(algorithm='acquisition-ppo', **overrides):
    strategy = AcquisitionOLCO(acquisition(algorithm,**overrides),2,'cpu')
    run_round(strategy)  # warmup round fills the classifier archive with 10 FE
    return strategy


def test_endpoints_preserve_anchor_mapping_and_follow_the_classifier(monkeypatch):
    strategy = ready_strategy()
    favourite = 7

    def logits(candidates, anchors, _margin):
        scores = torch.full((len(anchors),len(candidates)),-40.)
        scores[:,favourite] = 40.
        return scores
    monkeypatch.setattr(strategy.classifier.model,'panel_logits',logits)
    captured = {}
    original = SampledTeacherContext.prepare.__func__

    def prepare(cls, *args, **kwargs):
        captured['panel'] = original(cls,*args,**kwargs)
        return captured['panel']
    monkeypatch.setattr(SampledTeacherContext,'prepare',classmethod(prepare))
    X = strategy.sample_solutions(7)
    acquired = strategy._acquisition
    panel = captured['panel']
    assert X.shape==(7,6) and acquired['anchors'].shape==(7,6)
    assert torch.equal(acquired['source'],torch.full((7,),favourite))
    assert torch.equal(X,panel.pool[favourite].expand(7,-1))
    assert acquired['info']['acquisition_status']=='classifier'
    assert acquired['info']['acquisition_selected_score_mean']==pytest.approx(1.)


def test_invalid_anchor_gets_an_independent_behavior_fallback(monkeypatch):
    strategy = ready_strategy()
    original = SampledTeacherContext.prepare.__func__

    def prepare(cls, *args, **kwargs):
        panel = original(cls,*args,**kwargs)
        keep = slice(1,None)  # anchor 0 has no valid teacher distribution
        return cls(panel.pool,panel.weights[keep],panel.novel,panel.metrics,panel.anchor_indices[keep],
                   panel.scores[keep],panel.latents)
    monkeypatch.setattr(SampledTeacherContext,'prepare',classmethod(prepare))
    X,acquired,update = run_round(strategy)
    assert X.shape==(10,6)
    assert acquired['source'][0]==-1 and (acquired['source'][1:]>=0).all()
    assert update['acquisition_fallback_count']==1 and update['acquisition_valid_anchors']==9
    assert strategy.classifier.past_fe==20


def test_ppo_uses_endpoints_ranks_and_behavior_prefixes(monkeypatch):
    strategy = ready_strategy()
    calls = []
    original = acquisition_module.fresh_actor_terms

    def record(live, old, actions, advantages, clip, entropy_coef):
        calls.append((old,actions,advantages,clip))
        return original(live,old,actions,advantages,clip,entropy_coef)
    monkeypatch.setattr(acquisition_module,'fresh_actor_terms',record)
    X = strategy.sample_solutions()
    behavior = strategy._behavior
    rewards = fitness(X)
    update = strategy.updateDistribution(X,rewards)
    expected_old = behavior.action_logits(X,torch.empty(10,0)).log_softmax(-1)
    assert len(calls)==1+strategy.config.ppo_epochs+1
    for old,actions,advantages,clip in calls:
        assert actions is X and clip==.2
        torch.testing.assert_close(old,expected_old)
        torch.testing.assert_close(advantages,rank_advantages(rewards))
    assert update['acquisition_update']=='trained' and math.isfinite(update['ppo_actor_loss'])


def test_nll_is_rank_weighted_on_endpoints():
    strategy = ready_strategy('acquisition-nll')
    X = strategy.sample_solutions()
    rewards = fitness(X)
    with torch.no_grad():
        log_probs = joint_log_probs(strategy.policy,X).double()
    reference = rewards.new_tensor(sorted(strategy.classifier.known_fitness.values(),reverse=True)[:128])
    weights = rank_nll_weights(rewards,reference)
    expected = -(weights*log_probs).sum().item()/X.shape[1]
    update = strategy.updateDistribution(X,rewards)
    assert update['transfer_nll_before']==pytest.approx(expected,rel=1e-5)
    assert update['transfer_nll_after']<update['transfer_nll_before']
    assert 'ppo_actor_loss' not in update


@pytest.mark.parametrize('algorithm',['acquisition-ppo','acquisition-nll'])
def test_anchors_do_not_enter_the_update(algorithm):
    results = []
    for corrupt in (False,True):
        torch.manual_seed(0)
        strategy = ready_strategy(algorithm)
        X = strategy.sample_solutions()
        if corrupt:
            strategy._acquisition['anchors'] = 1-strategy._acquisition['anchors']
        strategy.updateDistribution(X,fitness(X))
        results.append([p.detach().clone() for p in strategy.policy.parameters()])
    assert all(torch.equal(a,b) for a,b in zip(*results))


@pytest.mark.parametrize('algorithm',['acquisition-ppo','acquisition-nll'])
def test_runs_spend_exactly_the_budget_and_resume(tmp_path,algorithm):
    config = acquisition(algorithm,budget=27,out=str(tmp_path/algorithm))
    result = train(config)
    assert result['fe']==result['objective_evaluations']==27
    with (tmp_path/algorithm/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row['fe']) for row in rows]==[10,20,27]
    assert [int(row['acquisition_anchors']) for row in rows]==[10,10,7]
    assert [row['acquisition_status'] for row in rows]==['warmup','classifier','classifier']
    assert [row['acquisition_update'] for row in rows]==['skipped','trained','trained']
    # The classifier is fitted (with gradients) before selection in every post-warmup round.
    assert [int(row['transfer_classifier_steps']) for row in rows]==[0,2,2]
    assert all(math.isfinite(float(row['transfer_classifier_train_bce'])) for row in rows[1:])
    assert 'teacher_audit_pairs' not in rows[0]
    saved = json.loads((tmp_path/algorithm/'config.json').read_text())
    assert saved['objective_id']==('acquisition-ppo-v2' if algorithm=='acquisition-ppo' else 'acquisition-nll-v2')
    _,payload = load_checkpoint(tmp_path/algorithm/'checkpoint.pt')
    assert payload['restored_classifier'].past_fe==27


def test_metadata_describes_the_acquisition_objective():
    config = acquisition('acquisition-nll')
    meta = policy_metadata(make_policy(config,2,'cpu'),config)
    assert meta['ratio_scope']=='none' and meta['actor'].startswith('exponential-elite-archive-percentile')
    config = acquisition()
    assert policy_metadata(make_policy(config,2,'cpu'),config)['actor'].startswith('teacher-guided-off-policy')
