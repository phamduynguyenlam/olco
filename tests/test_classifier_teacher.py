import csv
from dataclasses import replace
from itertools import product
import math

import pytest
import torch

import conditional_transfer.strategy as strategy_module
from benchmarks.nasbench101 import ACTION_SIZES
from conditional_transfer.classifier import ClassifierTeacher, improvement_labels, validation_key
from conditional_transfer.classifier_panel import _proposal
from conditional_transfer.improvement_teacher import (SampledTeacherContext, VerifiedTeacherEndpoints,
                                                      sampled_endpoint_nll_batches)
from conditional_transfer.strategy import ConditionalOLCO
from conditional_transfer.trainer import train_same_generation
from benchmarks.qubo import QUBO
from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.logging_utils import seed_all
from utils.run_naming import run_directory_name


def config(**overrides):
    defaults = dict(transfer_teacher='classifier',n=6,epistasis=1,hidden=5,layers=1,embedding_dim=3,
                    classifier_hidden=8,classifier_steps=2,classifier_batch_size=8,
                    classifier_warmup_fe=5,teacher_candidates=8,teacher_uniform_prob=.5,
                    batch_size=5,budget=12,ppo_epochs=2,device='cpu')
    return Config(**({'classifier_margin_schedule':'fixed'} | defaults | overrides)).validate()


def test_default_classifier_margin_freezes_first_warmup_range():
    cfg = Config(n=3,problem='nasbench101',classifier_warmup_fe=4,budget=12)
    teacher = ClassifierTeacher(cfg,(2,)*3,'cpu')
    teacher.observe(torch.tensor([[0,0,0],[0,0,1],[0,1,0],[0,1,1],[1,0,0]]),
                    torch.tensor([0.,.8,.85,.9,1.]))
    assert teacher.margin==pytest.approx(.009)
    teacher.observe(torch.tensor([[1,0,1],[1,1,0],[1,1,1]]),torch.tensor([.2,.6,.8]))
    assert teacher.margin==pytest.approx(.006)
    thresholds,_ = teacher.thresholds(torch.tensor([.85]))
    assert thresholds.item()==pytest.approx(.856)
    restored = ClassifierTeacher(cfg,(2,)*3,'cpu')
    restored.load_state_dict(teacher.state_dict())
    assert restored.margin==teacher.margin


def rng(seed=7):
    return torch.Generator().manual_seed(seed)


def test_classifier_config_and_run_name():
    classifier = Config(transfer_teacher='classifier').validate()
    assert Config().transfer_teacher=='empirical'
    assert (classifier.classifier_hidden,classifier.classifier_steps,classifier.classifier_batch_size,
            classifier.classifier_lr,classifier.classifier_warmup_fe)==(128,50,128,.001,200)
    assert classifier.teacher_candidates==128
    assert 'ct-classifier' in run_directory_name(classifier)
    assert 'ct-classifier' not in run_directory_name(Config())
    with pytest.raises(ValueError,match='no true fitness gap'):
        replace(classifier,transfer_loss='relative').validate()
    replace(classifier,transfer_weight='grad').validate()
    with pytest.raises(ValueError,match='latent-dim 0'):
        replace(classifier,latent_dim=16).validate()
    with pytest.raises(ValueError,match='positive integer'):
        replace(classifier,transfer_samples=0).validate()


def test_sampled_endpoint_nll_preserves_multiplicity_and_scale():
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor([.4,-.2],dtype=torch.double))

        def log_prob(self, X, latent):
            return self.logits.log_softmax(0)[X[:,0]]

    policy = Policy()
    endpoints = torch.tensor([[0,0,0],[1,1,1],[0,0,0],[0,0,0]])
    log_probs = policy.logits.log_softmax(0)
    weighted = -(.75*log_probs[0]+.25*log_probs[1])/3
    actual = sum(sampled_endpoint_nll_batches(policy,endpoints,chunk_size=3,dimension=3))
    torch.testing.assert_close(actual,weighted)
    torch.testing.assert_close(torch.autograd.grad(actual,policy.logits)[0],
                               torch.autograd.grad(weighted,policy.logits)[0])


def test_hybrid_adam_step_uses_both_actor_and_sampled_nll_gradients():
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor([.4,-.2],dtype=torch.double))

        def action_logits(self, X, latent):
            return self.logits.expand(*X.shape,2)

        def log_prob(self, X, latent):
            return self.logits.log_softmax(0)[X].sum(dim=1)

    policy = Policy()
    cfg = config(n=3,ppo_epochs=1,fresh_ppo_coef=.6,replay_coef=.4,grad_clip=0.)
    fresh = torch.tensor([[0,0,0],[1,1,1]])
    latent = torch.empty(2,0)
    old = policy.action_logits(fresh,latent).detach().log_softmax(-1)
    context = SampledTeacherContext(fresh[1:],torch.ones(2,1),torch.ones(1,dtype=torch.bool),{})
    live = policy.logits.log_softmax(0)
    ppo = (live[0]-old[0,0,0]).exp()/2-(live[1]-old[1,0,1]).exp()/2
    nll = -live[1]
    actor_grad, = torch.autograd.grad(ppo,policy.logits,retain_graph=True)
    teacher_grad, = torch.autograd.grad(nll,policy.logits)
    assert actor_grad.norm()>0 and teacher_grad.norm()>0
    reference = Policy()
    reference.logits.grad = cfg.fresh_ppo_coef*actor_grad+cfg.replay_coef*teacher_grad
    torch.optim.Adam(reference.parameters(),lr=cfg.lr).step()
    optimizer = torch.optim.Adam(policy.parameters(),lr=cfg.lr)
    train_same_generation(policy,optimizer,fresh,torch.tensor([0.,1.]),latent,old,cfg,context,
                          endpoint_rng=rng(),diagnostic_rng=rng(9))
    torch.testing.assert_close(policy.logits,reference.logits)


def test_verified_teacher_strictly_filters_against_each_anchor():
    cfg = config(teacher_evaluation='verified')
    teacher = ConditionalOLCO(cfg,2,'cpu')
    pool = torch.tensor([[1,0,0,0,0,0],[0,1,0,0,0,0]])
    panel = SampledTeacherContext(pool,torch.eye(2),torch.tensor([True,False]),{})
    result,evaluated,metrics = teacher._verify_teacher_endpoints(
        panel,torch.tensor([5.,4.]),torch.empty(2,0),2,lambda X:torch.tensor([6.,4.]))
    assert isinstance(result,VerifiedTeacherEndpoints)
    torch.testing.assert_close(result.solutions,pool[:1])
    torch.testing.assert_close(evaluated[0],pool)
    assert metrics['teacher_verified_count']==1 and metrics['teacher_verified_fraction']==.5
    assert metrics['teacher_selected_novel_fraction']==.5


def test_verified_teacher_runner_counts_both_batches_and_partial_tail(tmp_path,monkeypatch):
    cfg = config(n=8,batch_size=10,budget=43,teacher_evaluation='verified',classifier_warmup_fe=10,
                 out=str(tmp_path/'verified'))
    original = QUBO.evaluate
    evaluated = []

    def record(benchmark,X):
        rewards = original(benchmark,X)
        evaluated.append(rewards.clone())
        return rewards

    monkeypatch.setattr(QUBO,'evaluate',record)
    summary = train(cfg)
    assert [len(batch) for batch in evaluated]==[10,10,10,10,2,1]
    assert summary['fe']==summary['objective_evaluations']==43
    assert summary['best']==torch.cat(evaluated).max().item()
    with (tmp_path/'verified'/'metrics.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert [row['fe'] for row in rows]==['20','40','43']
    assert [row['fresh_evaluations'] for row in rows]==['10','10','2']
    assert [row['teacher_evaluated_count'] for row in rows]==['0','10','1']
    assert [row['teacher_fallback_evaluations'] for row in rows]==['10','0','0']
    _,payload = load_checkpoint(tmp_path/'verified'/'checkpoint.pt')
    assert payload['resolved_config'].teacher_evaluation=='verified'
    assert payload['restored_classifier'].past_fe==43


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


def test_rank_signal_validation_and_naming():
    rank = config(classifier_signal='rank')
    assert run_directory_name(rank) != run_directory_name(replace(rank,classifier_signal='fitness'))
    with pytest.raises(ValueError,match='transfer-delta'):
        replace(rank,transfer_delta=1.).validate()
    replace(rank,replay_coef=0.).validate()
    with pytest.raises(ValueError,match='requires a classifier'):
        replace(rank,transfer_teacher='empirical').validate()


def test_mixed_cardinalities_and_stochastic_repeats():
    cfg = config(n=26,problem='nasbench101',teacher_uniform_prob=1.)
    classifier = ClassifierTeacher(cfg,ACTION_SIZES,'cpu')
    X = torch.zeros((2,26),dtype=torch.long)
    X[:,21] = 2
    classifier.observe(X,torch.tensor([.75,.875]))
    assert classifier.past_fe==2 and len(classifier.training)+len(classifier.validation)==2
    assert classifier.known_fitness[bytes(X[0].tolist())]==.75
    draws,uniform = _proposal(None,torch.zeros(4,0),classifier.action_sizes,cfg,rng(),rng(3))
    assert uniform==len(draws)==32 and (draws<torch.tensor(ACTION_SIZES)).all()
    assert (draws[:,21:]==2).any()


@pytest.mark.parametrize(('prior','weight'),[('behavior','fixed'),('uniform','grad')])
def test_classifier_training_budget_and_archive(tmp_path,monkeypatch,prior,weight):
    cfg = config(teacher_prior=prior,transfer_weight=weight,transfer_samples=2,transfer_delta=.15,out=str(tmp_path/'run'))
    original_prepare = SampledTeacherContext.prepare
    original_sample = SampledTeacherContext.sample_indices
    original_train = strategy_module.train_same_generation
    evaluate_objective = QUBO.evaluate
    evaluated_rewards = []
    evaluators = []
    audit_sizes = []
    panel_records = []
    samples = []
    scored = []

    def evaluate(benchmark,X):
        rewards = evaluate_objective(benchmark,X)
        if not evaluators:
            evaluators.append(benchmark)
        if benchmark is evaluators[0]:
            evaluated_rewards.append(rewards.detach().double().cpu())
        else:
            audit_sizes.append(len(X))
        return rewards

    def prepare(classifier,behavior,latents,thresholds,*args):
        panel_records.append((classifier.past_fe,len(latents),classifier))
        torch.testing.assert_close(thresholds,evaluated_rewards[-1]+cfg.transfer_delta)
        return original_prepare(classifier,behavior,latents,thresholds,*args)

    def sample(context,k,generator):
        if context is not None:
            samples.append(generator)
        return original_sample(context,k,generator)

    def train_actor(policy,optimizer,X,rewards,latents,old,settings,context,**kwargs):
        before = len(scored)
        original_logprob = policy.log_prob

        def log_prob(xs,zs,**kwargs):
            scored.append((xs.clone(),torch.is_grad_enabled()))
            return original_logprob(xs,zs,**kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(policy,'log_prob',log_prob)
            response = original_train(policy,optimizer,X,rewards,latents,old,settings,context,**kwargs)
        if context is not None:
            assert panel_records[-1][2].past_fe==panel_records[-1][0]
            result = response[1]
            assert result['ppo_actor_loss']!=0 and result['transfer_effective_coef']>0
            assert result['transfer_nll_after']>0
            calls = scored[before:]
            assert len(calls)==cfg.ppo_epochs+2 and all(len(xs)==2*len(X) for xs,_ in calls)
            assert [grad for _,grad in calls]==[False,True,True,False]
            assert torch.equal(calls[0][0],calls[-1][0])
            if weight=='grad':
                assert result['transfer_actor_grad_norm']>0 and result['transfer_grad_norm']>0
            else:
                assert result['transfer_effective_coef']==cfg.replay_coef
        return response

    monkeypatch.setattr(SampledTeacherContext,'prepare',staticmethod(prepare))
    monkeypatch.setattr(SampledTeacherContext,'sample_indices',sample)
    monkeypatch.setattr(strategy_module,'train_same_generation',train_actor)
    monkeypatch.setattr(QUBO,'evaluate',evaluate)
    result = train(cfg)
    _,payload = load_checkpoint(tmp_path/'run'/'checkpoint.pt')
    assert result['fe']==result['objective_evaluations']==12 and result['generator_updates']==6
    assert [len(rewards) for rewards in evaluated_rewards]==[5,5,2]
    assert audit_sizes==[5,2] and result['teacher_audit_oracle_evaluations_total']==7
    assert [(fe,size) for fe,size,_ in panel_records]==[(5,5),(10,2)]
    assert len(samples)==6
    assert samples[0] is not samples[1] and samples[1] is samples[2]
    assert samples[3] is not samples[4] and samples[4] is samples[5]
    assert all(param.grad is None for param in panel_records[-1][2].model.parameters())
    assert payload['restored_classifier'].past_fe==12
    assert set(payload['restored_classifier'].known_fitness)=={bytes(row) for row in payload['counter'].seen}
    assert all(tuple(entry['solution'].tolist()) in payload['counter'].seen
               for entry in payload['replay_buffer']['entries'])
    assert result['teacher_weight_ess']>0
    assert result['transfer_nll_before'] is not None and result['transfer_nll_after'] is not None
    with (tmp_path/'run'/'metrics.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    assert rows[0]['transfer_classifier_status']=='warmup'
    assert float(rows[-1]['teacher_candidate_novel_fraction'])>0
    assert int(rows[-1]['teacher_pool_draws'])==cfg.teacher_candidates
    assert int(rows[-1]['teacher_train_endpoints'])==2*cfg.transfer_samples*cfg.ppo_epochs
    assert 0<int(rows[-1]['teacher_train_endpoints_unique'])<=int(rows[-1]['teacher_train_endpoints'])
    assert 0<float(rows[-1]['teacher_floor_fraction_mean'])<=1
    assert result['policy_loss']==pytest.approx(result['fresh_policy_loss']+result['transfer_loss_weighted'])
    legacy = torch.load(tmp_path/'run'/'checkpoint.pt',weights_only=False)
    legacy['objective_id'] = 'conditional-transfer-nll-v1'
    legacy['config'].update(transfer_samples=0,teacher_min_mass=.001)
    torch.save(legacy,tmp_path/'legacy.pt')
    with pytest.raises(ValueError,match='Hybrid classifier checkpoint predates'):
        load_checkpoint(tmp_path/'legacy.pt')


def test_rng_isolation_disabled_and_resume(tmp_path):
    cfg = config(fresh_ppo_coef=0.,out=str(tmp_path/'run'))
    seed_all(cfg.seed)
    empirical = ConditionalOLCO(replace(cfg,transfer_teacher='empirical'),2,'cpu')
    baseline_rng = torch.get_rng_state()
    seed_all(cfg.seed)
    classifier = ConditionalOLCO(cfg,2,'cpu')
    assert torch.equal(torch.get_rng_state(),baseline_rng)
    assert all(torch.equal(value,empirical.policy.state_dict()[key])
               for key,value in classifier.policy.state_dict().items())
    X = classifier.sample_solutions()
    result = classifier.updateDistribution(X,X.float()@torch.arange(cfg.n,dtype=torch.float))
    assert result['generator_updates']==0 and classifier.classifier.past_fe==5
    disabled = ConditionalOLCO(replace(cfg,replay_coef=0.,fresh_ppo_coef=1.),2,'cpu')
    assert disabled.classifier is None and disabled.replay_buffer is None
    X = disabled.sample_solutions()
    before = torch.get_rng_state()
    result = disabled.updateDistribution(X,torch.arange(len(X),dtype=torch.float))
    assert torch.equal(torch.get_rng_state(),before) and result['transfer_teacher_status']=='disabled'

    train(cfg)
    path = tmp_path/'run'/'checkpoint.pt'
    _,payload = load_checkpoint(path)
    def next_round():
        strategy = ConditionalOLCO(cfg,2,'cpu')
        strategy.load_round_state(payload)
        X = strategy.sample_solutions(3)
        after_rollout = torch.get_rng_state()
        metrics = strategy.updateDistribution(X,payload['benchmark'].evaluate(X))
        assert torch.equal(torch.get_rng_state(),after_rollout)
        return X,metrics,strategy.policy.state_dict()

    X,a,params = next_round()
    Y,b,restored = next_round()
    assert torch.equal(X,Y)
    assert a['transfer_nll_after']==b['transfer_nll_after']
    assert all(torch.equal(params[key],restored[key]) for key in params)
    broken = torch.load(path,weights_only=False)
    broken.pop('classifier_teacher')
    path = tmp_path/'broken.pt'
    torch.save(broken,path)
    with pytest.raises(ValueError,match='missing classifier teacher state'):
        load_checkpoint(path)
