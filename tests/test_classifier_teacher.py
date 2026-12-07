import csv
from dataclasses import replace
from itertools import product
import math
from types import SimpleNamespace

import pytest
import torch

import conditional_transfer.strategy as strategy_module
from benchmarks.nasbench101 import ACTION_SIZES
from conditional_transfer.classifier import ClassifierTeacher, improvement_labels, validation_key
from conditional_transfer.classifier_panel import _proposal, candidate_log_scores, weighted_panel
from conditional_transfer.strategy import ConditionalOLCO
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
                    teacher_min_mass=.001,batch_size=5,budget=12,ppo_epochs=2,device='cpu')
    return Config(**(defaults | overrides)).validate()


def rng(seed=7):
    return torch.Generator().manual_seed(seed)


def test_classifier_config_and_run_name():
    classifier = Config(transfer_teacher='classifier').validate()
    assert Config().transfer_teacher=='empirical'
    assert (classifier.classifier_hidden,classifier.classifier_steps,classifier.classifier_batch_size,
            classifier.classifier_lr,classifier.classifier_warmup_fe)==(128,50,128,.001,200)
    assert (classifier.teacher_candidates,classifier.teacher_uniform_prob,classifier.teacher_min_mass)==(64,.1,.001)
    assert 'ct-classifier' in run_directory_name(classifier)
    assert 'ct-classifier' not in run_directory_name(Config())
    with pytest.raises(ValueError,match='no true fitness gap'):
        replace(classifier,transfer_loss='relative').validate()
    with pytest.raises(ValueError,match='transfer-weight fixed'):
        replace(classifier,transfer_weight='grad').validate()


@pytest.mark.parametrize('samples',[0,2])
def test_panel_formula_exact_labels_and_multiplicity(samples):
    cfg = config(n=2,teacher_candidates=3,transfer_samples=samples,transfer_delta=1.)
    X = torch.tensor([[0,0],[0,1]])
    candidates = torch.tensor([[0,0],[1,0],[1,0],[0,0],[0,1],[1,1]])
    thresholds = torch.tensor([8.,12.],dtype=torch.double)+cfg.transfer_delta

    def predict(xs,b):
        torch.testing.assert_close(xs,candidates[[1,2,5]])
        torch.testing.assert_close(b,thresholds[[0,0,1]])
        return torch.zeros(len(xs),requires_grad=True)

    classifier = SimpleNamespace(known_fitness={b'\x00\x00':10.,b'\x00\x01':13.},logits=predict)
    scores,novel = candidate_log_scores(classifier,candidates,thresholds.repeat_interleave(3))
    torch.testing.assert_close(scores.exp(),torch.tensor([1.,.5,.5,0.,0.,.5],dtype=torch.double))
    diagnostics = {}
    panel = weighted_panel(cfg,X,candidates,scores,novel,rng(),diagnostics)
    expected = torch.tensor([[.5,.25,.25],[0.,0.,1.]],dtype=torch.double)
    torch.testing.assert_close(panel.weights,expected)
    assert diagnostics['transfer_predicted_mass_mean']==pytest.approx(5/12)
    assert panel.metrics['transfer_teacher_ess']==pytest.approx((8/3+1)/2)
    assert not panel.weights.requires_grad and panel.metrics['transfer_fitness_gap_mean'] is None

    def log_prob(xs,z):
        return -(1+xs[:,0]+2*xs[:,1]+z[:,0]).double()

    policy = SimpleNamespace(log_prob=log_prob)
    latents = torch.tensor([[1.],[5.]])
    panel.bind_behavior(policy,latents)
    if samples:
        xs = candidates[panel.columns].reshape(-1,2)
        expected_nll = -log_prob(xs,latents.repeat_interleave(samples,dim=0)).mean()/2
        assert set(panel.columns[1].tolist())=={5}
    else:
        values = log_prob(candidates,latents.repeat_interleave(3,dim=0)).view(2,3)
        expected_nll = -(expected*values).sum(1).mean()/2
        assert panel.columns.tolist()==[0,1,2,5]
        assert diagnostics['transfer_selected_novel_fraction']==.75
    torch.testing.assert_close(panel.loss(policy),expected_nll)


@pytest.mark.parametrize(('score','status'),[(-math.inf,'no_candidate_mass'),(math.log(.0001),'low_predicted_mass')])
def test_panel_rejects_empty_and_low_predicted_mass(score,status):
    cfg = config(n=2,teacher_candidates=3)
    X = torch.zeros(1,2,dtype=torch.long)
    diagnostics = {}
    assert weighted_panel(cfg,X,X.expand(3,-1),torch.full((3,),score,dtype=torch.double),
                          torch.ones(3,dtype=torch.bool),rng(),diagnostics) is None
    assert diagnostics['transfer_teacher_status']==status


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
    with pytest.raises(ValueError,match='active classifier'):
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


@pytest.mark.parametrize(('latent_dim','samples'),[(0,0),(16,2)])
def test_classifier_training_budget_and_archive(tmp_path,monkeypatch,latent_dim,samples):
    cfg = config(latent_dim=latent_dim,transfer_samples=samples,transfer_delta=.15,out=str(tmp_path/'run'))
    original_prepare = strategy_module.prepare_classifier_panel
    evaluate_objective = QUBO.evaluate
    evaluated_rewards = []
    panel_records = []

    def evaluate(benchmark,X):
        rewards = evaluate_objective(benchmark,X)
        evaluated_rewards.append(rewards.detach().double().cpu())
        return rewards

    def prepare(classifier,behavior,fresh_x,latents,thresholds,*args):
        # Pending fresh population must not have incremented past FE.
        panel_records.append((classifier.past_fe,len(fresh_x),latents.clone(),classifier))
        torch.testing.assert_close(thresholds,evaluated_rewards[-1]+cfg.transfer_delta)
        panel = original_prepare(classifier,behavior,fresh_x,latents,thresholds,*args)
        if panel is not None:
            original_bind = panel.bind_behavior

            def bind(policy,z,scale):
                torch.testing.assert_close(z,latents)
                original_bind(policy,z,scale)
                torch.testing.assert_close(panel.anchor_latents,z[panel.anchor_rows])

            panel.bind_behavior = bind
        return panel

    monkeypatch.setattr(strategy_module,'prepare_classifier_panel',prepare)
    monkeypatch.setattr(QUBO,'evaluate',evaluate)
    result = train(cfg)
    _,payload = load_checkpoint(tmp_path/'run'/'checkpoint.pt')
    assert result['fe']==result['objective_evaluations']==12 and result['generator_updates']==6
    assert [len(rewards) for rewards in evaluated_rewards]==[5,5,2]
    assert [(fe,size) for fe,size,_,_ in panel_records]==[(5,5),(10,2)]
    assert all(z.shape[-1]==latent_dim for _,_,z,_ in panel_records)
    assert all(param.grad is None for param in panel_records[-1][3].model.parameters())
    assert payload['restored_classifier'].past_fe==12
    assert set(payload['restored_classifier'].known_fitness)=={bytes(row) for row in payload['counter'].seen}
    assert all(tuple(entry['solution'].tolist()) in payload['counter'].seen
               for entry in payload['replay_buffer']['entries'])
    assert result['transfer_prior_ess'] is None
    assert result['transfer_nll_before'] is not None and result['transfer_nll_after'] is not None
    with (tmp_path/'run'/'metrics.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    assert rows[0]['transfer_classifier_status']=='warmup'
    assert float(rows[-1]['transfer_candidate_novel_fraction'])>0
    assert int(rows[-1]['transfer_candidate_count'])==cfg.teacher_candidates*2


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
