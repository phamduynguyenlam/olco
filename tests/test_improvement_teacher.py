import csv
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from conditional_transfer import strategy as strategy_module
from conditional_transfer.improvement_teacher import (ImprovementTeacherContext, SampledTeacherContext,
                                                      importance_teacher, smoothed_log_event)
from conditional_transfer.strategy import ConditionalOLCO
from benchmarks.qubo import QUBO
from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.logging_utils import seed_all
from utils.loss import fresh_prefix_kl, joint_teacher_nll, joint_teacher_pg_terms


def config(**overrides):
    defaults = dict(n=8,epistasis=1,actor_objective='teacher-nll',transfer_teacher='classifier',
                    teacher_candidates=8,teacher_actor_samples=12,
                    classifier_hidden=6,classifier_steps=2,classifier_batch_size=8,classifier_warmup_fe=5,
                    batch_size=5,ppo_epochs=2,hidden=5,embedding_dim=3,likelihood_chunk_size=3,
                    device='cpu',budget=12,transfer_samples=2)
    return Config(**({'classifier_margin_schedule':'fixed'} | defaults | overrides)).validate()


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


def test_archive_ppo_integrates_signed_mass_on_support():
    cfg = config(n=2, actor_objective='teacher-ppo', transfer_teacher='empirical', teacher_actor_samples=4)
    behavior = ConditionalOLCO(cfg,2,'cpu').policy
    points = torch.tensor([[0,0],[0,1],[1,0],[1,1]])
    with torch.no_grad():
        for parameter in behavior.parameters():
            parameter.zero_()
    behavior.sample = lambda *args, **kwargs: points
    panel = SimpleNamespace(solutions=points[:3],weights=torch.tensor([[.25,.75,0.]],dtype=torch.double),
                            metrics={'transfer_teacher_ess':1.6})
    context = ImprovementTeacherContext.from_archive(panel,behavior,torch.empty(1,0),cfg,generator())
    torch.testing.assert_close(context.behavior_samples,points)
    torch.testing.assert_close(context.advantages,torch.tensor([0.,.5,-.25,-.25],dtype=torch.double))
    assert context.actor_normalizer==1
    assert context.metrics['teacher_archive_support']==2


def test_empirical_teacher_ppo_uses_past_archive_only():
    cfg = config(actor_objective='teacher-ppo', transfer_teacher='empirical')
    assert cfg.transfer_teacher_normalization=='elite-zscore'
    strategy = ConditionalOLCO(cfg,2,'cpu')
    assert strategy.classifier is None
    first = strategy.sample_solutions()
    initial = strategy.updateDistribution(first,torch.arange(len(first)).float())
    assert initial['teacher_status']=='empty_archive'
    second = strategy.sample_solutions()
    result = strategy.updateDistribution(second,torch.full((len(second),),-1.))
    assert result['teacher_status']=='active'
    assert result['transfer_valid_anchors']==len(second)
    assert result['teacher_actor_samples']==cfg.teacher_actor_samples


@pytest.mark.parametrize('uniform', [0.,.5,1.])
def test_importance_teacher_matches_exact_binary_distribution(uniform):
    # Enumerate two-bit solutions with their multiplicity under the proposal.
    q = torch.tensor([.125,.125,.25,.5],dtype=torch.double)
    event = torch.tensor([[.2,.4,.6,.8],[.7,.5,.3,.1]],dtype=torch.double)
    proposal = (1-uniform)*q+uniform*.25
    draws = torch.arange(4).repeat_interleave((16*proposal).long())
    old = q[draws].log().expand(2,-1)
    weights,log_z,log_importance = importance_teacher(old,event[:,draws].log(),(2,2),uniform)
    expected_z = (event*q).sum(1)
    aggregated = torch.zeros_like(event).scatter_add_(1,draws.expand(2,-1),weights)
    torch.testing.assert_close(log_z.exp(),expected_z)
    torch.testing.assert_close(aggregated,event*q/expected_z[:,None])
    torch.testing.assert_close(log_importance.exp(),(q/proposal)[draws].expand_as(old))
    # Finite-sample normalizers can exceed one when importance weights do.
    _,above_one,_ = importance_teacher(q[-1:].log()[None,:],torch.zeros(1,1),(2,2),1.)
    assert above_one.exp().item()==2.


def test_both_actor_gradients_match_exact_objective_at_behavior():
    logits = torch.tensor([-.8,.4,-.3,.6],dtype=torch.double,requires_grad=True)
    live = logits.log_softmax(0)
    old = live.detach().requires_grad_()
    q = old.detach().exp()
    event = torch.tensor([[.2,.4,.6,.8],[.7,.5,.3,.1]],dtype=torch.double,requires_grad=True)
    weights,log_z,_ = importance_teacher(old.expand_as(event),event.log(),(2,2),0.)
    # Supply the exact normalizer for the PPO gradient check.
    z = (event.detach()*q).sum(1)
    teacher = (event.detach()*q/z[:,None]).mean(0)
    advantages = (event.detach()/z[:,None]).mean(0)-1
    advantages.requires_grad_()
    teacher.requires_grad_()
    exact = -(event.detach()*live.exp()).sum(1).log().mean()
    nll = joint_teacher_nll(live,teacher)
    pg = (q*joint_teacher_pg_terms((live-old.detach()).exp(),advantages)).sum()
    expected, = torch.autograd.grad(exact,logits,retain_graph=True)
    for loss in (nll,pg):
        actual = torch.autograd.grad(loss,(logits,old,advantages,teacher,event),retain_graph=True,allow_unused=True)
        torch.testing.assert_close(actual[0],expected)
        assert all(grad is None for grad in actual[1:])
    assert not weights.requires_grad and not log_z.requires_grad


def test_expected_fresh_prefix_kl_matches_enumerated_joint_kl():
    X = torch.tensor([[0,0],[0,1],[1,0],[1,1]])

    def conditionals(q):
        grid = torch.tensor(q,dtype=torch.double).reshape(2,2)
        first = grid.sum(1)
        second = grid/first[:,None]
        return torch.stack((first.expand(4,-1),second[X[:,0]]),dim=1).log()

    old = conditionals([.125,.125,.25,.5])
    live = conditionals([.1,.2,.3,.4])
    old_joint = old.gather(-1,X.unsqueeze(-1)).sum((1,2))
    live_joint = live.gather(-1,X.unsqueeze(-1)).sum((1,2))
    local = torch.stack([fresh_prefix_kl(p[None],q[None]) for p,q in zip(live,old,strict=True)])
    expected = (old_joint.exp()*(old_joint-live_joint)).sum()
    torch.testing.assert_close(old_joint.exp()@local,expected)
    torch.testing.assert_close(fresh_prefix_kl(live,old),local.mean())


def test_fresh_prefix_kl_zero_value_and_gradient_with_categorical_mask():
    logits = torch.tensor([[[.1,-.1,0.],[.2,-.3,.4]]],dtype=torch.double,requires_grad=True)
    valid = torch.tensor([[[True,True,False],[True,True,True]]])
    live = logits.masked_fill(~valid,-torch.inf).log_softmax(-1)
    old = live.detach().requires_grad_()
    loss = fresh_prefix_kl(live,old)
    loss.backward()
    assert loss.item()==0 and old.grad is None
    torch.testing.assert_close(logits.grad,torch.zeros_like(logits),rtol=0,atol=1e-15)


def test_joint_ppo_clips_only_in_the_unfavorable_direction():
    ratio = torch.tensor([1.5,.5,1.5,.5],dtype=torch.double)
    advantage = torch.tensor([1.,1.,-1.,-1.],dtype=torch.double)
    torch.testing.assert_close(joint_teacher_pg_terms(ratio,advantage,.2),
                               ratio.new_tensor([-1.2,-.5,1.5,.8]))


@pytest.mark.parametrize('power', [1.,3.])
def test_classifier_smoothing_and_sampled_endpoint_mass(power):
    cfg = config(transfer_samples=7,teacher_candidates=4,teacher_actor_samples=2,teacher_uniform_prob=0.,
                 teacher_score_power=power)
    draws = torch.tensor([[0,0],[0,0],[0,1],[1,1]])
    event_logits = torch.tensor([-1.,-1.,0.,1.],dtype=torch.double,requires_grad=True)

    class Behavior(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.zeros(()))

        def sample(self, latents, *, generator):
            assert len(latents)==len(draws)
            return draws

        def log_prob(self, solutions, latents):
            pytest.fail('NLL pool construction must not score behavior likelihoods')

    class Classifier:
        config = cfg
        action_sizes = (2,2)
        known_fitness = {bytes([0,0]):100.}

        def logits(self, solutions, thresholds):
            index = solutions.sum(1)
            return event_logits[torch.where(index==0,0,index+1)]

    behavior = Behavior()
    context = SampledTeacherContext.prepare(Classifier(),behavior,torch.zeros(1,0),torch.tensor([0.]),generator())
    probs = cfg.teacher_prob_floor+(1-cfg.teacher_prob_floor)*event_logits.sigmoid()
    torch.testing.assert_close(smoothed_log_event(event_logits,cfg.teacher_prob_floor).exp(),probs)
    probs = probs.pow(power)
    indices = context.sample_indices(40000,generator(4)).flatten()
    frequencies = indices.bincount(minlength=4).double()/len(indices)
    torch.testing.assert_close(frequencies,probs/probs.sum(),atol=.01,rtol=0)
    logits = torch.tensor([.1,-.4,.3],dtype=torch.double,requires_grad=True)
    classes = draws.sum(dim=1)
    joint = logits.log_softmax(0)[classes]
    exact = joint_teacher_nll(joint,context.weights[0])
    sampled = -joint[indices].mean()
    expected, = torch.autograd.grad(exact,logits,retain_graph=True)
    actual, = torch.autograd.grad(sampled,logits)
    torch.testing.assert_close(actual,expected,atol=.01,rtol=0)
    assert context.metrics['teacher_log_z_mean']==pytest.approx(probs.mean().log().item())
    assert context.metrics['teacher_pool_draws']==4 and context.metrics['teacher_pool_unique']==3
    assert not context.weights.requires_grad
    assert event_logits.grad is None


def test_uniform_nll_pool_supports_categorical_actions():
    cfg = config(teacher_prior='uniform',teacher_candidates=128)

    class Classifier:
        config = cfg
        action_sizes = (2,3,2,4)
        known_fitness = {}

        def logits(self, solutions, thresholds):
            return torch.zeros(len(solutions))

    context = SampledTeacherContext.prepare(Classifier(),None,torch.empty(2,0),torch.zeros(2),generator())
    assert context.pool.shape==(128,4)
    assert (context.pool>=0).all() and (context.pool<torch.tensor(Classifier.action_sizes)).all()
    assert context.pool[:,1].max()==2 and context.pool[:,3].max()==3
    torch.testing.assert_close(context.weights,torch.full((2,128),1/128,dtype=torch.double))


@pytest.mark.parametrize('warmup', ['fresh-ppo','skip'])
def test_actor_modes_share_warmup_and_frozen_panels(monkeypatch,warmup):
    original = strategy_module.train_improvement_teacher
    records = []

    def train_actor(policy,optimizer,context,cfg,**kwargs):
        records.append(context)
        return original(policy,optimizer,context,cfg,**kwargs)

    monkeypatch.setattr(strategy_module,'train_improvement_teacher',train_actor)
    states = []
    for mode in ('teacher-nll','teacher-ppo'):
        cfg = config(actor_objective=mode,teacher_warmup_actor=warmup)
        seed_all(cfg.seed)
        strategy = ConditionalOLCO(cfg,2,'cpu')
        X = strategy.sample_solutions()
        updates = strategy.updateDistribution(X,X.double() @ torch.arange(cfg.n,dtype=torch.double))
        assert updates['teacher_status']=='warmup'
        assert updates['generator_updates']==(cfg.ppo_epochs if warmup=='fresh-ppo' else 0)
        states.append({key:t.clone() for key,t in strategy.policy.state_dict().items()})
        X = strategy.sample_solutions()
        rng = torch.get_rng_state()
        strategy.updateDistribution(X,X.double() @ torch.arange(cfg.n,dtype=torch.double))
        assert torch.equal(rng,torch.get_rng_state())
    for key in states[0]:
        torch.testing.assert_close(states[0][key],states[1][key],rtol=0,atol=0)
    assert len(records)==2
    assert isinstance(records[0],SampledTeacherContext)
    assert isinstance(records[1],ImprovementTeacherContext)
    assert len(records[1].behavior_samples)==cfg.teacher_actor_samples
    assert not records[1].behavior_log_probs.requires_grad and not records[1].advantages.requires_grad


@pytest.mark.parametrize(('mode','prior','signal'), [
    ('teacher-nll','behavior','fitness'),('teacher-nll','uniform','fitness'),
    ('teacher-ppo','behavior','fitness'),('teacher-nll','uniform','rank'),
])
def test_teacher_actor_run_and_resume(tmp_path,monkeypatch,mode,prior,signal):
    cfg = config(actor_objective=mode,teacher_prior=prior,classifier_signal=signal,
                 classifier_rank_window=7,out=str(tmp_path/'run'))
    evaluate = QUBO.evaluate
    calls = []
    original = strategy_module.train_improvement_teacher
    seen_history = []

    def count(benchmark,X):
        calls.append((benchmark,len(X)))
        return evaluate(benchmark,X)

    def train_actor(policy,optimizer,context,settings,**kwargs):
        past,classifier,_ = seen_history[-1]
        assert not kwargs['old'].requires_grad and kwargs['old'].shape[:2]==kwargs['X'].shape
        result = original(policy,optimizer,context,settings,**kwargs)
        assert classifier.past_fe==past
        assert all(p.grad is None for p in classifier.model.parameters())
        return result

    context_type = ImprovementTeacherContext if mode=='teacher-ppo' else SampledTeacherContext
    prepare = context_type.prepare

    def record_context(classifier,behavior,*args,**kwargs):
        seen_history.append((classifier.past_fe,classifier,behavior))
        return prepare(classifier,behavior,*args,**kwargs)

    monkeypatch.setattr(QUBO,'evaluate',count)
    monkeypatch.setattr(strategy_module,'train_improvement_teacher',train_actor)
    monkeypatch.setattr(context_type,'prepare',staticmethod(record_context))
    summary = train(cfg)
    solver = calls[0][0]
    assert [n for b,n in calls if b is solver]==[5,5,2]
    assert [n for b,n in calls if b is not solver]==[5,2]
    assert summary['fe']==summary['objective_evaluations']==12
    assert summary['teacher_audit_oracle_evaluations_total']==7
    assert [past for past,_,_ in seen_history]==[5,10]
    for _,classifier,behavior in seen_history:
        assert all(p.grad is None for p in (*classifier.model.parameters(),*behavior.parameters()))
    assert summary['teacher_status']=='active' and summary['kl_direction']=='behavior||live'
    assert summary['kl_reduction']=='sum-variables-mean-batch'
    assert summary.get('teacher_actor_samples')==(cfg.teacher_actor_samples if mode=='teacher-ppo' else None)
    expected = summary['teacher_pg_loss_after' if mode=='teacher-ppo' else 'teacher_nll_joint_after']
    assert summary['policy_loss']==pytest.approx(expected+summary['teacher_kl_penalty'])
    with (tmp_path/'run'/'metrics.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert [row['teacher_status'] for row in rows]==['warmup','active','active']
    assert [row['transfer_classifier_rank_reference_size'] for row in rows]==(
        ['0','5','7'] if signal=='rank' else ['','',''])
    assert 0<=float(rows[-1]['transfer_classifier_train_accuracy'])<=1
    text = (tmp_path/'run'/'metrics.txt').read_text()
    assert f'classifier_signal={signal}' in text and 'transfer_classifier_train_accuracy=' in text
    assert rows[-1]['teacher_fresh_prefix_kl_before']=='0.0'
    assert ('teacher_joint_ratio_max' in rows[-1])==(mode=='teacher-ppo')
    if mode=='teacher-nll':
        assert summary['teacher_prior']==prior and summary['teacher_train_endpoints']==8
    _,payload = load_checkpoint(tmp_path/'run'/'checkpoint.pt')
    assert payload['resolved_config'].actor_objective==mode
    assert payload['restored_classifier'].past_fe==12
    if signal=='rank':
        assert len(payload['restored_classifier'].rank_history)==7
        with pytest.raises(ValueError,match='classifier signal'):
            ConditionalOLCO(replace(cfg,classifier_signal='fitness'),2,'cpu').load_round_state(payload)
    assert payload['restored_classifier'].optimizer.state
    assert 'replay_buffer' not in payload

    def next_round():
        strategy = ConditionalOLCO(cfg,2,'cpu')
        strategy.load_round_state(payload)
        X = strategy.sample_solutions(2)
        metrics = strategy.updateDistribution(X,evaluate(payload['benchmark'],X))
        return X,metrics['policy_loss'],strategy.policy.state_dict()

    fresh,loss,params = next_round()
    replayed,restored_loss,restored = next_round()
    assert torch.equal(fresh,replayed) and loss==restored_loss
    assert all(torch.equal(params[key],restored[key]) for key in params)
    other = 'teacher-ppo' if mode=='teacher-nll' else 'teacher-nll'
    with pytest.raises(ValueError,match='objective'):
        ConditionalOLCO(replace(cfg,actor_objective=other,teacher_prior='behavior'),2,'cpu').load_round_state(payload)
    legacy = torch.load(tmp_path/'run'/'checkpoint.pt',weights_only=False)
    legacy['objective_id'] = f'{mode}-v1'
    torch.save(legacy,tmp_path/'legacy.pt')
    with pytest.raises(ValueError,match='previous joint KL regularizer'):
        load_checkpoint(tmp_path/'legacy.pt')
    if mode=='teacher-nll':
        legacy['objective_id'] = 'teacher-nll-v2'
        legacy['config']['transfer_samples'] = 0
        torch.save(legacy,tmp_path/'legacy.pt')
        with pytest.raises(ValueError,match='predates per-step endpoint sampling'):
            load_checkpoint(tmp_path/'legacy.pt')


@pytest.mark.parametrize('overrides', [
    {'latent_dim':1},{'transfer_teacher':'empirical'},{'transfer_loss':'relative'},{'transfer_weight':'grad'},
    {'fresh_ppo_coef':0.},{'replay_coef':.5},{'ppo_entropy_coef':.1},
    {'actor_objective':'teacher-ppo','teacher_actor_samples':0},
    {'teacher_prob_floor':0.},{'training_objective':'pairwise'},
    {'transfer_samples':0},{'actor_objective':'teacher-ppo','teacher_prior':'uniform'},
])
def test_teacher_actor_validation(overrides):
    with pytest.raises(ValueError):
        config(**overrides)


def test_teacher_nll_actor_sample_option_is_inactive():
    assert 'teacher_actor_samples' not in config(teacher_actor_samples=0).to_dict()


def test_teacher_candidate_defaults_are_mode_specific():
    assert Config(actor_objective='teacher-nll').teacher_candidates==128
    assert Config(actor_objective='teacher-ppo').teacher_candidates==Config().teacher_candidates==64
