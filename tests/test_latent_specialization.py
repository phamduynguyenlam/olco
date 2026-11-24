"""Batch contrastive specialization, finite-bank gradient and trainer integration."""
import copy
import importlib
import itertools
import math
from types import SimpleNamespace
import pytest
import torch
from main_olco import Config
from utils.continuous_policy import ContinuousARPolicy
from utils.estimators import ContinuousRLEDAEstimator
from utils.latent_specialization import specialization_bonus
from utils.rewards import RewardProcessor
from eda_strategies.ContinuousOLCO import ContinuousOLCO


def table_behavior(ell):
    return SimpleNamespace(log_prob_matrix=lambda X,U:ell)


def test_identical_latents_singleton_bounds_negative_bonus_and_large_log_probs():
    X=torch.zeros(3,2,dtype=torch.long);U=torch.zeros(3,4)
    same=torch.tensor([[-1000.]*3,[-1.]*3,[-15.]*3],dtype=torch.double)
    bonus,diagnostics=specialization_bonus(table_behavior(same),X,U)
    torch.testing.assert_close(bonus,torch.zeros(3,dtype=torch.double),atol=1e-12,rtol=0)
    one,stats=specialization_bonus(table_behavior(torch.tensor([[-1e8]])),X[:1],U[:1])
    assert one.item()==stats['mi_bonus_mean']==stats['mi_bonus_std']==0
    ell=torch.tensor([[-10000.,-20000.,-20001.],[-10000.,-20000.,-10001.],[-1e8,-1e8,-1e8]],dtype=torch.double)
    bonus,stats=specialization_bonus(table_behavior(ell),X,U)
    assert torch.isfinite(bonus).all() and (bonus<=math.log(3)+1e-12).all()
    assert bonus[1]<-9000  # No clipping, centering or std normalization.
    manual=ell.diagonal()-(torch.logsumexp(ell,1)-math.log(3))
    torch.testing.assert_close(bonus,manual)
    assert stats['mi_bank_size']==3
    assert stats['mi_mixture_entropy_per_bit']-stats['mi_conditional_entropy_per_bit']==pytest.approx(bonus.mean().item()/2)
    with pytest.raises(FloatingPointError):
        specialization_bonus(table_behavior(torch.full((3,3),float('nan'))),X,U)


@pytest.mark.parametrize('floor',[0.,.001])
def test_exact_enumerated_mi_gradient_matches_old_policy_bit_surrogate(floor):
    torch.manual_seed(37)
    policy=ContinuousARPolicy(2,2,hidden=3,layers=1,embedding_dim=2,probability_floor=floor).double()
    with torch.no_grad():policy.latent_weight.copy_(torch.tensor([[.6,-.3],[-.5,.7]],dtype=torch.double))
    U=torch.tensor([[-1.,.5],[.7,-.8]],dtype=torch.double)
    space=torch.tensor(list(itertools.product([0,1],repeat=2)))
    # Exact MI for a uniform finite bank; gradient includes the mixture term.
    ell=policy.log_prob_matrix(space,U)
    logmix=torch.logsumexp(ell,1,keepdim=True)-math.log(2)
    mi=(ell.exp()*(ell-logmix)).sum()/2
    params=list(policy.parameters())
    exact=torch.autograd.grad(mi,params)
    est=ContinuousRLEDAEstimator();expected_loss=0.
    behavior=copy.deepcopy(policy).requires_grad_(False)
    coefficient=.3
    config=Config(mi_coef=coefficient,ppo_kl_coef=.7)
    for first,second in itertools.product(range(len(space)),repeat=2):
        X=space[[first,second]]
        old=behavior.action_logits(X,U).log_softmax(-1)
        actions=old.gather(-1,X[:,:,None]).squeeze(-1)
        probability=actions.sum(-1).exp().prod().detach()
        bonus,_=specialization_bonus(behavior,X,U)
        result=est.estimate(policy,X,U,coefficient*bonus,actions,old,config)
        expected_loss=expected_loss+probability*result.loss
    surrogate=torch.autograd.grad(expected_loss,params)
    for got,want in zip(surrogate,exact):
        torch.testing.assert_close(got,-coefficient*want/2,atol=1e-11,rtol=1e-8)


def test_bonus_detached_and_preserves_rollout_rng():
    torch.manual_seed(8)
    policy=ContinuousARPolicy(3,2,hidden=4,layers=1).double()
    U=torch.randn(3,2,dtype=torch.double);X=policy.sample(U)
    rng=torch.get_rng_state().clone()
    bonus,_=specialization_bonus(policy,X,U)
    assert torch.equal(rng,torch.get_rng_state()) and not bonus.requires_grad
    assert all(p.grad is None for p in policy.parameters())


@pytest.mark.parametrize('kwargs',[{'mi_coef':-1.},{'mi_coef':float('nan')},{'mi_coef':float('inf')},
    {'mi_coef':.1,'cross_training':'prior'},{'mi_coef':.1,'cross_training':'low-pop-likelihood'},
    {'mi_coef':.1,'permutation_mode':'independent'}])
def test_specialization_scope_validation(kwargs):
    with pytest.raises(ValueError,match='mi-coef|Specialization v1'):
        Config(**kwargs).validate()


def test_rank_then_bonus_cached_once_and_unchanged_across_epochs(monkeypatch):
    torch.manual_seed(12)
    c=Config(n=3,hidden=4,layers=1,embedding_dim=2,batch_size=3,ppo_epochs=4,mi_coef=.1).validate()
    s=ContinuousOLCO(c,2,'cpu');X=s.sample_solutions()
    frozen=s._behavior;U=s._rollout[1];rewards=torch.tensor([10.,-20.,5.])
    bonus,diagnostics=specialization_bonus(frozen,X,U)
    expected=RewardProcessor(reward='rank').advantages(rewards)+.1*bonus.float()
    calls=[];weight_ids=[]
    def bonus_spy(behavior,x,u):
        assert behavior is frozen and x is X and u is U
        calls.append(1)
        return specialization_bonus(behavior,x,u)
    module=importlib.import_module('eda_strategies.ContinuousOLCO')
    monkeypatch.setattr(module,'specialization_bonus',bonus_spy)
    estimate=s.estimator.estimate
    def capture(policy,x,u,weights,actions,ref,config):
        torch.testing.assert_close(weights,expected)
        assert not weights.requires_grad
        weight_ids.append(id(weights))
        return estimate(policy,x,u,weights,actions,ref,config)
    s.estimator.estimate=capture
    result=s.updateDistribution(X,rewards)
    assert len(calls)==1 and len(set(weight_ids))==1
    assert result['generator_updates']==4
    assert all(result[k]==v for k,v in diagnostics.items())


def test_zero_coefficient_matches_original_rank_only_updates_without_bonus_work(monkeypatch):
    torch.manual_seed(22)
    c=Config(n=3,hidden=4,layers=1,embedding_dim=2,batch_size=3,ppo_epochs=4,mi_coef=0).validate()
    s=ContinuousOLCO(c,2,'cpu');X=s.sample_solutions();_,U,actions,old,_=s._rollout
    original=copy.deepcopy(s.policy);opt=torch.optim.Adam(original.parameters(),lr=c.lr)
    rewards=torch.tensor([1.,3.,2.]);weights=RewardProcessor(reward='rank').advantages(rewards)
    est=ContinuousRLEDAEstimator()
    for _ in range(c.ppo_epochs):
        result=est.estimate(original,X,U,weights,actions,old,c)
        opt.zero_grad(set_to_none=True);result.loss.backward()
        torch.nn.utils.clip_grad_norm_(original.parameters(),c.grad_clip,error_if_nonfinite=True)
        opt.step()
    module=importlib.import_module('eda_strategies.ContinuousOLCO')
    def forbidden(*args):raise AssertionError('MI disabled must not score a bank')
    monkeypatch.setattr(module,'specialization_bonus',forbidden)
    result=s.updateDistribution(X,rewards)
    assert not any(k.startswith('mi_') for k in result)
    for a,b in zip(original.parameters(),s.policy.parameters()):assert torch.equal(a,b)
