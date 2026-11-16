import copy
import itertools
from dataclasses import replace
import pytest
import torch
from main_olco import Config
from utils.continuous_policy import ContinuousARPolicy
from utils.estimators import ContinuousRLEDAEstimator
from eda_strategies.ContinuousOLCO import ContinuousOLCO,select_latents


def config(**kwargs):
    return replace(Config(policy_arch='continuous-ar',optimizer='rl-eda',n=4,
        hidden=5,layers=1,embedding_dim=2,batch_size=3,latent_candidates=6,
        ppo_epochs=6,device='cpu'),**kwargs).validate()


def test_rollout_teacher_forcing_normalization_prefix_and_latent_gradients():
    torch.manual_seed(12)
    p = ContinuousARPolicy(4,3,hidden=5,layers=1,embedding_dim=2).double()
    U = torch.randn(7,3,dtype=torch.double)
    X,logged = p.sample(U,return_action_log_probs=True)
    all_log = p.action_logits(X,U).log_softmax(-1)
    observed = all_log.gather(-1,X.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(observed,logged,atol=1e-12,rtol=1e-12)
    assert p.latent_weight.norm()>0
    for j in range(4):
        changed = X.clone(); changed[:,j:] = 1-changed[:,j:]
        torch.testing.assert_close(p.action_logits(changed,U)[:,j],p.action_logits(X,U)[:,j])
    space = torch.tensor(list(itertools.product([0,1],repeat=4)))
    matrix = p.log_prob_matrix(space,U[:2])
    assert matrix.shape==(16,2)
    torch.testing.assert_close(matrix.exp().sum(0),torch.ones(2,dtype=torch.double))
    observed.sum().backward()
    assert p.latent_weight.grad.norm()>0
    assert all(param.grad is not None for param in p.backbone.parameters())


def test_filter_all_positive_scores_stable_ties_and_actual_final_batch():
    ell = torch.tensor([[-1.,-2.,-5.,-6.],[-6.,-5.,-2.,-1.]])
    selected,scores = select_latents(ell,2,'low-pop-likelihood')
    assert (scores>0).all() and len(selected)==2
    assert selected.tolist()==scores.argsort(stable=True)[:2].tolist()
    selected,_ = select_latents(torch.zeros(1,6),1,'low-pop-likelihood')
    assert selected.tolist()==[0]
    assert config(cross_training='prior',batch_size=64,budget=2,latent_candidates=2).validate()


def test_bank_and_assignment_rng_frozen_snapshot_and_generation_cache():
    def setup(mode):
        torch.manual_seed(24)
        s = ContinuousOLCO(config(cross_training=mode),2,'cpu')
        X = s.sample_solutions()
        return s,X
    prior,X = setup('prior')
    filtered,Y = setup('low-pop-likelihood')
    assert torch.equal(X,Y)
    torch.testing.assert_close(prior._rollout[1],filtered._rollout[1])
    old_cache = tuple(t.clone() for t in filtered._rollout[1:])
    with torch.no_grad():
        for param in filtered.policy.parameters():param.add_(10)
    before = torch.get_rng_state().clone()
    prior.training_latents(X,0); filtered.training_latents(Y,0)
    assert torch.equal(before,torch.get_rng_state())
    a,b = prior.latent_records[0],filtered.latent_records[0]
    assert a['candidate_bank_sha256']==b['candidate_bank_sha256']
    assert a['assignment']==b['assignment'] and sorted(a['assignment'])==[0,1,2]
    for a,b in zip(old_cache,filtered._rollout[1:]):torch.testing.assert_close(a,b)
    prior.training_latents(X,5)
    assert prior.latent_records[0]['candidate_bank_sha256']!=prior.latent_records[1]['candidate_bank_sha256']


def test_rl_eda_exact_loss_gradient_and_detached_generation_references():
    torch.manual_seed(8)
    c = config(ppo_kl_coef=.7)
    p = ContinuousARPolicy(4,4,hidden=5,layers=1,embedding_dim=2).double()
    old = copy.deepcopy(p)
    U = torch.randn(3,4,dtype=torch.double)
    V = torch.randn(3,4,dtype=torch.double)
    X = old.sample(U)
    gen = old.action_logits(X,U).log_softmax(-1).detach().requires_grad_()
    actions = gen.detach().gather(-1,X.unsqueeze(-1)).squeeze(-1).requires_grad_()
    weights = torch.tensor([-1.,0.,1.],dtype=torch.double,requires_grad=True)
    live = p.action_logits(X,V).log_softmax(-1)
    selected = live.gather(-1,X.unsqueeze(-1)).squeeze(-1)
    expected = -(weights.detach()[:,None]*(selected-actions.detach()).exp()).mean()
    expected += .7*(gen.detach().exp()*(gen.detach()-live)).sum(-1).mean()
    result = ContinuousRLEDAEstimator().estimate(p,X,V,weights,actions,gen,c)
    torch.testing.assert_close(result.loss,expected)
    params = tuple(p.parameters())
    for a,b in zip(torch.autograd.grad(result.loss,params,retain_graph=True),torch.autograd.grad(expected,params)):
        torch.testing.assert_close(a,b)
    result = ContinuousRLEDAEstimator().estimate(p,X,V,weights,actions,gen,c)
    result.loss.backward()
    assert actions.grad is None and gen.grad is None and weights.grad is None


@pytest.mark.parametrize('mode',['none','prior','low-pop-likelihood'])
def test_full_batch_adam_resets_once_and_exact_updates(mode):
    s = ContinuousOLCO(config(cross_training=mode),2,'cpu')
    for B in [3,1]:
        X = s.sample_solutions(B)
        s.updateDistribution(X,torch.arange(B,dtype=torch.float))
        assert all(int(state['step'])==6 for state in s.optimizer.state.values())
        assert len(s.latent_records)==(0 if mode=='none' else 2)
        assert all(r['batch_size']==B for r in s.latent_records)
    assert s.generator_updates==12


@pytest.mark.parametrize('changes',[{'optimizer':'ppo'},{'cross_training':'posterior'},
    {'adam_state':'persistent'},{'problem':'nk3'},{'cache':True},
    {'cross_training':'prior','latent_candidates':2}])
def test_reject_unsupported_continuous_settings(changes):
    with pytest.raises(ValueError):config(**changes)
