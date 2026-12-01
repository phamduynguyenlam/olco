"""Exact small-space checks for the masked diffusion likelihood and objectives."""
import copy
from itertools import product

import pytest
import torch

from main_olco import Config
from utils.diffusion_estimators import diffusion_target_weights,path_ratio_loss,weighted_path_loss
from utils.diffusion_policy import MaskedDiffusionPolicy


def small_policy(alphabet=2):
    torch.manual_seed(8)
    return MaskedDiffusionPolicy(2,alphabet,steps=2,hidden=8,layers=1,heads=2,ffn_dim=12).double()


def enumerate_paths(policy):
    endpoints = torch.tensor(list(product(range(policy.alphabet_size),repeat=policy.dimension)))
    schedules = torch.tensor(list(product(range(1,policy.steps+1),repeat=policy.dimension)))
    return (endpoints.repeat_interleave(len(schedules),dim=0),schedules.repeat(len(endpoints),1),
            endpoints,schedules)


@pytest.mark.parametrize('alphabet',[2,3])
def test_joint_normalization_and_rollout_replay(alphabet):
    policy = small_policy(alphabet)
    X,R,_,_ = enumerate_paths(policy)
    torch.testing.assert_close(policy.path_log_prob(X,R).exp().sum(),torch.ones((),dtype=torch.double))
    X,R,rollout = policy.sample(16,return_log_prob=True)
    openings = R[:,:,None]==torch.arange(1,policy.steps+1)
    assert openings.sum(dim=-1).eq(1).all()
    torch.testing.assert_close(policy.path_log_prob(X,R),rollout,atol=1e-12,rtol=1e-12)
    # All ties at step 1 are scored against the fully masked state.
    tied = torch.ones_like(R)
    logits = policy.denoise_logits(torch.full_like(X,policy.mask_token),1)
    expected = logits.log_softmax(-1).gather(-1,X[:,:,None]).squeeze(-1).sum(1)
    torch.testing.assert_close(policy.path_token_log_prob(X,tied),expected)


def test_cross_path_ratio_value_and_gradient_match_enumerated_joint_objective():
    old = small_policy().requires_grad_(False)
    live = copy.deepcopy(old).requires_grad_(True)
    with torch.no_grad():
        live.head.bias.add_(torch.tensor([.1,-.1]))
    X,R,endpoints,schedules = enumerate_paths(live)
    states,paths = len(endpoints),len(schedules)
    old_tokens = old.path_token_log_prob(X,R).reshape(states,paths)
    live_tokens = live.path_token_log_prob(X,R).reshape(states,paths)
    reward = endpoints.double() @ torch.tensor([1.,-2.],dtype=torch.double)
    source = old_tokens.exp()/paths
    exact = (live_tokens.exp()/paths*(-reward[:,None]+.7*(live_tokens-old_tokens))).sum()

    # Enumerate generation and fresh training schedules under the proposal.
    utility = reward[:,None,None].expand(-1,paths,paths)
    gen = old_tokens[:,:,None].expand(-1,-1,paths)
    train = live_tokens[:,None,:].expand(-1,paths,-1)
    ref = old_tokens[:,None,:].expand_as(train)
    proposal = (source[:,:,None]/paths).expand_as(train)
    # Scale each singleton estimator by its exact proposal probability.
    actual = sum(prob*path_ratio_loss(cur[None],g[None],t[None],u[None],.7).loss
                 for prob,cur,g,t,u in zip(proposal.flatten(),train.flatten(),gen.flatten(),
                                           ref.flatten(),utility.flatten()))
    torch.testing.assert_close(actual,exact,atol=1e-12,rtol=1e-10)
    params = tuple(live.parameters())
    actual_grad = torch.autograd.grad(actual,params,retain_graph=True)
    for a,b in zip(actual_grad,torch.autograd.grad(exact,params)):
        torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-9)
    same = path_ratio_loss(old_tokens.flatten(),old_tokens.flatten(),old_tokens.flatten(),
                           utility[:,:,0].flatten(),.7)
    assert same.diagnostics['log_ratio_min']==same.diagnostics['log_ratio_max']==0
    assert same.diagnostics['ratio_ess']==pytest.approx(states*paths)


def test_weighted_path_loss_bounds_terminal_cross_entropy():
    policy = small_policy()
    X,R,endpoints,schedules = enumerate_paths(policy)
    path_tokens = policy.path_token_log_prob(X,R).reshape(len(endpoints),len(schedules))
    weights = diffusion_target_weights(torch.tensor([2.,0.,5.,1.]),2.)
    bound = weighted_path_loss(path_tokens.mean(-1),weights).loss
    exact_terminal = policy.path_log_prob(X,R).exp().reshape_as(path_tokens).sum(-1)
    terminal_nll = -(weights*exact_terminal.log()).sum()
    assert bound.item()>=terminal_nll.item()-1e-12


@pytest.mark.parametrize('objective,mode',[('diffusion-path-ratio','same'),
    ('diffusion-path-ratio','cross'),('diffusion-weighted-elbo','cross')])
def test_diffusion_runner_checkpoint_and_compute_counts(tmp_path,objective,mode):
    import csv
    from environment.runner import train
    from utils.checkpoints import load_checkpoint

    config = Config(policy_arch='masked-diffusion',objective=objective,trajectory_training=mode,
        n=3,hidden=8,layers=1,attention_heads=2,ffn_dim=12,diffusion_steps=3,
        trajectory_refresh_every=2,budget=7,batch_size=3,ppo_epochs=3,device='cpu',out=str(tmp_path/'run'))
    summary = train(config)
    assert summary['fe']==summary['objective_evaluations']==7
    assert summary['generator_updates']==9 and summary['latent_dim'] is None
    assert summary['generation_denoiser_forwards']==(4 if objective=='diffusion-path-ratio' else 3)
    assert summary['update_denoiser_forwards']==(6 if objective=='diffusion-path-ratio' and mode=='cross' else 4)
    assert 1<=summary['training_active_steps']<=3
    policy,payload = load_checkpoint(tmp_path/'run'/'checkpoint.pt')
    assert isinstance(policy,MaskedDiffusionPolicy) and policy.sample(1,False).shape==(1,3)
    assert payload['config']['latent_dim'] is None and payload['trajectory_rng'].numel()>0
    with (tmp_path/'run'/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if objective=='diffusion-path-ratio':
        assert [row['utility_history_count'] for row in rows]==['0','3','6']
        assert all(float(row['utility_scale'])==200. for row in rows)
        assert float(rows[-1]['ratio_ess'])==1.
    else:
        assert 'ratio_ess' not in rows[-1] and float(rows[-1]['target_weight_ess'])==1.
