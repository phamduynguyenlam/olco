import copy
from dataclasses import replace
from itertools import product

import pytest
import torch

from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.continuous_policy import ContinuousARPolicy
from utils.olco_utils import make_policy


def test_per_variable_mlp_masks_prefix_and_keeps_output_heads_independent():
    policy = ContinuousARPolicy(4,latent_dim=2,hidden=8,mlp_sharing='per-variable',uniform_mix=.005).double()
    z = torch.randn(6,2,dtype=torch.double)
    x,rollout = policy.sample(z,return_action_log_probs=True)
    logits = policy.action_logits(x,z).log_softmax(-1)
    torch.testing.assert_close(rollout,logits.gather(-1,x.unsqueeze(-1)).squeeze(-1))
    altered = x.clone()
    altered[:,2:] = 1-altered[:,2:]
    torch.testing.assert_close(policy.action_logits(altered,z)[:,:3],policy.action_logits(x,z)[:,:3])
    with torch.no_grad():
        policy.backbone.net[-1].bias[2,1].add_(2.)
    updated = policy.action_logits(x,z).log_softmax(-1)
    torch.testing.assert_close(updated[:,[0,1,3]],logits[:,[0,1,3]])
    assert not torch.allclose(updated[:,2],logits[:,2])


def test_per_variable_mlp_preference_transfer_and_checkpoint(tmp_path):
    cfg = Config(objective='continuous-posterior-ppo-replay',replay_variant='preference-transfer',
                 mlp_sharing='per-variable',reward='raw',n=4,hidden=8,latent_dim=2,
                 ppo_epochs=2,budget=7,batch_size=3,device='cpu',out=str(tmp_path/'per-variable'))
    summary = train(cfg)
    assert summary['fe']==summary['objective_evaluations']==7 and summary['generator_updates']==6
    policy,payload = load_checkpoint(tmp_path/'per-variable'/'checkpoint.pt')
    assert policy.mlp_sharing==payload['mlp_sharing']=='per-variable'
    assert payload['generator_optimizer']['param_groups'][0]['lr']==.001
    assert payload['effective_reward']=='raw'
    assert policy.backbone.net[0].weight.shape[0]==cfg.n


def test_bilinear_starts_at_linear_with_same_rng_and_learns():
    torch.manual_seed(5)
    linear = ContinuousARPolicy(128,uniform_mix=.005)
    rng = torch.random.get_rng_state()
    torch.manual_seed(5)
    bilinear = ContinuousARPolicy(128,uniform_mix=.005,latent_conditioning='bilinear')
    assert torch.equal(torch.random.get_rng_state(),rng)
    assert [linear.parameter_counts()['total'],bilinear.parameter_counts()['total']]==[34050,42498]
    assert ContinuousARPolicy(128,hidden=80).parameter_counts()['total']==42818
    x = torch.randint(2,(3,128))
    z = torch.randn(3,16)
    torch.testing.assert_close(linear.action_logits(x,z),bilinear.action_logits(x,z),rtol=0,atol=0)
    assert bilinear.context_projection.count_nonzero() and not bilinear.latent_interaction.count_nonzero()
    bilinear.log_prob(x,z).sum().backward()
    assert bilinear.latent_interaction.grad.count_nonzero()
    assert not bilinear.context_projection.grad.count_nonzero()
    assert bilinear.backbone.net[0].weight.grad.count_nonzero()


def test_bilinear_causality_rollout_ratios_and_normalization():
    policy = ContinuousARPolicy(4,latent_dim=3,hidden=8,latent_conditioning='bilinear',uniform_mix=.005).double()
    with torch.no_grad():
        policy.latent_interaction.normal_()
    z = torch.randn(8,3,dtype=torch.double)
    x,logs = policy.sample(z,return_action_log_probs=True)
    live = policy.action_logits(x,z).log_softmax(-1)
    observed = live.gather(-1,x.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(logs,observed)
    torch.testing.assert_close(policy.log_prob(x,z),logs.sum(-1))
    torch.testing.assert_close(policy.log_prob_matrix(x,z).diagonal(),logs.sum(-1))
    for j in range(4):
        changed = x.clone()
        changed[:,j:] = 1-changed[:,j:]
        torch.testing.assert_close(policy.action_logits(changed,z)[:,j],policy.action_logits(x,z)[:,j])
    old = copy.deepcopy(policy).requires_grad_(False)
    ratio = (live-old.action_logits(x,z).log_softmax(-1)).exp()
    torch.testing.assert_close(ratio,torch.ones_like(ratio),rtol=0,atol=0)
    endpoints = torch.tensor(list(product(range(2),repeat=4)))
    torch.testing.assert_close(policy.log_prob(endpoints,z[:1].expand(len(endpoints),-1)).exp().sum(),
                               z.new_tensor(1.))


def test_bilinear_represents_opposite_latent_effects_by_prefix():
    policy = ContinuousARPolicy(2,latent_dim=1,hidden=1,layers=1,embedding_dim=1,
                                latent_conditioning='bilinear',latent_interaction_rank=1)
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.zero_()
        policy.backbone.net[0].weight[0,:2] = torch.tensor([-1.,1.])
        policy.latent_interaction[1].fill_(1.)
        policy.context_projection.fill_(1.)
    x = torch.tensor([[0,0],[1,0]])
    z = torch.tensor([[1.],[-1.]])
    p_positive = policy.action_logits(x,z[:1].expand(2,1))[:,1,1]
    p_negative = policy.action_logits(x,z[1:].expand(2,1))[:,1,1]
    assert p_positive[0]<p_negative[0] and p_positive[1]>p_negative[1]
    assert policy.latent_context_sensitivity(x,z)>0
    linear = ContinuousARPolicy(2,latent_dim=1,uniform_mix=.005)
    assert linear.latent_context_sensitivity(x,z)<1e-6


@pytest.mark.parametrize('variant',['baseline','fresh-generation','latent-off'])
def test_bilinear_replay_and_checkpoint(variant,tmp_path):
    out = tmp_path/'bilinear'
    cfg = Config(objective='continuous-posterior-ppo-replay',latent_conditioning='bilinear',
                 replay_variant=variant,n=4,hidden=8,latent_dim=2,ppo_epochs=2,budget=7,batch_size=3,
                 replay_batch_size=2,replay_latent_candidates=3,device='cpu',out=str(out),ppo_uniform_mix=.005)
    summary = train(cfg)
    assert summary['fe']==summary['objective_evaluations']==7 and summary['generator_updates']==6
    assert summary['replay_enabled'] and summary['latent_conditioning']=='bilinear'
    policy,payload = load_checkpoint(out/'checkpoint.pt')
    assert payload['latent_interaction_rank']==4
    if variant=='latent-off':
        assert summary['latent_context_sensitivity']==0
        assert all(not parameter.requires_grad and not parameter.count_nonzero()
                   for parameter in policy.latent_parameters())
    else:
        assert summary['latent_context_sensitivity']>0
        assert all(parameter.requires_grad for parameter in policy.latent_parameters())
    assert summary['posterior_proposals']==(4 if variant=='baseline' else 0)
    with pytest.raises(ValueError,match='continuous posterior PPO'):
        replace(cfg,objective='rl-eda',replay_variant='baseline').validate()
