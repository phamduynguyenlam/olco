"""Exact small-space checks for the masked diffusion likelihood and objectives."""
import copy
from itertools import product

import pytest
import torch

from main_olco import Config
from utils.diffusion_estimators import diffusion_target_weights,weighted_path_loss
from utils.diffusion_policy import MaskedDiffusionPolicy
from utils.replay_weighted_likelihood import PreferenceReplay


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


def test_diffusion_preference_scores_each_endpoint_on_the_same_schedule():
    old = small_policy().requires_grad_(False)
    live = copy.deepcopy(old).requires_grad_(True)
    loser = torch.tensor([[0,0]])
    winner = torch.tensor([[1,1]])
    rng = torch.Generator().manual_seed(14)
    elites = [{'solution':winner[0],'fitness':2.}]
    assert PreferenceReplay.prepare(loser,torch.tensor([2.]),elites,10.,rng) is None
    pair = PreferenceReplay.prepare(loser,torch.tensor([1.]),elites,10.,rng)
    schedule = torch.tensor([[1,2]])
    pair.refresh(old,schedule)
    assert pair.loss(live).item()==pytest.approx(torch.log(torch.tensor(2.)).item()/2)

    schedule = torch.tensor([[2,1]])
    pair.refresh(old,schedule)
    for cached,endpoint in zip(pair.old_log_probs,(winner,loser)):
        torch.testing.assert_close(cached,old.log_prob(endpoint,schedule))
        assert not cached.requires_grad
    with torch.no_grad():
        live.head.bias.add_(torch.tensor([.1,-.1]))
    margin = ((live.log_prob(winner,schedule)-live.log_prob(loser,schedule))
              -(old.log_prob(winner,schedule)-old.log_prob(loser,schedule)))
    loss = pair.loss(live)
    torch.testing.assert_close(loss,torch.nn.functional.softplus(-margin).mean()/2)
    loss.backward()
    assert live.head.weight.grad.count_nonzero()
    assert all(parameter.grad is None for parameter in old.parameters())


def test_weighted_path_loss_bounds_terminal_cross_entropy():
    policy = small_policy()
    X,R,endpoints,schedules = enumerate_paths(policy)
    path_tokens = policy.path_token_log_prob(X,R).reshape(len(endpoints),len(schedules))
    weights = diffusion_target_weights(torch.tensor([2.,0.,5.,1.]),2.)
    bound = weighted_path_loss(path_tokens.mean(-1),weights).loss
    exact_terminal = policy.path_log_prob(X,R).exp().reshape_as(path_tokens).sum(-1)
    terminal_nll = -(weights*exact_terminal.log()).sum()
    assert bound.item()>=terminal_nll.item()-1e-12


@pytest.mark.parametrize('mode',['same','cross'])
def test_diffusion_runner_checkpoint_and_compute_counts(tmp_path,mode):
    import csv
    from environment.runner import train
    from utils.checkpoints import load_checkpoint

    config = Config(policy_arch='masked-diffusion',objective='diffusion-weighted-elbo',trajectory_training=mode,
        n=3,hidden=8,layers=1,attention_heads=2,ffn_dim=12,diffusion_steps=3,
        trajectory_refresh_every=2,budget=7,batch_size=3,ppo_epochs=3,device='cpu',out=str(tmp_path/'run'))
    summary = train(config)
    assert summary['fe']==summary['objective_evaluations']==7
    assert summary['generator_updates']==9 and summary['latent_dim'] is None
    assert summary['generation_denoiser_forwards']==3
    assert summary['update_denoiser_forwards']==4
    assert 1<=summary['training_active_steps']<=3
    policy,payload = load_checkpoint(tmp_path/'run'/'checkpoint.pt')
    assert isinstance(policy,MaskedDiffusionPolicy) and policy.sample(1,False).shape==(1,3)
    assert payload['config']['latent_dim'] is None and payload['trajectory_rng'].numel()>0
    with (tmp_path/'run'/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert 'ratio_ess' not in rows[-1] and float(rows[-1]['target_weight_ess'])==1.


def test_removed_diffusion_path_ratio_and_replay_variant_validation():
    from dataclasses import replace

    base = Config(policy_arch='masked-diffusion',objective='diffusion-posterior-ppo-replay',
                  replay_variant='preference-transfer')
    base.validate()
    with pytest.raises(ValueError,match='was removed'):
        replace(base,objective='diffusion-path-ratio').validate()
    with pytest.raises(ValueError,match='replay objective'):
        replace(base,objective='diffusion-posterior-ppo').validate()
    with pytest.raises(ValueError,match='Diffusion replay supports'):
        replace(base,replay_variant='balanced').validate()
