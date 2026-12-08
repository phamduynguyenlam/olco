"""Tensor-only per-bit surrogates and joint preference loss."""
import torch
from torch.nn import functional as F


def joint_teacher_nll(log_probs, mass):
    """Joint NLL contribution with frozen mass normalized over the whole panel."""
    return -(log_probs.double()*mass.detach().double()).sum()


def joint_teacher_pg_terms(ratio, advantages, clip_epsilon=None):
    """Per-draw negative PPO surrogate using a joint likelihood ratio."""
    advantage = advantages.detach().to(ratio)
    weighted = ratio*advantage
    if clip_epsilon is not None:
        clipped = ratio.clamp(1-clip_epsilon,1+clip_epsilon)
        weighted = torch.minimum(weighted,clipped*advantage)
    return -weighted


def acquisition_ppo_actor(ratio, rewards, weights, clip_epsilon=None):
    """Average over draws with detached inverse selection weights."""
    return (weights.detach()*joint_teacher_pg_terms(ratio,rewards,clip_epsilon)).mean()


def fresh_prefix_kl(live, behavior):
    """Sum action and variable KL(behavior || live), then average fresh rows."""
    behavior = behavior.detach().double()
    masked = behavior.isneginf()
    delta = behavior.masked_fill(masked,0.)-live.double().masked_fill(masked,0.)
    return (behavior.exp()*delta).sum(dim=(-1,-2)).mean()


def per_bit_surrogate_loss(live, old, actions, advantages, *, kl_coef,
                           entropy_coef, clipping, clip_epsilon, return_actor=False):
    """Categorical surrogate with a frozen policy at the same generation context."""
    old = old.detach()
    log_ratio = (live-old).gather(-1,actions.long().unsqueeze(-1)).squeeze(-1)
    ratio = log_ratio.exp()
    advantage = advantages.detach().to(log_ratio.dtype)[:,None]
    weighted = ratio*advantage
    if clipping:
        clipped = ratio.clamp(1-clip_epsilon,1+clip_epsilon)
        weighted = torch.minimum(weighted,clipped*advantage)
        clip_fraction = (ratio!=clipped).float().mean()
    else:
        clip_fraction = ratio.new_zeros((),dtype=torch.float32)
    actor = -weighted.mean()
    kl_delta = (old-live).masked_fill(old.isneginf(),0.)
    kl = (old.exp()*kl_delta).sum(-1).mean()
    entropy_input = live if entropy_coef else live.detach()
    entropy = -(entropy_input.exp()*entropy_input.masked_fill(entropy_input.isneginf(),0.)).sum(-1).mean()
    loss = actor+kl_coef*kl
    if entropy_coef:
        loss = loss-entropy_coef*entropy
    diagnostics = {
        'ppo_actor_loss':actor.detach(), 'kl':kl.detach(), 'kl_penalty':(kl_coef*kl).detach(),
        'ppo_entropy':entropy.detach(), 'ppo_clip_fraction':clip_fraction.detach(),
        'ratio_mean':ratio.detach().mean(), 'ratio_max':ratio.detach().amax(),
    }
    return (loss, diagnostics, actor) if return_actor else (loss, diagnostics)


def preference_transfer_loss(live_winner_joint_log_probs, live_loser_joint_log_probs,
                             old_winner_joint_log_probs, old_loser_joint_log_probs, *, dimension):
    """Return the unweighted loss and live-minus-old joint preference margin."""
    margin = ((live_winner_joint_log_probs-live_loser_joint_log_probs)
              -(old_winner_joint_log_probs.detach()-old_loser_joint_log_probs.detach()))
    if not margin.numel():
        return margin.sum(), {'preference_margin':margin.detach().sum()}
    return -F.logsigmoid(margin).mean()/dimension, {'preference_margin':margin.detach().mean()}


def conditional_transfer_loss(joint_log_probs, *, dimension, weights=None):
    """Per-variable NLL under exact teacher weights or an already sampled panel."""
    if joint_log_probs.numel()==0:
        return joint_log_probs.sum()*0.
    if weights is None:
        return -joint_log_probs.mean()/dimension
    return -(weights.detach().to(joint_log_probs)*joint_log_probs).sum(-1).mean()/dimension


def relative_transfer_loss(live_plus, live_anchor, old_plus, old_anchor, target, *, weights=None):
    """Regress changes in joint log-likelihood preference against fitness gaps."""
    score = (live_plus-old_plus.detach())-(live_anchor-old_anchor.detach())[:,None]
    target = target.detach().to(score)
    if not score.numel():
        zero = score.sum()
        return zero,{'score':zero.detach(),'target':zero.detach(),'mse':zero.detach()}
    residual = score-target
    if weights is not None:
        mass = weights.detach().to(score)
        residual = residual.masked_fill(mass==0,0.)
        mean = lambda values: (mass*values.masked_fill(mass==0,0.)).sum(-1).mean()
    else:
        mean = torch.mean
    loss = mean(residual.square())
    return loss,{'score':mean(score.detach()),'target':mean(target),'mse':loss.detach()}
