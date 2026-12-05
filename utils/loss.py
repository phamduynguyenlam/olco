"""Tensor-only per-bit surrogates and joint preference loss."""
import torch
from torch.nn import functional as F


def reduce_per_bit_surrogate(live, log_ratio, kl_old, advantages, *, kl_coef,
                             entropy_coef, clipping, clip_epsilon, return_actor=False):
    """Reduce the surrogate when the observed-action log ratio is cached."""
    ratio = log_ratio.exp()
    advantage = advantages.detach()[:,None]
    weighted = ratio*advantage
    if clipping:
        clipped = ratio.clamp(1-clip_epsilon,1+clip_epsilon)
        weighted = torch.minimum(weighted,clipped*advantage)
        clip_fraction = (ratio!=clipped).float().mean()
    else:
        clip_fraction = ratio.new_zeros((),dtype=torch.float32)
    actor = -weighted.mean()
    kl_old = kl_old.detach()
    kl_delta = (kl_old-live).masked_fill(kl_old.isneginf(),0.)
    kl = (kl_old.exp()*kl_delta).sum(-1).mean()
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


def per_bit_surrogate_loss(live_train_log_probs, old_train_log_probs, old_generation_log_probs,
                           actions, advantages, *, ratio_reference, kl_reference,
                           kl_coef, entropy_coef, clipping, clip_epsilon, return_actor=False):
    """Compute a categorical surrogate with independently selected old contexts."""
    old = {'training':old_train_log_probs.detach(),'generation':old_generation_log_probs.detach()}
    log_ratio = (live_train_log_probs-old[ratio_reference]).gather(-1,actions.long().unsqueeze(-1)).squeeze(-1)
    return reduce_per_bit_surrogate(live_train_log_probs,log_ratio,old[kl_reference],
        advantages.to(log_ratio.dtype),kl_coef=kl_coef,entropy_coef=entropy_coef,
        clipping=clipping,clip_epsilon=clip_epsilon,return_actor=return_actor)


def preference_transfer_loss(live_winner_joint_log_probs, live_loser_joint_log_probs,
                             old_winner_joint_log_probs, old_loser_joint_log_probs, *, dimension):
    """Return the unweighted loss and live-minus-old joint preference margin."""
    margin = ((live_winner_joint_log_probs-live_loser_joint_log_probs)
              -(old_winner_joint_log_probs.detach()-old_loser_joint_log_probs.detach()))
    if not margin.numel():
        return margin.sum(), {'preference_margin':margin.detach().sum()}
    return -F.logsigmoid(margin).mean()/dimension, {'preference_margin':margin.detach().mean()}


def prior_distillation_loss(live_log_probs, teacher_log_probs):
    """Mean conditional KL from a frozen teacher to the live policy."""
    teacher = teacher_log_probs.detach()
    return (teacher.exp() * (teacher - live_log_probs)).sum(-1).mean()


def empirical_prior_loss(live_log_probs, actions):
    """Mean negative log likelihood per variable on the elite panel."""
    return -live_log_probs.gather(-1, actions.long().unsqueeze(-1)).mean()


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
