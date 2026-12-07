"""Frozen classifier-weighted teacher and independent behavior panels."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from utils.continuous_policy import sample_orders
from .classifier import solution_keys
from .classifier_panel import _proposal


TEACHER_FIELDS = (
    'actor_objective','teacher_status','teacher_warmup_actor','teacher_log_z_min','teacher_log_z_mean',
    'teacher_log_z_max','teacher_weight_ess','teacher_importance_ess','teacher_candidate_novel_fraction',
    'teacher_selected_novel_fraction','teacher_actor_seconds','teacher_nll_joint_before','teacher_nll_joint_after',
    'teacher_fresh_prefix_kl_before','teacher_fresh_prefix_kl_after','teacher_kl_penalty','teacher_actor_loss_total',
)
TEACHER_PPO_FIELDS = (
    'teacher_advantage_mean','teacher_advantage_std','teacher_advantage_min','teacher_advantage_max',
    'teacher_actor_samples','teacher_pg_loss_before','teacher_pg_loss_after',
    'teacher_joint_ratio_mean','teacher_joint_ratio_max','teacher_joint_clip_fraction',
)


def smoothed_log_event(logits, floor):
    log_event = F.logsigmoid(logits.double())
    if floor==1:
        return torch.zeros_like(log_event)
    return torch.logaddexp(log_event+math.log1p(-floor),log_event.new_tensor(math.log(floor)))


@torch.no_grad()
def importance_teacher(log_behavior, log_event, action_sizes, uniform_prob):
    if uniform_prob==0:
        log_importance = torch.zeros_like(log_behavior)
    else:
        log_uniform = -sum(math.log(size) for size in action_sizes)
        log_proposal = log_behavior.new_tensor(log_uniform)
        if uniform_prob<1:
            log_proposal = torch.logaddexp(log_behavior+math.log1p(-uniform_prob),
                                          log_proposal+math.log(uniform_prob))
        log_importance = log_behavior-log_proposal
    log_mass = log_importance+log_event
    log_z = log_mass.logsumexp(dim=1)-math.log(log_mass.shape[1])
    return log_mass.softmax(dim=1),log_z,log_importance


def joint_log_probs(policy, solutions, orders=None):
    order_args = {} if orders is None else {'order':orders}
    return policy.log_prob(solutions,next(policy.parameters()).new_empty(len(solutions),0),**order_args)


def _classifier_log_event(classifier, solutions, thresholds):
    chunk = classifier.config.likelihood_chunk_size
    logits = torch.cat([classifier.logits(xs,ys) for xs,ys in
                        zip(solutions.split(chunk),thresholds.split(chunk),strict=True)])
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Nonfinite classifier logits in teacher actor')
    return smoothed_log_event(logits,classifier.config.teacher_prob_floor)


@dataclass(frozen=True)
class ImprovementTeacherContext:
    teacher_solutions: torch.Tensor
    teacher_mass: torch.Tensor
    metrics: dict
    behavior_samples: torch.Tensor | None = None
    behavior_log_probs: torch.Tensor | None = None
    advantages: torch.Tensor | None = None

    @classmethod
    @torch.no_grad()
    def prepare(cls, classifier, behavior, latents, thresholds, component_rng, proposal_rng,
                endpoint_rng, behavior_rng=None, *, order_rng=None):
        config = classifier.config
        batch = len(latents)
        candidate_orders = None
        if order_rng is not None:
            n = len(classifier.action_sizes)
            candidate_orders = sample_orders(batch*config.teacher_candidates,n,order_rng,latents.device)
        proposal_args = {} if candidate_orders is None else {'orders':candidate_orders}
        candidates,_ = _proposal(behavior,latents,classifier.action_sizes,config,component_rng,proposal_rng,**proposal_args)
        support,inverse = candidates.unique(dim=0,return_inverse=True)

        def behavior_log_probs(solutions, orders=None):
            chunk = config.likelihood_chunk_size
            return torch.cat([joint_log_probs(behavior,solutions[i:i+chunk],
                              None if orders is None else orders[i:i+chunk])
                              for i in range(0,len(solutions),chunk)])

        # The uniform order distribution cancels in the augmented proposal ratio.
        # Duplicate bitstrings with different generation orders can have different likelihoods.
        if candidate_orders is None:
            old_candidate = behavior_log_probs(support)[inverse]
        else:
            old_candidate = behavior_log_probs(candidates,candidate_orders)
        old_candidate = old_candidate.reshape(batch,-1)
        log_event = _classifier_log_event(classifier,candidates,
            thresholds.repeat_interleave(config.teacher_candidates)).reshape_as(old_candidate)
        weights,log_z,log_importance = importance_teacher(
            old_candidate,log_event,classifier.action_sizes,config.teacher_uniform_prob)
        if not torch.cat((log_z,old_candidate.flatten())).isfinite().all():
            raise FloatingPointError('Nonfinite behavior likelihood or importance normalizer in teacher actor')

        # Novelty is diagnostic only, including for previously evaluated candidates.
        novel = weights.new_tensor([key not in classifier.known_fitness for key in solution_keys(candidates)])
        novel = novel.reshape_as(weights)
        inverse = inverse.reshape_as(weights)
        if config.transfer_samples:
            draws = torch.multinomial(weights.cpu(),config.transfer_samples,replacement=True,
                                      generator=endpoint_rng).to(candidates.device)
            columns = inverse.gather(1,draws).flatten()
            selected_novel = novel.gather(1,draws).mean()
            selected,counts = columns.unique(return_counts=True)
            mass = counts.to(weights)/columns.numel()
            support = support[selected]
        else:
            selected_novel = (weights*novel).sum(dim=1).mean()
            mass = weights.new_zeros(len(support)).scatter_add_(0,inverse.flatten(),weights.flatten()/batch)

        metrics = dict(teacher_log_z_min=log_z.min().item(),teacher_log_z_mean=log_z.mean().item(),
            teacher_log_z_max=log_z.max().item(),teacher_weight_ess=weights.square().sum(1).reciprocal().mean().item(),
            teacher_importance_ess=log_importance.softmax(1).square().sum(1).reciprocal().mean().item(),
            teacher_candidate_novel_fraction=novel.mean().item(),teacher_selected_novel_fraction=selected_novel.item())
        if config.actor_objective!='teacher-ppo':
            return cls(support,mass,metrics)

        if behavior_rng is None:
            raise ValueError('Teacher-PPO requires an independent behavior sampling generator')
        sample_count = config.teacher_actor_samples
        samples = behavior.sample(latents.new_empty(sample_count,0),generator=behavior_rng)
        old_samples = behavior_log_probs(samples)
        behavior_event = _classifier_log_event(classifier,samples.repeat(batch,1),
            thresholds.repeat_interleave(sample_count)).reshape(batch,sample_count)
        advantage = (behavior_event-log_z[:,None]).logsumexp(dim=0).sub(math.log(batch)).expm1()
        if not torch.cat((old_samples,advantage)).isfinite().all():
            raise FloatingPointError('Nonfinite teacher-PPO behavior likelihood or advantages')
        metrics.update(teacher_advantage_mean=advantage.mean().item(),teacher_advantage_std=advantage.std(unbiased=False).item(),
            teacher_advantage_min=advantage.min().item(),teacher_advantage_max=advantage.max().item(),
            teacher_actor_samples=sample_count)
        return cls(support,mass,metrics,samples,old_samples,advantage)
