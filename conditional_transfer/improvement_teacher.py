"""Frozen classifier-weighted teacher and independent behavior panels."""
from dataclasses import dataclass
import math
from time import perf_counter

import torch
from torch.nn import functional as F

from utils.continuous_policy import sample_orders
from .classifier import solution_keys
from .classifier_panel import _proposal, _uniform_solutions


TEACHER_SELECTION_FIELDS = (
    'teacher_status','teacher_log_z_min','teacher_log_z_mean','teacher_log_z_max','teacher_weight_ess',
    'teacher_candidate_novel_fraction','teacher_selected_novel_fraction','teacher_actor_seconds',
)
TEACHER_FIELDS = (
    *TEACHER_SELECTION_FIELDS,'actor_objective','teacher_warmup_actor','teacher_importance_ess',
    'teacher_nll_joint_before','teacher_nll_joint_after',
    'teacher_fresh_prefix_kl_before','teacher_fresh_prefix_kl_after','teacher_kl_penalty','teacher_actor_loss_total',
)
TEACHER_PPO_FIELDS = (
    'teacher_advantage_mean','teacher_advantage_std','teacher_advantage_min','teacher_advantage_max',
    'teacher_actor_samples','teacher_pg_loss_before','teacher_pg_loss_after',
    'teacher_joint_ratio_mean','teacher_joint_ratio_max','teacher_joint_clip_fraction',
    'teacher_archive_support','teacher_behavior_outside_archive',
)
TEACHER_NLL_FIELDS = (
    'teacher_prior','teacher_pool_draws','teacher_pool_unique','teacher_endpoints_per_anchor',
    'teacher_train_endpoints','teacher_pool_seconds','teacher_pool_scoring_seconds','teacher_update_seconds',
    'teacher_archive_unique','teacher_selected_novel_count',
    'teacher_train_endpoints_unique','teacher_floor_fraction_min','teacher_floor_fraction_mean',
    'teacher_floor_fraction_max',
)

ACQUISITION_FIELDS = (
    'acquisition_status','acquisition_baseline_samples','acquisition_panel_samples',
    'acquisition_selection_ess','acquisition_weight_ess','acquisition_weight_max',
    'acquisition_rank_reward_mean','acquisition_rank_reward_std',
    'acquisition_sampling_seconds','acquisition_actor_seconds',
)


def acquisition_index_weights(probabilities, indices):
    selected = probabilities.gather(1,indices[:,None]).squeeze(1)
    return (probabilities.shape[1]*selected).reciprocal()


@dataclass(frozen=True)
class AcquisitionPanel:
    endpoints: torch.Tensor
    old_joint: torch.Tensor
    weights: torch.Tensor
    baseline: torch.Tensor
    old_prefixes: torch.Tensor
    metrics: dict

    @classmethod
    @torch.no_grad()
    def select(cls, classifier, behavior, baseline, old_prefixes, panel_rng, index_rng):
        config = classifier.config
        size = config.teacher_candidates
        latent = next(behavior.parameters()).new_empty(size,0)
        panel,log_probs = behavior.sample(latent,return_action_log_probs=True,generator=panel_rng)
        logits = classifier.model.panel_logits(panel,baseline,config.transfer_delta/classifier.s0)
        log_score = F.logsigmoid(logits.double()).clamp_min(math.log(config.teacher_prob_floor))
        centered = log_score-log_score.amax(1,keepdim=True)
        probabilities = (config.teacher_score_power*centered).softmax(1)
        if not (probabilities>0).all():
            raise FloatingPointError('Acquisition index probabilities must be positive; reduce teacher-score-power')
        indices = torch.multinomial(probabilities,1,replacement=True,generator=index_rng).squeeze(1)
        weights = acquisition_index_weights(probabilities,indices)
        if not weights.isfinite().all():
            raise FloatingPointError('Nonfinite acquisition importance weights; reduce teacher-score-power')
        # Use rescaled weights only for ESS so squaring large weights cannot overflow.
        scaled = weights/weights.max()
        metrics = dict(acquisition_baseline_samples=len(baseline),acquisition_panel_samples=size,
                       acquisition_selection_ess=probabilities.square().sum(1).reciprocal().mean().item(),
                       acquisition_weight_ess=(scaled.sum().square()/scaled.square().sum()).item(),
                       acquisition_weight_max=weights.max().item())
        return cls(panel[indices],log_probs[indices].sum(-1,dtype=torch.double),weights,
                   baseline,old_prefixes,metrics)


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


def sampled_endpoint_nll_batches(policy, endpoints, chunk_size, *, orders=None, dimension=1):
    """Each chunk contributes to the same mean over endpoint draws."""
    denominator = len(endpoints)*dimension
    for start in range(0,len(endpoints),chunk_size):
        rows = slice(start,start+chunk_size)
        yield -joint_log_probs(policy,endpoints[rows],None if orders is None else orders[rows]).sum()/denominator


def _classifier_log_event(classifier, solutions, thresholds):
    chunk = classifier.config.likelihood_chunk_size
    logits = torch.cat([classifier.logits(xs,ys) for xs,ys in
                        zip(solutions.split(chunk),thresholds.split(chunk),strict=True)])
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Nonfinite classifier logits in teacher actor')
    return smoothed_log_event(logits,classifier.config.teacher_prob_floor)


@dataclass(frozen=True)
class SampledTeacherContext:
    pool: torch.Tensor
    weights: torch.Tensor
    novel: torch.Tensor
    metrics: dict

    def sample_indices(self, count, rng):
        return torch.multinomial(self.weights,count,replacement=True,generator=rng)

    @classmethod
    @torch.no_grad()
    def prepare(cls, classifier, behavior, latents, thresholds, pool_rng, *, order_rng=None):
        config = classifier.config
        count = config.teacher_candidates
        device = latents.device
        started = perf_counter()
        if config.teacher_prior=='uniform':
            pool = _uniform_solutions(count,classifier.action_sizes,device,pool_rng)
        else:
            args = {} if order_rng is None else {
                'order':sample_orders(count,len(classifier.action_sizes),order_rng,device)}
            pool = behavior.sample(latents.new_empty(count,0),generator=pool_rng,**args)
        if pool.is_cuda:
            torch.cuda.synchronize(device)
        pool_seconds = perf_counter()-started

        started = perf_counter()
        batch = len(thresholds)
        log_event = _classifier_log_event(classifier,pool.repeat(batch,1),
                                        thresholds.repeat_interleave(count)).reshape(batch,count)
        log_z = log_event.logsumexp(dim=1)-math.log(count)
        weights = log_event.softmax(dim=1).cpu()
        floor_fraction = (math.log(config.teacher_prob_floor)-log_z).exp()
        scoring_seconds = perf_counter()-started
        keys = solution_keys(pool)
        novel = torch.tensor([key not in classifier.known_fitness for key in keys])
        metrics = dict(teacher_prior=config.teacher_prior,teacher_pool_draws=count,teacher_pool_unique=len(set(keys)),
            teacher_archive_unique=len(classifier.known_fitness),
            teacher_pool_seconds=pool_seconds,teacher_pool_scoring_seconds=scoring_seconds,
            teacher_candidate_novel_fraction=novel.double().mean().item(),
            teacher_weight_ess=weights.square().sum(1).reciprocal().mean().item(),
            teacher_floor_fraction_min=floor_fraction.min().item(),
            teacher_floor_fraction_mean=floor_fraction.mean().item(),
            teacher_floor_fraction_max=floor_fraction.max().item(),
            teacher_log_z_min=log_z.min().item(),teacher_log_z_mean=log_z.mean().item(),
            teacher_log_z_max=log_z.max().item())
        return cls(pool,weights,novel,metrics)


@dataclass(frozen=True)
class VerifiedTeacherEndpoints:
    solutions: torch.Tensor


@dataclass(frozen=True)
class ImprovementTeacherContext:
    teacher_solutions: torch.Tensor
    teacher_mass: torch.Tensor
    metrics: dict
    behavior_samples: torch.Tensor
    behavior_log_probs: torch.Tensor
    advantages: torch.Tensor
    actor_normalizer: int | None = None

    @classmethod
    @torch.no_grad()
    def from_archive(cls, panel, behavior, latents, config, behavior_rng):
        # Integrate the signed mass exactly on teacher support, and sample
        # only the behavior contribution outside that support.
        mass = panel.weights.mean(0)
        supported = mass > 0
        support, mass = panel.solutions[supported], mass[supported]
        samples = behavior.sample(latents.new_empty(config.teacher_actor_samples,0),generator=behavior_rng)
        outside = ~(samples[:,None,:]==support[None,:,:]).all(-1).any(-1)
        actor_solutions = torch.cat((support,samples[outside]))
        old_logs = torch.cat([joint_log_probs(behavior,xs) for xs in
                              actor_solutions.split(config.likelihood_chunk_size)]).double()
        if not old_logs.isfinite().all():
            raise FloatingPointError('Nonfinite behavior likelihood in empirical teacher-PPO')
        support_count = len(support)
        signed_mass = mass-old_logs[:support_count].exp()
        coefficients = torch.cat((signed_mass,old_logs.new_full(
            (len(actor_solutions)-support_count,), -1/config.teacher_actor_samples)))
        metrics = dict(teacher_actor_samples=config.teacher_actor_samples,
                       teacher_archive_support=support_count,
                       teacher_behavior_outside_archive=len(actor_solutions)-support_count,
                       teacher_weight_ess=panel.metrics['transfer_teacher_ess'],
                       teacher_candidate_novel_fraction=0.,teacher_selected_novel_fraction=0.)
        return cls(support,mass,metrics,actor_solutions,old_logs,coefficients,1)

    @classmethod
    @torch.no_grad()
    def prepare(cls, classifier, behavior, latents, thresholds, component_rng, proposal_rng,
                endpoint_rng, behavior_rng):
        config = classifier.config
        batch = len(latents)
        candidates,_ = _proposal(behavior,latents,classifier.action_sizes,config,component_rng,proposal_rng)
        support,inverse = candidates.unique(dim=0,return_inverse=True)

        def behavior_log_probs(solutions):
            return torch.cat([joint_log_probs(behavior,xs)
                              for xs in solutions.split(config.likelihood_chunk_size)])

        old_candidate = behavior_log_probs(support)[inverse].reshape(batch,-1)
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
