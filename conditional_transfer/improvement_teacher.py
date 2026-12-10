"""Frozen-panel importance sampling for the sampled-endpoint teacher."""
from dataclasses import dataclass
import math
from time import perf_counter

import torch
from torch.nn import functional as F

from .classifier import far_enough, solution_keys
from .classifier_panel import _uniform_solutions


def joint_log_probs(policy, solutions, latent=None):
    if latent is None:
        latent = next(policy.parameters()).new_empty(len(solutions),0)
    return policy.log_prob(solutions,latent)


def panel_latents(policy, size, latent_rng):
    """Fresh N(0, I) latents for panel draws; empty when the policy is unconditional."""
    reference = next(policy.parameters())
    dimension = getattr(policy,'conditioning_dim',0)
    if not dimension:
        return reference.new_empty(size,0)
    if latent_rng is None:
        raise ValueError('Latent panel sampling needs an independent latent RNG')
    return torch.randn(size,dimension,generator=latent_rng,dtype=reference.dtype).to(reference.device)


def log_teacher_score(logits, transform, beta, floor):
    log_probability = F.logsigmoid(logits.double())
    if floor==1:
        log_probability = torch.zeros_like(log_probability)
    elif floor:
        log_probability = torch.logaddexp(log_probability+math.log1p(-floor),
                                          log_probability.new_tensor(math.log(floor)))
    if transform=='exponential':
        return beta*log_probability.exp()
    return (beta if transform=='power' else 1.)*log_probability


def whole_solution_mixture(log_behavior, log_uniform, epsilon):
    return torch.logaddexp(log_behavior+math.log1p(-epsilon),
                           log_behavior.new_tensor(log_uniform+math.log(epsilon)))


def tempered_prior_log_mass(log_score, log_proposal, temperature):
    """Log importance mass of the target (q_s * s)^tau under proposal q_s.

    log w = tau * log s + (tau - 1) * log q_s, the closed-form solution of
    min_q KL(q || q_s) - E_q[log s] - alpha * H(q) with tau = 1 / (1 + alpha).
    """
    return temperature*log_score+(temperature-1.)*log_proposal


def target_kl(weights):
    """Self-normalized estimate of KL(p || proposal) per anchor, averaged: sum_m w log(M w)."""
    if not len(weights):
        return None
    size = weights.shape[1]
    terms = torch.where(weights>0,weights*(weights*size).log(),weights.new_zeros(()))
    return terms.sum(1).mean().item()


def normalized_teacher_weights(log_score, log_target=0., log_proposal=0., credible=None):
    log_mass = (log_score+log_target-log_proposal).detach()
    if torch.isnan(log_mass).any() or torch.isposinf(log_mass).any():
        raise FloatingPointError('Invalid teacher importance weights')
    valid = torch.isfinite(log_mass).any(1)
    if credible is not None:
        valid &= credible
    rows = valid.nonzero(as_tuple=True)[0]
    return rows,log_mass[rows].softmax(1)


@dataclass(frozen=True)
class SampledTeacherContext:
    pool: torch.Tensor
    weights: torch.Tensor
    novel: torch.Tensor
    metrics: dict
    anchor_indices: torch.Tensor
    scores: torch.Tensor
    latents: torch.Tensor | None = None

    def sample_indices(self, count, rng):
        return torch.multinomial(self.weights,count,replacement=True,generator=rng)

    @classmethod
    @torch.no_grad()
    def from_known_fitness(cls, classifier, policy, anchors, rewards, pool_rng, *, latent_rng=None):
        """Exact indicator on already evaluated q_new draws; unknown draws carry zero mass."""
        size = classifier.config.teacher_candidates
        latents = panel_latents(policy,size,latent_rng)
        pool = policy.sample(latents,generator=pool_rng)
        keys = solution_keys(pool)
        known = classifier.known_fitness
        fitness = torch.tensor([known.get(key,float('-inf')) for key in keys],dtype=torch.double)
        gaps = fitness[None,:]-rewards.detach().double().cpu()[:,None]
        # Same strict convention (and minimum Hamming distance) as the pairwise classifier label.
        eligible = gaps>classifier.margin
        if classifier.min_distance:
            eligible &= far_enough(pool[None].cpu(),anchors[:,None].cpu(),classifier.min_distance)
        rows = eligible.any(1).nonzero(as_tuple=True)[0]
        temperature = classifier.config.teacher_prior_temperature
        if temperature==1:
            weights = eligible[rows].double()
            weights = weights/weights.sum(1,keepdim=True)
        else:
            # The indicator is invariant to the power; only the q_s factor is tempered.
            log_behavior = torch.cat([joint_log_probs(policy,x) for x in
                                      pool.split(classifier.config.likelihood_chunk_size)]).double().cpu()
            log_score = torch.zeros_like(gaps).masked_fill(~eligible,-torch.inf)
            log_mass = tempered_prior_log_mass(log_score[rows],log_behavior,temperature)
            weights = log_mass.softmax(1)
        metrics = dict(teacher_pool_draws=size,teacher_pool_unique=len(set(keys)),
                       teacher_valid_anchors=len(rows),teacher_archive_unique=len(known),
                       teacher_candidate_novel_fraction=sum(key not in known for key in keys)/size,
                       teacher_weight_ess=weights.square().sum(1).reciprocal().mean().item() if len(rows) else None,
                       teacher_max_weight=weights.max().item() if len(rows) else None,
                       teacher_target_kl=target_kl(weights))
        return cls(pool,weights,torch.tensor([key not in known for key in keys]),metrics,rows,
                   eligible[rows].double(),latents)

    @classmethod
    @torch.no_grad()
    def prepare(cls, classifier, behavior, anchors, thresholds, pool_rng, component_rng, *, latent_rng=None,
                extra_rng=None):
        """extra_rng enables the pairwise classifier's added candidates (best-solution neighbours and
        elite perturbations), appended after the behavior draws with fresh latents; the teacher
        normalizes classifier-score weights over the whole panel."""
        config = classifier.config
        size,device = config.teacher_candidates,anchors.device
        started = perf_counter() if config.debug else None
        latent = panel_latents(behavior,size,latent_rng)
        if config.teacher_proposal=='behavior':
            pool = behavior.sample(latent,generator=pool_rng)
        elif config.teacher_proposal=='uniform':
            pool = _uniform_solutions(size,classifier.action_sizes,device,pool_rng)
        else:
            uniform = torch.rand(size,generator=component_rng)<config.teacher_uniform_prob
            uniform_count = int(uniform.sum())
            uniform = uniform.to(device)
            pool = torch.empty((size,anchors.shape[1]),dtype=torch.long,device=device)
            if uniform_count:
                pool[uniform] = _uniform_solutions(uniform_count,classifier.action_sizes,device,pool_rng)
            if uniform_count<size:
                pool[~uniform] = behavior.sample(latent[~uniform],generator=pool_rng)
        extra_info = {}
        if extra_rng is not None:
            extras,extra_info = classifier.panel_extras(extra_rng)
            if extras is not None:
                pool = torch.cat([pool,extras.to(pool)])
                latent = torch.cat([latent,panel_latents(behavior,len(extras),extra_rng).to(latent)])
        if config.debug and pool.is_cuda:
            torch.cuda.synchronize(device)
        sampling_seconds = perf_counter()-started if config.debug else None
        started = perf_counter() if config.debug else None
        if config.classifier_type=='pairwise':
            classifier.observe_panel(pool,anchors)
            logits = classifier.model.panel_logits(pool,anchors,classifier.margin/classifier.s0,
                                                   **classifier.distance_inputs())
        else:
            logits = torch.cat([classifier.logits(x,t) for x,t in zip(
                pool.repeat(len(anchors),1).split(config.likelihood_chunk_size),
                thresholds.repeat_interleave(size).split(config.likelihood_chunk_size),strict=True)]).reshape(len(anchors),size)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite classifier logits')
        log_score = log_teacher_score(logits,config.teacher_score_transform,
                                     config.teacher_score_power,config.teacher_prob_floor)
        target = proposal = 0.
        if config.teacher_prior!=config.teacher_proposal:
            log_uniform = -sum(math.log(n) for n in classifier.action_sizes)
            log_behavior = torch.cat([joint_log_probs(behavior,x) for x in pool.split(config.likelihood_chunk_size)])
            target = log_uniform if config.teacher_prior=='uniform' else log_behavior
            if config.teacher_proposal=='mixture':
                proposal = whole_solution_mixture(log_behavior,log_uniform,config.teacher_uniform_prob)
            else:
                proposal = log_uniform if config.teacher_proposal=='uniform' else log_behavior
        elif config.teacher_prior_temperature!=1:
            # Prior and proposal are both q_s: target (q_s * s)^tau, proposal q_s.
            proposal = torch.cat([joint_log_probs(behavior,x) for x in pool.split(config.likelihood_chunk_size)])
            log_score = tempered_prior_log_mass(log_score,proposal.to(log_score.dtype),config.teacher_prior_temperature)
            proposal = 0.
        credible =((logits>=0).any(1) if classifier.adaptive_margin and
                    config.algorithm not in ('classifier-ct-nll','sequential-ct-nll',
                                             'acquisition-ppo','acquisition-nll') else None)
        rows,weights = normalized_teacher_weights(log_score,target,proposal,credible)
        keys = solution_keys(pool)
        novel = torch.tensor([key not in classifier.known_fitness for key in keys])
        scores = logits[rows].double().sigmoid().cpu()
        weights,rows = weights.cpu(),rows.cpu()
        metrics = dict(teacher_pool_draws=size,teacher_pool_unique=len(set(keys)),
                       teacher_valid_anchors=len(rows),teacher_archive_unique=len(classifier.known_fitness),
                       teacher_candidate_novel_fraction=novel.double().mean().item(),
                       teacher_weight_ess=weights.square().sum(1).reciprocal().mean().item() if len(rows) else None,
                       teacher_max_weight=weights.max().item() if len(rows) else None,
                       teacher_target_kl=target_kl(weights))
        if extra_rng is not None:
            metrics.update(extra_info,teacher_extra_weight_mass=(weights[:,size:].sum(1).mean().item()
                                                                 if len(rows) and len(pool)>size else None))
        if config.debug:
            metrics.update(teacher_pool_seconds=sampling_seconds,teacher_pool_scoring_seconds=perf_counter()-started)
        return cls(pool,weights,novel,metrics,rows,scores,latent)
