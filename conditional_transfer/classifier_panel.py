"""Finite classifier-weighted panels from a whole-solution mixture proposal."""
import math
from time import perf_counter

import torch
from torch.nn import functional as F

from .classifier import solution_keys
from .teacher import ConditionalTransferContext


PANEL_FIELDS = (
    'transfer_teacher_status','transfer_threshold_min','transfer_threshold_mean','transfer_threshold_max',
    'transfer_candidate_count','transfer_behavior_candidates','transfer_uniform_candidates',
    'transfer_candidate_novel_fraction','transfer_selected_novel_fraction',
    'transfer_predicted_mass_min','transfer_predicted_mass_mean','transfer_predicted_mass_max',
    'transfer_proposal_seconds','transfer_scoring_seconds',
)


def _uniform_solutions(count, action_sizes, device, generator):
    result = torch.empty((count,len(action_sizes)),device=device,dtype=torch.long)
    for size in sorted(set(action_sizes)):
        variables = [index for index,cardinality in enumerate(action_sizes) if cardinality==size]
        result[:,variables] = torch.randint(size,(count,len(variables)),device=device,generator=generator)
    return result


@torch.no_grad()
def _proposal(behavior, latents, action_sizes, config, component_rng, sample_rng, *, orders=None):
    count = len(latents)*config.teacher_candidates
    uniform = torch.rand(count,generator=component_rng)<config.teacher_uniform_prob
    num_uniform = int(uniform.sum())
    uniform = uniform.to(latents.device)
    result = torch.empty((count,len(action_sizes)),device=latents.device,dtype=torch.long)
    if num_uniform:
        result[uniform] = _uniform_solutions(num_uniform,action_sizes,latents.device,sample_rng)
    if num_uniform<count:
        repeated_latents = latents.repeat_interleave(config.teacher_candidates,dim=0)
        order_args = {} if orders is None else {'order':orders[~uniform]}
        result[~uniform] = behavior.sample(repeated_latents[~uniform],generator=sample_rng,**order_args)
    if latents.is_cuda:
        torch.cuda.synchronize(latents.device)
    return result,num_uniform


@torch.no_grad()
def candidate_log_scores(classifier, candidates, thresholds):
    keys = solution_keys(candidates)
    fitness = torch.tensor([classifier.known_fitness.get(key,float('nan')) for key in keys],dtype=torch.double)
    novel = fitness.isnan()
    scores = torch.full_like(fitness,-torch.inf)
    scores[fitness>thresholds] = 0.
    if novel.any():
        logits = classifier.logits(candidates[novel.to(candidates.device)],thresholds[novel])
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite classifier proposal logits')
        scores[novel] = F.logsigmoid(logits.double()).cpu()
    return scores,novel


@torch.no_grad()
def weighted_panel(config, fresh_x, candidates, log_scores, novel, generator, diagnostics):
    count = config.teacher_candidates
    log_scores = log_scores.view(len(fresh_x),count)
    log_mass = torch.logsumexp(log_scores,dim=1)-math.log(count)
    mass = log_mass.exp()
    diagnostics.update(transfer_predicted_mass_min=mass.min().item(),
                       transfer_predicted_mass_mean=mass.mean().item(),
                       transfer_predicted_mass_max=mass.max().item())
    valid = log_mass.isfinite()
    if config.teacher_min_mass>0:
        valid &= log_mass>=math.log(config.teacher_min_mass)
    rows = valid.nonzero().flatten()
    if not len(rows):
        diagnostics['transfer_teacher_status'] = 'no_candidate_mass' if not log_mass.isfinite().any() else 'low_predicted_mass'
        return None

    weights = log_scores[rows].softmax(dim=1)
    eligible = log_scores[rows].isfinite()
    novelty = novel.view(len(fresh_x),count)[rows]
    if config.transfer_samples:
        local_cols = torch.multinomial(weights,config.transfer_samples,replacement=True,generator=generator)
        row_ids = torch.arange(len(rows))[:,None].expand_as(local_cols)
        selected_novelty = novelty.gather(1,local_cols).double().mean()
    else:
        row_ids,local_cols = eligible.nonzero(as_tuple=True)
        selected_novelty = (weights*novelty).sum(1).mean()
    # Each proposal draw keeps its distinct column, even when a solution repeats.
    cols = rows[row_ids]*count+local_cols
    diagnostics.update(transfer_teacher_status='active',transfer_selected_novel_fraction=selected_novelty.item())
    device = fresh_x.device
    rows = rows.to(device)
    return ConditionalTransferContext(config,rows,candidates,weights.to(device),eligible.to(device),
        row_ids.to(device),cols.to(device),None,fresh_x[rows].detach(),None,len(fresh_x))


@torch.no_grad()
def prepare_classifier_panel(classifier, behavior, fresh_x, latents, thresholds, component_rng,
                             proposal_rng, resampling_rng, diagnostics):
    config = classifier.config
    started = perf_counter()
    candidates,num_uniform = _proposal(behavior,latents,classifier.action_sizes,config,component_rng,proposal_rng)
    diagnostics.update(transfer_candidate_count=len(candidates),transfer_uniform_candidates=num_uniform,
                       transfer_behavior_candidates=len(candidates)-num_uniform,
                       transfer_proposal_seconds=perf_counter()-started)
    started = perf_counter()
    scores,novel = candidate_log_scores(classifier,candidates,thresholds.repeat_interleave(config.teacher_candidates))
    diagnostics['transfer_candidate_novel_fraction'] = novel.double().mean().item()
    panel = weighted_panel(config,fresh_x,candidates,scores,novel,resampling_rng,diagnostics)
    diagnostics['transfer_scoring_seconds'] = perf_counter()-started
    return panel
