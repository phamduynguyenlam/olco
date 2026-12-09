"""Empirical conditional teacher over previously evaluated elite solutions."""
from dataclasses import dataclass

import torch

from utils.loss import sampled_endpoint_nll
from .margin import signed_margin


REPLAY_FIELDS = ('replay_enabled','replay_pool_size','replay_buffer_size','replay_batch_size',
    'transfer_valid_anchors','transfer_valid_anchor_fraction','transfer_teacher_samples',
    'transfer_unique_endpoints','transfer_prior_ess','transfer_teacher_ess','transfer_teacher_max_weight',
    'transfer_teacher_entropy','transfer_fitness_gap_mean','transfer_selected_fitness_mean',
    'transfer_effective_coef','replay_sampling_seconds')


def elite_utility(fitness, mode):
    if mode=='raw':
        return fitness
    if mode=='elite-zscore':
        return (fitness-fitness.mean())/fitness.std(unbiased=False).clamp_min(1e-8)
    if fitness.numel()==1:
        return torch.zeros_like(fitness)
    ordered = fitness.sort().values
    first = torch.searchsorted(ordered,fitness)
    after = torch.searchsorted(ordered,fitness,right=True)
    return (first+after-1).to(fitness.dtype)/(fitness.numel()-1)-1


@dataclass
class ConditionalTransferContext:
    solutions: torch.Tensor
    anchor_rows: torch.Tensor
    columns: torch.Tensor
    anchor_latents: torch.Tensor
    chunk_size: int
    old_nll: float | None = None
    endpoint_latents: torch.Tensor | None = None

    @classmethod
    @torch.no_grad()
    def prepare(cls, rewards, latents, elites, config, generator, diagnostics, *,
                archive_solutions=None, margin_schedule=None):
        if not elites:
            if margin_schedule is not None:
                diagnostics.update(margin_schedule.advance(len(rewards)))
            return None
        fitness = torch.tensor([entry['fitness'] for entry in elites],dtype=torch.double)
        solutions = torch.stack([entry['solution'].detach() for entry in elites])
        utility = elite_utility(fitness,config.transfer_teacher_normalization)
        logits = (utility-utility.max())/config.replay_temperature
        if config.transfer_density_lambda:
            distances = torch.cdist(solutions.double(),archive_solutions.double(),p=0)
            logits -= config.transfer_density_lambda*torch.logsumexp(-distances/config.transfer_density_bandwidth,dim=1)
        diagnostics['transfer_prior_ess'] = logits.softmax(0).square().sum().reciprocal().item()
        reward = rewards.detach().double().cpu()
        if margin_schedule is None:
            margin = signed_margin(config,max(config.margin_floor,config.transfer_delta),0)
            diagnostics['transfer_margin'] = margin
            eligible = fitness[None,:]>reward[:,None]+margin
        else:
            gaps = fitness[None,:]-reward[:,None]
            diagnostics.update(margin_schedule.advance(len(reward),gaps,logits))
            margin = (signed_margin(config,max(config.margin_floor,margin_schedule.margin),
                                    margin_schedule.fe-len(reward)) if
                      config.transfer_margin_schedule=='retained-mass' else margin_schedule.margin)
            diagnostics['transfer_margin'] = margin
            eligible = gaps>margin
        eligible &= logits.isfinite()
        rows = eligible.any(1).nonzero(as_tuple=True)[0]
        if not len(rows):
            return None
        weights = logits.expand_as(eligible)[rows].masked_fill(~eligible[rows],-torch.inf).softmax(1)
        columns = torch.multinomial(weights,config.transfer_samples,replacement=True,generator=generator)
        device = rewards.device
        diagnostics.update(transfer_valid_anchors=len(rows),transfer_valid_anchor_fraction=len(rows)/len(rewards),
            transfer_teacher_samples=columns.numel(),transfer_unique_endpoints=len(columns.unique()),
            transfer_teacher_ess=weights.square().sum(1).reciprocal().mean().item(),
            transfer_teacher_max_weight=weights.max().item(),
            transfer_selected_fitness_mean=fitness[columns].mean().item(),
            transfer_teacher_entropy=torch.special.entr(weights).sum(1).mean().item(),
            transfer_fitness_gap_mean=((weights*fitness).sum(1)-reward[rows]).mean().item())
        return cls(solutions.to(device),rows.to(device),columns.to(device),
                   latents[rows.to(device)].detach(),config.likelihood_chunk_size)

    def loss(self, policy):
        columns = self.columns.flatten()
        if self.endpoint_latents is not None:
            picks = columns
            final_inverse = torch.arange(len(columns),device=columns.device)
            latents = self.endpoint_latents
        elif self.anchor_latents.shape[-1]==0:
            picks,inverse = columns.unique(return_inverse=True)
            final_inverse = inverse
            latents = self.anchor_latents[:1].expand(len(picks),-1)
        else:
            row_ids = torch.arange(len(self.anchor_rows),device=columns.device).repeat_interleave(self.columns.shape[1])
            pairs,final_inverse = torch.stack((row_ids,columns),dim=1).unique(dim=0,return_inverse=True)
            picks = pairs[:,1]
            latents = self.anchor_latents[pairs[:,0]]
        logs = torch.cat([policy.log_prob(x,z).double() for x,z in zip(
            self.solutions[picks].split(self.chunk_size),latents.split(self.chunk_size),strict=True)])
        return sampled_endpoint_nll(logs[final_inverse],dimension=self.solutions.shape[1])
