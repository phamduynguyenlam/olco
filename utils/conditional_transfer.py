"""Past-elite teacher conditioned on strict improvement over each fresh anchor."""
import math
from time import perf_counter

import torch

from .loss import conditional_transfer_loss


TRANSFER_FIELDS = (
    'transfer_valid_anchors','transfer_teacher_samples','transfer_teacher_ess',
    'transfer_teacher_entropy','transfer_fitness_gap_mean','transfer_nll_before',
    'transfer_nll_after','transfer_actor_grad_norm','transfer_grad_norm','transfer_grad_cosine',
    'transfer_effective_coef','transfer_initial_weighted_grad_ratio','transfer_loss_weighted',
    'transfer_balance_seconds','transfer_balance_status',
)


def calibrate_transfer(actor, transfer, parameters, cap, target_ratio):
    """Measure actor and transfer gradients without writing to parameter .grad."""
    if actor.is_cuda:
        torch.cuda.synchronize(actor.device)
    start = perf_counter()
    params = tuple(p for p in parameters if p.requires_grad)
    gp = torch.autograd.grad(actor,params,retain_graph=True,allow_unused=True)
    gt = torch.autograd.grad(transfer,params,retain_graph=True,allow_unused=True)
    actor_sq, transfer_sq, dot = actor.new_zeros(3,dtype=torch.double).unbind()
    for p_grad,t_grad in zip(gp,gt,strict=True):
        if p_grad is not None:
            p_grad = p_grad.double()
            actor_sq = actor_sq + p_grad.square().sum()
        if t_grad is not None:
            t_grad = t_grad.double()
            transfer_sq = transfer_sq + t_grad.square().sum()
        if p_grad is not None and t_grad is not None:
            dot = dot + (p_grad*t_grad).sum()
    p_norm,t_norm,inner = torch.stack((actor_sq.sqrt(),transfer_sq.sqrt(),dot)).tolist()
    if not all(map(math.isfinite,(p_norm,t_norm,inner))):
        raise FloatingPointError('Nonfinite gradients in conditional-transfer calibration')
    coef, ratio, cosine = 0., 0. if p_norm else None, None
    if p_norm==0 or t_norm==0:
        status = ('zero_actor_and_transfer_grad' if p_norm==t_norm
                  else 'zero_actor_grad' if p_norm==0 else 'zero_transfer_grad')
    else:
        adaptive = target_ratio*p_norm/(t_norm+1e-12)
        coef = min(cap,adaptive)
        ratio = coef*t_norm/p_norm
        cosine = max(-1.,min(1.,inner/p_norm/t_norm))
        status = 'capped' if cap<adaptive else 'balanced'
    return {
        'transfer_effective_coef':coef,'transfer_balance_status':status,
        'transfer_actor_grad_norm':p_norm,'transfer_grad_norm':t_norm,'transfer_grad_cosine':cosine,
        'transfer_initial_weighted_grad_ratio':ratio,'transfer_balance_seconds':perf_counter()-start,
    }


class ConditionalTransferContext:
    def __init__(self, config, anchor_rows, solutions, weights, eligible, row_ids, columns, fitness_gap):
        self.config = config
        self.anchor_rows, self.solutions, self.weights = anchor_rows, solutions, weights
        self.eligible = eligible
        self.row_ids, self.columns = row_ids, columns
        self.anchor_latents = None
        self.metrics = {
            'transfer_valid_anchors':len(anchor_rows),'transfer_teacher_samples':columns.numel(),
            'transfer_teacher_ess':weights.square().sum(-1).reciprocal().mean().item(),
            'transfer_teacher_entropy':torch.special.entr(weights).sum(-1).mean().item(),
            'transfer_fitness_gap_mean':fitness_gap,
            'transfer_effective_coef':config.replay_coef,
            'transfer_balance_seconds':0.,'transfer_balance_status':'fixed',
        }

    @classmethod
    @torch.no_grad()
    def prepare(cls, fresh_x, fresh_rewards, elites, config, generator):
        if not elites:
            return None
        fitness = torch.tensor([entry['fitness'] for entry in elites],dtype=torch.double)
        rewards = fresh_rewards.detach().to(device='cpu',dtype=torch.double)
        eligible = fitness[None,:] > rewards[:,None]+config.transfer_delta
        rows = eligible.any(-1).nonzero(as_tuple=True)[0]
        if not len(rows):
            return None
        eligible = eligible[rows]
        logits = (fitness-fitness.max())/config.replay_temperature
        weights = logits.expand_as(eligible).masked_fill(~eligible,-torch.inf).softmax(-1)
        gap = ((weights*fitness).sum(-1)-rewards[rows]).mean().item()
        solutions = torch.stack([entry['solution'].detach() for entry in elites])
        if config.transfer_samples:
            columns = torch.multinomial(weights,config.transfer_samples,replacement=True,generator=generator)
            row_ids = torch.arange(len(rows))[:,None].expand_as(columns)
        else:
            row_ids,columns = eligible.nonzero(as_tuple=True)
        device = fresh_x.device
        return cls(config,rows.to(device),solutions.to(device),weights.to(device),eligible.to(device),
                   row_ids.to(device),columns.to(device),gap)

    @property
    def coefficient(self):
        return self.metrics['transfer_effective_coef']

    def refresh_context(self, train_latents):
        self.anchor_latents = train_latents[self.anchor_rows].detach()

    def loss(self, policy):
        chunk_size = self.config.likelihood_chunk_size
        row_ids = self.row_ids.flatten()
        columns = self.columns.flatten()
        chunks = []
        for start in range(0,columns.numel(),chunk_size):
            chunk = slice(start,start+chunk_size)
            chunks.append(policy.log_prob(self.solutions[columns[chunk]],self.anchor_latents[row_ids[chunk]]))
        joint = torch.cat(chunks)
        weights = None
        if self.config.transfer_samples:
            joint = joint.reshape(self.columns.shape)
        else:
            weights = self.weights
            joint = joint.new_zeros(weights.shape).masked_scatter(self.eligible,joint)
        return conditional_transfer_loss(joint,dimension=self.config.n,weights=weights)

    def balance(self, actor, transfer, policy):
        self.metrics.update(calibrate_transfer(actor,transfer,policy.parameters(),
                            self.config.replay_coef,self.config.transfer_grad_ratio))

    @torch.no_grad()
    def diagnostics(self, policy, behavior):
        nll_before,nll_after = self.loss(behavior).item(),self.loss(policy).item()
        return {**self.metrics,'transfer_nll_before':nll_before,'transfer_nll_after':nll_after,
                'transfer_loss_weighted':self.coefficient*nll_after}
