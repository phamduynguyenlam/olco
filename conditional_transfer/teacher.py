"""Past-elite teacher conditioned on strict improvement over each fresh anchor."""
import math
from time import perf_counter

import torch

from utils.loss import conditional_transfer_loss, relative_transfer_loss


TRANSFER_FIELDS = (
    'transfer_valid_anchors','transfer_teacher_samples','transfer_prior_ess','transfer_teacher_ess',
    'transfer_teacher_entropy','transfer_fitness_gap_mean','transfer_nll_before',
    'transfer_nll_after','transfer_actor_grad_norm','transfer_grad_norm','transfer_grad_cosine',
    'transfer_effective_coef','transfer_initial_weighted_grad_ratio','transfer_loss_weighted',
    'transfer_balance_seconds','transfer_balance_status','transfer_valid_anchor_fraction',
    'transfer_loss_before','transfer_loss_after','transfer_scale','transfer_scale_status',
    'relative_loss_before','relative_loss_after','relative_d_before','relative_d_after',
    'relative_residual_mse_before','relative_residual_mse_after',
    'relative_target_mean','relative_target_q10','relative_target_q50','relative_target_q90',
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
    def __init__(self, config, anchor_rows, solutions, weights, eligible, row_ids, columns,
                 fitness_gap, anchors, gaps, batch_size):
        self.config = config
        self.anchor_rows, self.solutions, self.weights = anchor_rows, solutions, weights
        self.eligible = eligible
        self.row_ids, self.columns = row_ids, columns
        self.anchor_latents = None
        self.anchors, self.gaps = anchors, gaps
        self.old_scores = None
        self.target = None
        self.bound = False
        self.metrics = {
            'transfer_valid_anchors':len(anchor_rows),'transfer_teacher_samples':columns.numel(),
            'transfer_valid_anchor_fraction':len(anchor_rows)/batch_size,
            'transfer_teacher_ess':weights.square().sum(-1).reciprocal().mean().item(),
            'transfer_teacher_entropy':torch.special.entr(weights).sum(-1).mean().item(),
            'transfer_fitness_gap_mean':fitness_gap,
            'transfer_effective_coef':config.replay_coef,
            'transfer_balance_seconds':0.,'transfer_balance_status':'fixed',
        }

    @classmethod
    @torch.no_grad()
    def prepare(cls, fresh_x, fresh_rewards, elites, config, generator, *, prior_diagnostics=None,
                archive_solutions=None, margin_schedule=None, exact=False):
        """Build a frozen teacher panel and report prior ESS even without eligible anchors."""
        if not elites:
            return None
        fitness = torch.tensor([entry['fitness'] for entry in elites],dtype=torch.double)
        teacher_fitness = fitness
        if config.transfer_teacher_normalization=='elite-zscore':
            teacher_fitness = (fitness-fitness.mean())/fitness.std(unbiased=False).clamp_min(1e-8)
        elif config.transfer_teacher_normalization=='rank':
            if fitness.numel()==1:
                teacher_fitness = torch.zeros_like(fitness)
            else:
                sorted_fitness = fitness.sort().values
                first_rank = torch.searchsorted(sorted_fitness,fitness)
                past_last_rank = torch.searchsorted(sorted_fitness,fitness,right=True)
                average_rank = (first_rank+past_last_rank-1).to(fitness.dtype)/2
                teacher_fitness = 2*average_rank/(fitness.numel()-1)-1
        logits = (teacher_fitness-teacher_fitness.max())/config.replay_temperature
        solutions = None
        if config.transfer_density_lambda>0:
            if archive_solutions is None or not len(archive_solutions):
                raise ValueError('Inverse-density weighting requires the evaluated candidate pool')
            solutions = torch.stack([entry['solution'].detach() for entry in elites])
            distances = torch.cdist(solutions.double(),archive_solutions.double(),p=0)
            log_density = torch.logsumexp(-distances/config.transfer_density_bandwidth,dim=1)
            logits = logits-config.transfer_density_lambda*log_density
        if prior_diagnostics is not None:
            prior_diagnostics['transfer_prior_ess'] = logits.softmax(0).square().sum().reciprocal().item()
        rewards = fresh_rewards.detach().to(device='cpu',dtype=torch.double)
        gaps = fitness[None,:]-rewards[:,None]
        if margin_schedule is None:
            eligible = fitness[None,:] > rewards[:,None]+config.transfer_delta
        else:
            margin_metrics = margin_schedule.advance(len(fresh_x),gaps,logits)
            if prior_diagnostics is not None:
                prior_diagnostics.update(margin_metrics)
            eligible = (gaps>margin_schedule.margin)&logits.isfinite()
        rows = eligible.any(-1).nonzero(as_tuple=True)[0]
        if not len(rows):
            return None
        eligible = eligible[rows]
        weights = logits.expand_as(eligible).masked_fill(~eligible,-torch.inf).softmax(-1)
        gap = ((weights*fitness).sum(-1)-rewards[rows]).mean().item()
        if solutions is None:
            solutions = torch.stack([entry['solution'].detach() for entry in elites])
        if config.transfer_samples and not exact:
            columns = torch.multinomial(weights,config.transfer_samples,replacement=True,generator=generator)
            row_ids = torch.arange(len(rows))[:,None].expand_as(columns)
        else:
            row_ids,columns = eligible.nonzero(as_tuple=True)
        if margin_schedule is not None and prior_diagnostics is not None:
            prior_diagnostics['transfer_unique_endpoints'] = columns.unique().numel()
        device = fresh_x.device
        gaps = gaps[rows]
        if config.transfer_samples and not exact:
            gaps = gaps.gather(1,columns)
        return cls(config,rows.to(device),solutions.to(device),weights.to(device),eligible.to(device),
                   row_ids.to(device),columns.to(device),gap,fresh_x[rows.to(device)].detach(),
                   gaps.to(device),len(fresh_x))

    @property
    def coefficient(self):
        return self.metrics['transfer_effective_coef']

    def refresh_context(self, train_latents):
        if self.bound:
            raise ValueError('Conditional-transfer context is already frozen')
        self.anchor_latents = train_latents[self.anchor_rows].detach()

    @torch.no_grad()
    def bind_behavior(self, behavior, generation_latents, scale=None):
        self.refresh_context(generation_latents)
        self.bound = True
        if self.config.transfer_loss=='relative':
            self.target = self.gaps*(self.config.transfer_eta/scale)
        self.old_scores = tuple(value.detach() if value is not None else None
                                for value in self._scores(behavior))

    def _joint(self, policy, X, Z):
        chunk_size = self.config.likelihood_chunk_size
        return torch.cat([policy.log_prob(xs,zs).double()
                          for xs,zs in zip(X.split(chunk_size),Z.split(chunk_size),strict=True)])

    def _scores(self, policy):
        row_ids = self.row_ids.flatten()
        columns = self.columns.flatten()
        pairs, inverse = torch.stack((row_ids,columns),dim=1).unique(dim=0,return_inverse=True)
        if self.anchor_latents.shape[-1]==0:
            picks, inverse_columns = pairs[:,1].unique(return_inverse=True)
            joint = self._joint(policy,self.solutions[picks],self.anchor_latents[:1].expand(len(picks),-1))
            joint = joint[inverse_columns][inverse]
        else:
            joint = self._joint(policy,self.solutions[pairs[:,1]],self.anchor_latents[pairs[:,0]])[inverse]
        if self.config.transfer_samples:
            joint = joint.reshape(self.columns.shape)
        else:
            joint = joint.new_zeros(self.weights.shape).masked_scatter(self.eligible,joint)
        anchor = self._joint(policy,self.anchors,self.anchor_latents) if self.config.transfer_loss=='relative' else None
        return joint,anchor

    def _objective(self, joint, anchor):
        weights = None if self.config.transfer_samples else self.weights
        if self.config.transfer_loss=='nll':
            loss = conditional_transfer_loss(joint,dimension=self.config.n,weights=weights)
            return loss,{}
        if self.old_scores is None:
            raise ValueError('Relative transfer requires a frozen behavior reference')
        return relative_transfer_loss(joint,anchor,*self.old_scores,self.target,weights=weights)

    def loss(self, policy):
        return self._objective(*self._scores(policy))[0]

    def balance(self, actor, transfer, policy):
        self.metrics.update(calibrate_transfer(actor,transfer,policy.parameters(),
                            self.config.replay_coef,self.config.transfer_grad_ratio))

    @torch.no_grad()
    def diagnostics(self, policy, behavior):
        before,first = self._objective(*(self.old_scores or self._scores(behavior)))
        after,last = self._objective(*self._scores(policy))
        values = {**self.metrics,'transfer_loss_before':before.item(),'transfer_loss_after':after.item(),
                  'transfer_loss_weighted':self.coefficient*after.item()}
        if self.config.transfer_loss=='relative':
            target = self.target if self.config.transfer_samples else self.target[self.eligible]
            q10,q50,q90 = target.quantile(target.new_tensor([.1,.5,.9])).tolist()
            values.update(relative_loss_before=before.item(),relative_loss_after=after.item(),
                relative_d_before=first['score'].item(),relative_d_after=last['score'].item(),
                relative_residual_mse_before=first['mse'].item(),relative_residual_mse_after=last['mse'].item(),
                relative_target_mean=last['target'].item(),relative_target_q10=q10,
                relative_target_q50=q50,relative_target_q90=q90)
        else:
            values.update(transfer_nll_before=before.item(),transfer_nll_after=after.item())
        return values
