"""Frozen-context likelihood and preference replay for posterior PPO."""
from dataclasses import dataclass,field

import torch
from .loss import preference_transfer_loss

from .soft_coupling import sinkhorn


REPLAY_SETTINGS = ('replay_pool_size','replay_capacity','replay_topk','replay_batch_size',
                   'replay_latent_candidates','replay_temperature','replay_coef',
                   'replay_variant','replay_ot_eps','replay_ot_iters')
REPLAY_OT_TOL = 1e-5
REPLAY_FIELDS = ('fresh_policy_loss','replay_enabled','replay_pool_size','replay_buffer_size',
                 'replay_batch_size','replay_fitness_mean','replay_fitness_best','replay_sampling_ess',
                 'replay_latent_ess','replay_nll_before','replay_nll_after','replay_loss_weighted','replay_seconds',
                 'replay_ot_marginal_error','replay_ot_iterations','replay_assignment_entropy',
                 'replay_latent_logp_std','replay_valid_pairs','replay_fitness_gap_mean',
                 'replay_preference_margin_before','replay_preference_margin_after',
                 'replay_preference_loss_after')
PREFERENCE_REPLAY_FIELDS = tuple(
    key for key in REPLAY_FIELDS if key not in (
        'replay_sampling_ess','replay_latent_ess','replay_nll_before','replay_nll_after',
        'replay_ot_marginal_error','replay_ot_iterations','replay_assignment_entropy','replay_latent_logp_std',
    )
)


def joint_log_prob_matrix(policy, solutions, bank):
    """Score each endpoint/latent pair using float64 joint log probabilities."""
    count = len(bank)
    scores = []
    for start in range(0,len(solutions)*count,policy.likelihood_chunk_size):
        stop = min(start+policy.likelihood_chunk_size,len(solutions)*count)
        pairs = torch.arange(start,stop,device=bank.device)
        scores.append(policy.log_prob(solutions[pairs//count],bank[pairs%count]))
    return torch.cat(scores).reshape(len(solutions),count)


@dataclass
class ReplayContext:
    solutions: torch.Tensor
    rewards: torch.Tensor
    bank: torch.Tensor
    assignment: torch.Tensor | None
    nll_before: float
    ot_metrics: dict = field(default_factory=dict)

    @classmethod
    @torch.no_grad()
    def prepare(cls, behavior, replay_x, replay_rewards, config, generator=None, *,
                generation_latents=None, candidate_bank=None):
        parameter = next(behavior.parameters())
        replay_x = replay_x.detach().to(parameter.device)
        rewards = replay_rewards.detach().double().cpu()
        if generation_latents is not None:
            contexts = generation_latents.detach().to(parameter)
            nll = -behavior.log_prob(replay_x,contexts).mean()/behavior.dimension
            return cls(replay_x,rewards,contexts,None,nll.item())
        if candidate_bank is not None:
            bank = candidate_bank.detach().to(parameter.device)
        elif config.latent_off:
            bank = parameter.new_zeros(1,config.latent_dim)
        else:
            bank = torch.randn(config.replay_latent_candidates,config.latent_dim,
                               generator=generator,device=generator.device,dtype=parameter.dtype).to(parameter.device)
        scores = joint_log_prob_matrix(behavior,replay_x,bank)
        ot_metrics = {}
        if config.replay_variant=='balanced':
            # Small CPU solve avoids a device synchronization on every Sinkhorn iteration.
            plan,error,iters = sinkhorn(-scores.cpu(),config.replay_ot_eps,config.replay_ot_iters,REPLAY_OT_TOL)
            if error>REPLAY_OT_TOL:
                raise RuntimeError(f'Replay Sinkhorn marginal error {error:.6g} exceeds {REPLAY_OT_TOL:g} '
                                   f'after {iters} iterations (epsilon={config.replay_ot_eps:g})')
            assignment = (len(replay_x)*plan).to(scores.device)
            ot_metrics = {
                'replay_ot_marginal_error':error,
                'replay_ot_iterations':iters,
                'replay_assignment_entropy':-torch.special.xlogy(assignment,assignment).sum(1).mean().item(),
                'replay_latent_logp_std':scores.std(dim=1,unbiased=False).mean().item(),
            }
        else:
            assignment = scores.softmax(dim=1)
        nll = -(assignment*scores).sum(dim=1).mean()/behavior.dimension
        return cls(replay_x,rewards,bank,assignment.cpu(),nll.item(),ot_metrics)

    def loss(self, policy, generator):
        if self.assignment is None:
            train_z = self.bank
        elif len(self.bank)==1:
            train_z = self.bank.expand(len(self.solutions),-1)
        else:
            columns = torch.multinomial(self.assignment,1,replacement=True,generator=generator).squeeze(1)
            train_z = self.bank[columns.to(self.bank.device)]
        return -policy.log_prob(self.solutions,train_z).mean()/policy.dimension

    @torch.no_grad()
    def diagnostics(self, policy):
        if self.assignment is None:
            nll = self.loss(policy,None)
            latent_ess = 1.
        else:
            scores = joint_log_prob_matrix(policy,self.solutions,self.bank)
            nll = -(self.assignment.to(scores.device)*scores).sum(dim=1).mean()/policy.dimension
            latent_ess = self.assignment.square().sum(dim=1).reciprocal().mean().item()
        return {**self.ot_metrics,'replay_nll_after':nll.item(),
                'replay_latent_ess':latent_ess,
                'replay_fitness_mean':self.rewards.mean().item(),
                'replay_fitness_best':self.rewards.max().item()}


@dataclass
class PreferenceReplay:
    rows: torch.Tensor
    winners: torch.Tensor
    losers: torch.Tensor
    winner_rewards: torch.Tensor
    fitness_gap: torch.Tensor
    latent: torch.Tensor | None = None
    old_log_probs: tuple[torch.Tensor,torch.Tensor] | None = None

    @classmethod
    def prepare(cls, solutions, rewards, elites, temperature, generator):
        fitness = torch.tensor([entry['fitness'] for entry in elites],dtype=torch.double)
        rewards = rewards.detach().double().cpu()
        eligible = fitness[None,:]>rewards[:,None]
        rows = eligible.any(1).nonzero(as_tuple=True)[0]
        if not rows.numel():
            return None
        logits = ((fitness-fitness.max())/temperature).expand(len(rows),-1)
        probabilities = logits.masked_fill(~eligible[rows],-torch.inf).softmax(1)
        indices = torch.multinomial(probabilities,1,generator=generator).squeeze(1)
        winners = torch.stack([elites[index]['solution'] for index in indices.tolist()]).to(solutions.device)
        device_rows = rows.to(solutions.device)
        return cls(device_rows,winners,solutions[device_rows],fitness[indices],fitness[indices]-rewards[rows])

    def joint_log_probs(self, policy):
        pair = torch.cat((self.winners,self.losers))
        contexts = torch.cat((self.latent,self.latent))
        return policy.log_prob(pair,contexts).chunk(2)

    @torch.no_grad()
    def refresh(self, behavior, context):
        self.latent = context[self.rows]
        self.old_log_probs = self.joint_log_probs(behavior)

    def _loss(self, policy):
        return preference_transfer_loss(*self.joint_log_probs(policy),*self.old_log_probs,
                                        dimension=policy.dimension)

    def loss(self, policy):
        return self._loss(policy)[0]

    @torch.no_grad()
    def diagnostics(self, policy):
        loss,info = self._loss(policy)
        return {
            'replay_fitness_mean':self.winner_rewards.mean().item(),
            'replay_fitness_best':self.winner_rewards.max().item(),
            'replay_fitness_gap_mean':self.fitness_gap.mean().item(),
            # Compare initial snapshot and final live policy at the same final latents.
            'replay_preference_margin_before':0.,
            'replay_preference_margin_after':info['preference_margin'].item(),
            'replay_preference_loss_after':loss.item(),
        }
