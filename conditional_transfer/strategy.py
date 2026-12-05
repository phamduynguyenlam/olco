"""Same-generation conditional-transfer population strategy."""
from copy import deepcopy
from time import perf_counter

import torch

from utils.elite_replay import EliteReplayBuffer
from utils.olco_utils import make_policy
from .scale import RecentFitnessScale
from .trainer import train_same_generation
from conditional_transfer.teacher import TRANSFER_FIELDS, ConditionalTransferContext


REPLAY_METRICS = ('fresh_policy_loss','replay_enabled','replay_pool_size','replay_buffer_size',
                  'replay_batch_size','replay_nll_before','replay_nll_after','replay_loss_weighted','replay_seconds')


class ConditionalOLCO:
    def __init__(self, config, alphabet_size, device):
        self.config,self.device = config,device
        self.policy = make_policy(config,alphabet_size,device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        self.fitness_scale = RecentFitnessScale(config) if config.transfer_loss=='relative' else None
        self.replay_buffer = (EliteReplayBuffer(config.replay_pool_size,config.replay_capacity,config.replay_topk,
                                               selection=config.replay_selection,action_sizes=self.policy.action_sizes)
                              if config.replay_coef>0 else None)
        self.population = self.generator_updates = 0
        self._rollout = self._behavior = None

    def rng(self, stream):
        seed = (self.config.seed+104729*self.population+1000000007*stream)%(2**63-1)
        return torch.Generator().manual_seed(seed)

    def checkpoint_state(self):
        state = {'posterior_population':self.population}
        if self.replay_buffer is not None:
            state['replay_buffer'] = self.replay_buffer.state_dict()
        if self.fitness_scale is not None:
            state['recent_fitness_scale'] = self.fitness_scale.state_dict()
        return state

    def sample_solutions(self, batch_size=None):
        count = self.config.batch_size if batch_size is None else batch_size
        d = self.config.latent_dim
        latent = (torch.randn(count,d,generator=self.rng(25)).to(self.device) if d
                  else next(self.policy.parameters()).new_empty(count,0))
        self._behavior = deepcopy(self.policy).eval().requires_grad_(False)
        X = self._behavior.sample(latent)
        with torch.no_grad():
            old = self._behavior.action_logits(X,latent).log_softmax(-1)
        self._rollout = X,latent,old
        return X

    def updateDistribution(self, X, rewards):
        if self._rollout is None or X is not self._rollout[0]:
            raise ValueError('Update requires the freshly sampled population')
        _,latent,old = self._rollout
        config,buffer = self.config,self.replay_buffer
        started = perf_counter()
        scale,status = self.fitness_scale.observe(rewards) if self.fitness_scale is not None else (None,None)
        elites = buffer.select_elites() if buffer else ()
        diagnostics = dict.fromkeys(TRANSFER_FIELDS)
        transfer = (ConditionalTransferContext.prepare(X,rewards,elites,config,self.rng(24),
                                                       prior_diagnostics=diagnostics) if elites else None)
        if transfer is not None:
            transfer.bind_behavior(self._behavior,latent,scale)
        replay_seconds = perf_counter()-started
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        count,metrics = train_same_generation(self.policy,self.optimizer,X,rewards,latent,old,config,transfer)
        started = perf_counter()
        self.generator_updates += count
        diagnostics.update(transfer_valid_anchors=0,transfer_valid_anchor_fraction=0.,
            transfer_teacher_samples=0,transfer_effective_coef=0.,transfer_loss_weighted=0.,
            transfer_balance_seconds=0.,transfer_balance_status=('disabled' if buffer is None
                else 'no_eligible_anchors' if elites else 'empty_archive'),
            transfer_scale=scale,transfer_scale_status=status)
        if transfer is not None:
            diagnostics.update(transfer.diagnostics(self.policy,self._behavior))
        fresh_loss = metrics['policy_loss']
        weighted = diagnostics['transfer_loss_weighted']
        replay = dict(fresh_policy_loss=fresh_loss if config.fresh_ppo_coef else None,
            replay_enabled=transfer is not None,replay_pool_size=len(buffer) if buffer is not None else 0,
            replay_buffer_size=len(elites),replay_batch_size=diagnostics['transfer_teacher_samples'],
            replay_nll_before=diagnostics['transfer_nll_before'],replay_nll_after=diagnostics['transfer_nll_after'],
            replay_loss_weighted=weighted)
        if buffer is not None:
            buffer.add(X,rewards,latent,self.population)
        self.population += 1
        self._rollout = self._behavior = None
        return {**metrics,**replay,**diagnostics,
            'policy_loss':config.fresh_ppo_coef*fresh_loss+weighted,
            'replay_seconds':replay_seconds+perf_counter()-started,
            'generator_updates':self.generator_updates,'population_unique_fraction':len(X.unique(dim=0))/len(X),
            'posterior_mh_acceptance':None,'posterior_proposals':0,'posterior_refreshes':0}
