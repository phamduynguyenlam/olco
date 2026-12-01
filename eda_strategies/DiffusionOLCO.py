"""Online diffusion strategy with independent training-schedule RNG."""
import copy
from time import perf_counter

import torch

from .Abstract_EDA import Abstract_EDA
from utils.diffusion_estimators import diffusion_target_weights,path_ratio_loss,weighted_path_loss
from utils.estimators import clip_joint_grad_norm
from utils.olco_utils import make_policy
from utils.rewards import HistoricalFitness


class DiffusionOLCO(Abstract_EDA):
    def __init__(self,config,alphabet_size,device):
        self.config = config
        self.policy = make_policy(config,alphabet_size,device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        self.path_ratio = config.objective=='diffusion-path-ratio'
        self.processor = HistoricalFitness() if self.path_ratio else None
        self.generator_updates = 0
        self.latent_records = ()
        self._rollout = None
        self._trajectory_rng = torch.Generator(device='cpu').manual_seed(config.seed+2**32)

    def _sync(self):
        device = self.policy.token_embedding.weight.device
        if device.type=='cuda':
            torch.cuda.synchronize(device)

    def sample_solutions(self,batch_size=None):
        self._sync()
        start = perf_counter()
        # Dropout is zero. Preserve training mode so the snapshot can use the
        # same encoder path for scoring as the live network.
        behavior = copy.deepcopy(self.policy).requires_grad_(False) if self.path_ratio else None
        sampler = self.policy if behavior is None else behavior
        before = sampler.denoiser_forwards
        endpoint,reveal = sampler.sample(self.config.batch_size if batch_size is None else batch_size)
        with torch.no_grad():
            old_gen = behavior.path_token_log_prob(endpoint,reveal) if self.path_ratio else None
            active = self._active_steps(reveal)
        self._sync()
        generation = {
            'generation_seconds':perf_counter()-start,
            'generation_denoiser_forwards':sampler.denoiser_forwards-before,
            'generation_active_steps':active,
        }
        self._rollout = endpoint,reveal,behavior,old_gen,generation
        return endpoint

    def _active_steps(self,reveal):
        steps = torch.arange(1,self.config.diffusion_steps+1,device=reveal.device)
        # Count nonempty stages per trajectory and average across the population.
        return (reveal[:,:,None]==steps).any(dim=1).sum(dim=1).double().mean().item()

    def updateDistribution(self,endpoint,rewards):
        if self._rollout is None or endpoint is not self._rollout[0]:
            raise ValueError('Diffusion update requires the freshly sampled population')
        _,reveal,behavior,old_gen,generation = self._rollout
        self._rollout = None
        config = self.config
        self._sync()
        start = perf_counter()
        live_before = self.policy.denoiser_forwards
        old_before = behavior.denoiser_forwards if self.path_ratio else 0
        refresh = config.trajectory_training=='cross'
        if self.path_ratio:
            utility,stats = self.processor.utility(rewards,fixed_scale=config.utility_scale)
        else:
            weights = diffusion_target_weights(rewards,config.reward_temperature)
            stats = {'target_weight_ess':weights.square().sum().reciprocal().item()}
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        train_reveal,old_train = reveal,old_gen
        active_steps = 0.
        for epoch in range(config.ppo_epochs):
            if refresh and epoch%config.trajectory_refresh_every==0:
                train_reveal = self.policy.sample_training_path(endpoint,self._trajectory_rng)
                if self.path_ratio:
                    with torch.no_grad():
                        old_train = behavior.path_token_log_prob(endpoint,train_reveal)
            if epoch==0 or (refresh and epoch%config.trajectory_refresh_every==0):
                active = self._active_steps(train_reveal)
            active_steps += active
            self.optimizer.zero_grad(set_to_none=True)
            live = self.policy.path_token_log_prob(endpoint,train_reveal)
            result = (path_ratio_loss(live,old_gen,old_train,utility,config.ppo_kl_coef)
                      if self.path_ratio else weighted_path_loss(live,weights))
            result.loss.backward()
            norm = clip_joint_grad_norm(self.policy.parameters(),config.grad_clip)
            self.optimizer.step()
            self.generator_updates += 1
        with torch.no_grad():
            live,entropy = self.policy.score_path(endpoint,train_reveal,entropy=True)
            final = (path_ratio_loss(live,old_gen,old_train,utility,config.ppo_kl_coef)
                     if self.path_ratio else weighted_path_loss(live,weights))
        if self.path_ratio:
            self.processor.observe(rewards)
        update_forwards = self.policy.denoiser_forwards-live_before
        if self.path_ratio:
            update_forwards += behavior.denoiser_forwards-old_before
        return {
            'policy_loss':final.loss.item(), **final.diagnostics, **stats, **generation,
            'grad_norm':norm.item(), 'generator_updates':self.generator_updates,
            'population_unique_fraction':len(torch.unique(endpoint,dim=0))/len(endpoint),
            'token_entropy':entropy.item(), 'update_denoiser_forwards':update_forwards,
            'denoiser_forwards':generation['generation_denoiser_forwards']+update_forwards,
            'training_active_steps':active_steps/config.ppo_epochs,
            'update_seconds':perf_counter()-start,
        }

    def checkpoint_state(self):
        state = {'trajectory_rng':self._trajectory_rng.get_state()}
        if self.path_ratio:
            state['reward_history'] = self.processor.state_dict()
        return state
