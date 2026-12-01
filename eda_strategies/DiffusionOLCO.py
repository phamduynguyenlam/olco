"""Online diffusion strategy with independent training-schedule RNG."""
import copy
from time import perf_counter

import torch

from .Abstract_EDA import Abstract_EDA
from utils.diffusion_estimators import diffusion_target_weights,path_ratio_loss,weighted_path_loss
from utils.estimators import clip_joint_grad_norm
from utils.olco_utils import make_policy
from utils.rewards import HistoricalFitness
from utils.posterior_ppo import PosteriorChain,propose_reveals,train_posterior_ppo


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
        posterior = self.config.uses_posterior_ppo
        behavior = copy.deepcopy(self.policy).requires_grad_(False) if self.path_ratio or posterior else None
        sampler = self.policy if behavior is None else behavior
        before = sampler.denoiser_forwards
        endpoint,reveal = sampler.sample(self.config.batch_size if batch_size is None else batch_size)
        with torch.no_grad():
            if posterior:
                old_gen = behavior.path_action_log_probs(endpoint,reveal)
            else:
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

    def _update_posterior(self,endpoint,rewards,reveal,behavior,old_logs,generation):
        config = self.config
        self._sync()
        start = perf_counter()
        live_before,old_before = self.policy.denoiser_forwards,behavior.denoiser_forwards
        chain = PosteriorChain(endpoint,reveal,old_logs,
            lambda schedule:behavior.path_action_log_probs(endpoint,schedule),
            lambda schedule,generator:propose_reveals(schedule,generator,config.diffusion_steps,
                                                       config.posterior_reveal_block),
            self._trajectory_rng)
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        metrics = train_posterior_ppo(self.policy,self.optimizer,endpoint,rewards,chain,
            lambda schedule:self.policy.path_action_log_probs(endpoint,schedule),config)
        self.generator_updates += config.ppo_epochs
        update_forwards = self.policy.denoiser_forwards-live_before + behavior.denoiser_forwards-old_before
        changed = (chain.context!=reveal).float().mean().item()
        active = self._active_steps(chain.context)
        unique = len(torch.unique(endpoint,dim=0))/len(endpoint)
        return {
            **metrics, **generation, 'generator_updates':self.generator_updates,
            'population_unique_fraction':unique, 'token_entropy':metrics['ppo_entropy'],
            'posterior_reveal_changed_fraction':changed,
            'update_denoiser_forwards':update_forwards,
            'denoiser_forwards':generation['generation_denoiser_forwards']+update_forwards,
            'training_active_steps':active, 'update_seconds':perf_counter()-start,
        }

    def updateDistribution(self,endpoint,rewards):
        if self._rollout is None or endpoint is not self._rollout[0]:
            raise ValueError('Diffusion update requires the freshly sampled population')
        _,reveal,behavior,old_gen,generation = self._rollout
        self._rollout = None
        config = self.config
        if config.uses_posterior_ppo:
            return self._update_posterior(endpoint,rewards,reveal,behavior,old_gen,generation)
        self._sync()
        start = perf_counter()
        live_before = self.policy.denoiser_forwards
        old_before = behavior.denoiser_forwards if self.path_ratio else 0
        refresh = config.resolved_trajectory_training=='cross'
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
