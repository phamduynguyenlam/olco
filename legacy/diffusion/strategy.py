"""Online diffusion strategy with independent training-schedule RNG."""
import copy
from time import perf_counter

import torch

from eda_strategies.Abstract_EDA import Abstract_EDA
from legacy.diffusion.estimators import diffusion_target_weights,weighted_path_loss
from legacy.latent.estimators import clip_joint_grad_norm
from utils.rewards import RewardProcessor
from utils.olco_utils import make_policy
from legacy.posterior_ppo import PosteriorChain,propose_reveals,train_posterior_ppo
from utils.elite_replay import EliteReplayBuffer
from legacy.replay import PREFERENCE_REPLAY_FIELDS,REPLAY_FIELDS,PreferenceReplay,ReplayContext


class DiffusionOLCO(Abstract_EDA):
    def __init__(self,config,alphabet_size,device):
        self.config = config
        self.policy = make_policy(config,alphabet_size,device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        self.generator_updates = 0
        self.population = 0
        self.latent_records = ()
        self._rollout = None
        self._trajectory_rng = torch.Generator(device='cpu').manual_seed(config.seed+2**32)
        self.replay_buffer = (EliteReplayBuffer(config.replay_pool_size,config.replay_capacity,config.replay_topk,
                                               selection=config.replay_selection)
                              if config.uses_replay and config.replay_coef>0 else None)

    def _replay_rng(self,stream):
        seed = (self.config.seed+104729*self.population+1000000007*stream)%(2**63-1)
        return torch.Generator(device='cpu').manual_seed(seed)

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
        behavior = copy.deepcopy(self.policy).requires_grad_(False) if posterior else None
        sampler = self.policy if behavior is None else behavior
        before = sampler.denoiser_forwards
        endpoint,reveal = sampler.sample(self.config.batch_size if batch_size is None else batch_size)
        with torch.no_grad():
            old_gen = behavior.path_action_log_probs(endpoint,reveal) if posterior else None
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
        buffer = self.replay_buffer
        use_preference = config.replay_variant=='preference-transfer'
        preference = replay = auxiliary = None
        replay_seconds = 0.
        if config.uses_replay:
            replay_metrics = dict.fromkeys(PREFERENCE_REPLAY_FIELDS if use_preference else REPLAY_FIELDS)
            replay_metrics.update(replay_enabled=False,replay_pool_size=0,replay_buffer_size=0,
                                  replay_batch_size=0,replay_loss_weighted=0.)
            if use_preference:
                replay_metrics['replay_valid_pairs'] = 0
        if buffer:
            replay_start = perf_counter()
            elites = buffer.select_elites()
            replay_metrics.update(replay_pool_size=len(buffer),replay_buffer_size=len(elites))
            if use_preference:
                preference = PreferenceReplay.prepare(endpoint,rewards,elites,config.replay_temperature,
                                                       self._replay_rng(21))
                if preference is not None:
                    count = len(preference.rows)
                    replay_metrics.update(replay_enabled=True,replay_batch_size=count,replay_valid_pairs=count)
            else:
                replay_x,replay_rewards,ess = buffer.sample(config.replay_batch_size,config.replay_temperature,
                                                            self._replay_rng(21))
                bank = torch.randint(1,config.diffusion_steps+1,(config.replay_latent_candidates,config.n),
                                     generator=self._replay_rng(22))
                replay = ReplayContext.prepare(behavior,replay_x,replay_rewards,config,candidate_bank=bank)
                assignment_rng = self._replay_rng(23)
                replay_metrics.update(replay_enabled=True,replay_batch_size=len(replay_x),
                                      replay_sampling_ess=ess,replay_nll_before=replay.nll_before)
            self._sync()
            replay_seconds += perf_counter()-replay_start

            def auxiliary(epoch):
                nonlocal replay_seconds
                self._sync()
                started = perf_counter()
                if preference is not None:
                    if epoch%config.posterior_refresh_every==0:
                        preference.refresh(behavior,chain.context)
                    loss = preference.loss(self.policy)
                else:
                    loss = replay.loss(self.policy,assignment_rng)
                self._sync()
                replay_seconds += perf_counter()-started
                return config.replay_coef*loss
            if replay is None and preference is None:
                auxiliary = None

        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        metrics = train_posterior_ppo(self.policy,self.optimizer,endpoint,rewards,chain,
            lambda schedule:self.policy.path_action_log_probs(endpoint,schedule),config,auxiliary_loss_fn=auxiliary,
            old_generation_log_probs=old_logs.detach().clone())
        if config.uses_replay:
            if buffer is not None:
                self._sync()
                replay_start = perf_counter()
                if replay is not None:
                    replay_metrics.update(replay.diagnostics(self.policy))
                    replay_metrics['replay_loss_weighted'] = config.replay_coef*replay_metrics['replay_nll_after']
                elif preference is not None:
                    replay_metrics.update(preference.diagnostics(self.policy))
                    replay_metrics['replay_loss_weighted'] = config.replay_coef*replay_metrics['replay_preference_loss_after']
                buffer.add(endpoint,rewards,reveal,self.population)
                self._sync()
                replay_seconds += perf_counter()-replay_start
            replay_metrics.update(fresh_policy_loss=metrics['policy_loss'],replay_seconds=replay_seconds)
            metrics['policy_loss'] += replay_metrics['replay_loss_weighted']
            metrics.update(replay_metrics)
        self.population += 1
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
        refresh = config.resolved_trajectory_training=='cross'
        utility = RewardProcessor(reward='rank').advantages(rewards) if config.resolved_reward=='rank' else rewards
        weights = diffusion_target_weights(utility,config.reward_temperature)
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        train_reveal = reveal
        active_steps = 0.
        for epoch in range(config.ppo_epochs):
            if refresh and epoch%config.trajectory_refresh_every==0:
                train_reveal = self.policy.sample_training_path(endpoint,self._trajectory_rng)
            if epoch==0 or (refresh and epoch%config.trajectory_refresh_every==0):
                active = self._active_steps(train_reveal)
            active_steps += active
            self.optimizer.zero_grad(set_to_none=True)
            live = self.policy.path_token_log_prob(endpoint,train_reveal)
            result = weighted_path_loss(live,weights)
            result.loss.backward()
            norm = clip_joint_grad_norm(self.policy.parameters(),config.grad_clip)
            self.optimizer.step()
            self.generator_updates += 1
        with torch.no_grad():
            live,entropy = self.policy.score_path(endpoint,train_reveal,entropy=True)
            final = weighted_path_loss(live,weights)
        update_forwards = self.policy.denoiser_forwards-live_before
        return {
            'policy_loss':final.loss.item(), **final.diagnostics, **generation,
            'target_weight_ess':weights.square().sum().reciprocal().item(),
            'grad_norm':norm.item(), 'generator_updates':self.generator_updates,
            'population_unique_fraction':len(torch.unique(endpoint,dim=0))/len(endpoint),
            'token_entropy':entropy.item(), 'update_denoiser_forwards':update_forwards,
            'denoiser_forwards':generation['generation_denoiser_forwards']+update_forwards,
            'training_active_steps':active_steps/config.ppo_epochs,
            'update_seconds':perf_counter()-start,
        }

    def checkpoint_state(self):
        state = {'trajectory_rng':self._trajectory_rng.get_state()}
        if self.replay_buffer is not None:
            state.update(replay_buffer=self.replay_buffer.state_dict(),posterior_population=self.population)
        return state
