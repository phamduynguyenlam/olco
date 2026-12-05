"""Continuous latent pilot: fixed Gaussian generation, population-dependent training banks."""
import copy
import hashlib
import math
from time import perf_counter
import torch
from .Abstract_EDA import Abstract_EDA
from utils.olco_utils import make_policy
from utils.rewards import HistoricalFitness,RewardProcessor
from utils.estimators import ContinuousJointRatioEstimator,ContinuousRLEDAEstimator,clip_joint_grad_norm
from utils.continuous_pairing import hungarian_assignment,hungarian_cost_assignment,pairing_diagnostics
from utils.continuous_alignment import reference_gradient,alignment_matrix
from utils.continuous_lookahead import select_assignment,LOOKAHEAD_FIELDS
from utils.soft_coupling import sinkhorn,normalize_plan,SOFT_FIELDS
from utils.latent_specialization import specialization_bonus
from utils.posterior_ppo import PosteriorChain,propose_pcn,train_posterior_ppo
from utils.elite_replay import EliteReplayBuffer
from utils.replay_weighted_likelihood import REPLAY_FIELDS,PreferenceReplay,ReplayContext
from utils.conditional_transfer import TRANSFER_FIELDS,ConditionalTransferContext


def select_latents(ell, batch_size, mode):
    if ell.ndim != 2 or ell.shape[0] != batch_size or ell.shape[1] < batch_size or batch_size < 1:
        raise ValueError('Latent score matrix must have B rows and M >= B columns')
    if not torch.isfinite(ell).all():
        raise FloatingPointError('Nonfinite latent log likelihoods')
    ref = torch.logsumexp(ell.double(),dim=1,keepdim=True)-math.log(ell.shape[1])
    scores = (ell.double()-ref).amax(0)
    selected = (scores.argsort(stable=True)[:batch_size] if mode=='low-pop-likelihood'
                else torch.arange(batch_size,device=ell.device))
    return selected,scores


class ContinuousOLCO(Abstract_EDA):
    def __init__(self, config, alphabet_size, device):
        self.config,self.device = config,device
        self.policy = make_policy(config,alphabet_size,device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        if config.objective=='joint-ratio':
            self.processor = (HistoricalFitness() if config.resolved_reward=='raw'
                              else RewardProcessor(reward='rank'))
            self.estimator = ContinuousJointRatioEstimator()
        else:
            self.processor = RewardProcessor(reward=config.resolved_reward)
            self.estimator = ContinuousRLEDAEstimator()
        self.generator_updates = self.population = 0
        self._rollout = self._behavior = None
        self._old_joint_logp_gen = None
        self._generation_orders = None
        self._soft_context = None
        self.latent_records = []
        self._alignment_context = None
        self._lookahead_context = None
        self.virtual_steps = 0
        self.replay_buffer = (EliteReplayBuffer(config.replay_pool_size,config.replay_capacity,config.replay_topk,
                                               action_sizes=self.policy.action_sizes)
                              if config.uses_replay and config.replay_coef>0 else None)
        if config.uses_posterior_ppo and config.latent_dim:
            probe_rng = self.rng(5,-1)
            self._probe_solutions = torch.randint(2,(16,config.n),generator=probe_rng).to(device)
            self._probe_latents = torch.randn(2,config.latent_dim,generator=probe_rng).to(device)

    def rng(self, stream, epoch):
        seed = (self.config.seed+104729*self.population+1000000007*stream+1000000000039*(epoch+1))%(2**63-1)
        return torch.Generator(device='cpu').manual_seed(seed)

    def checkpoint_state(self):
        if self.config.uses_posterior_ppo:
            state = {'posterior_population':self.population}
            if self.replay_buffer is not None:
                state['replay_buffer'] = self.replay_buffer.state_dict()
            return state
        if self.config.objective=='joint-ratio':
            return ({'reward_history':self.processor.state_dict()}
                    if self.config.resolved_reward=='raw' else {})
        state = {'baseline':self.processor.value}
        if self.config.latent_pairing=='lookahead':
            state['lookahead_virtual_steps_total'] = self.virtual_steps
        return state

    def sample_solutions(self, batch_size=None):
        B = self.config.batch_size if batch_size is None else batch_size
        self._behavior = copy.deepcopy(self.policy).eval().requires_grad_(False)
        latent_dim = self.config.latent_dim
        U = (torch.randn(B,latent_dim,device=self.device) if latent_dim
             else next(self.policy.parameters()).new_empty(B,0))
        if self.config.latent_off:
            U.zero_()  # Preserve the generation RNG draw schedule of the matched baseline.
        hybrid = self.config.permutation_mode=='independent'
        self._generation_orders = self.sample_orders(B,3,-1) if hybrid else None
        sample_kwargs = {'orders':self._generation_orders} if hybrid else {}
        X,rollout_logs = self._behavior.sample(U,return_action_log_probs=True,**sample_kwargs)
        with torch.no_grad():
            old_all = self._behavior.action_logits(X,U,**sample_kwargs).log_softmax(-1).detach()
            old_actions = old_all.gather(-1,X.unsqueeze(-1)).squeeze(-1).detach()
            if self.config.objective=='joint-ratio':
                self._old_joint_logp_gen = old_actions.sum(-1,dtype=torch.float64)
        self._rollout = (X,U,old_actions,old_all,rollout_logs)
        return X

    def sample_orders(self, batch_size, stream, epoch):
        # Independent uniform permutations; RNG never consumes rollout/bank draws.
        generator = self.rng(stream,epoch)
        return torch.stack([torch.randperm(self.config.n,generator=generator)
                            for _ in range(batch_size)]).to(self.device)

    def hybrid_training_latents(self, X, epoch):
        bank = torch.randn(self.config.latent_candidates,self.config.latent_dim,generator=self.rng(1,epoch))
        assignment = torch.randperm(len(X),generator=self.rng(2,epoch))
        self.latent_records.append({'population':self.population,'epoch':epoch,'batch_size':len(X),
            'candidate_bank_sha256':hashlib.sha256(bank.numpy().tobytes()).hexdigest(),
            'selected_columns':list(range(len(X))), 'assignment':assignment.tolist(),
            'latent_pairing':'random','permutation_mode':'independent',
            'permutation_refresh_every':1,'kl_reference':self.config.resolved_kl_reference})
        return bank[:len(X)][assignment].to(self.device)

    @torch.no_grad()
    def training_latents(self, X, epoch):
        config = self.config
        if config.latent_pairing=='sinkhorn-soft':
            from time import perf_counter
            if X.device.type=='cuda':torch.cuda.synchronize(X.device)
            soft_started=perf_counter()
        bank = torch.randn(config.latent_candidates,config.latent_dim,generator=self.rng(1,epoch))
        bank_hash = hashlib.sha256(bank.numpy().tobytes()).hexdigest()
        bank = bank.to(self.device)
        ell = self._behavior.log_prob_matrix(X,bank)
        selected,scores = select_latents(ell,len(X),config.resolved_cross_training)
        selected_bank = bank[selected]
        selected_ell = ell[:,selected]
        cost = None
        lookahead = None
        if config.latent_pairing_cost == 'alignment':
            if self._alignment_context is None:
                raise ValueError('Alignment matching requires evaluated population fitness')
            weights,old_actions,old_all,reference=self._alignment_context
            cost=alignment_matrix(self._behavior,X,selected_bank,weights,old_actions,old_all,
                                  reference,config.ppo_kl_coef,config.resolved_kl_reference)
        if config.latent_pairing=='sinkhorn-soft':
            scalar_cost=selected_ell.detach().double()/config.n if cost is None else cost.detach().double()
            plan,error,count=sinkhorn(scalar_cost,config.ot_eps,config.ot_max_iters)
            alpha,info=normalize_plan(plan,scalar_cost,config.ot_eps,count)
            reference=(self.estimator.cache_soft_reference(self._behavior,X,selected_bank)
                       if config.resolved_kl_reference=='training' else None)
            self._soft_context=(selected_bank.detach(),alpha,reference)
            if X.device.type=='cuda':torch.cuda.synchronize(X.device)
            self.latent_records.append({'population':self.population,'epoch':epoch,'batch_size':len(X),
                'candidate_bank_sha256':bank_hash,'selected_columns':selected.cpu().tolist(),
                'assignment':None,'latent_pairing':'sinkhorn-soft','pairing_cost':config.latent_pairing_cost,
                'pairing_cost_reference':'population-snapshot','pairing_seconds':perf_counter()-soft_started,
                'max_retained_R':scores[selected].max().item(),'min_candidate_R':scores.min().item(),
                'max_candidate_R':scores.max().item(),'negative_candidates':int((scores<0).sum().item()),
                'alpha':alpha.cpu().tolist(),'plan':plan.cpu().tolist(),
                'coupling_shape':list(alpha.shape),'coupling_convention':'Gamma marginals 1/B; alpha row sums 1',
                'ot_eps':config.ot_eps,'ot_max_iters':config.ot_max_iters,
                'soft_coupling_chunk_size':config.soft_coupling_chunk_size,**info})
            return None
        if config.latent_pairing == 'random':
            assignment = torch.randperm(len(X),generator=self.rng(2,epoch)).to(self.device)
        else:
            assignment = (hungarian_assignment(selected_ell,config.n) if cost is None
                          else hungarian_cost_assignment(cost))
        if config.latent_pairing == 'lookahead':
            if self._lookahead_context is None:
                raise ValueError('Lookahead requires the current evaluated population context')
            context=self._lookahead_context
            assignment,lookahead=select_assignment(self.policy,self.optimizer,self._behavior,self.estimator,
                X,selected_bank,weights,old_actions,old_all,context['U_gen'],context['rewards'],
                assignment,config,self.rng(3,epoch),context['behavior_joint_logs'])
        diagnostics = pairing_diagnostics(selected_ell if cost is None else cost,config.n if cost is None else 1,assignment)
        if cost is not None:
            norm=sum(t.double().square().sum() for t in reference).sqrt().item()
            diagnostics.update(pairing_cost='alignment',alignment_reference_norm=norm,
                               alignment_gradient_scope='per-variable-output-layer+latent-weight',
                               alignment_reference_signal='centered-raw-fitness')
        if lookahead is not None:
            diagnostics['lookahead']=lookahead
            diagnostics['pairing_cost_role']='alignment-proposal-diagnostic-not-outer-score'
        self.latent_records.append({'population':self.population,'epoch':epoch,'batch_size':len(X),
            'candidate_bank_sha256':bank_hash,'selected_columns':selected.cpu().tolist(),
            'assignment':assignment.cpu().tolist(),'max_retained_R':scores[selected].max().item(),
            'min_candidate_R':scores.min().item(),'max_candidate_R':scores.max().item(),
            'negative_candidates':int((scores<0).sum().item()),
            'latent_pairing':config.latent_pairing,
            'assignment_indexing':'positions within selected_columns; indexed by unchanged solution row',
            **diagnostics})
        return selected_bank[assignment]

    def _update_joint_ratio(self, X, rewards):
        config = self.config
        raw = config.resolved_reward=='raw'
        utility, utility_stats = (self.processor.utility(rewards) if raw
                                  else (self.processor.advantages(rewards),{}))
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        self.latent_records = []
        for epoch in range(config.ppo_epochs):
            if epoch % config.latent_refresh_every == 0:
                # Training rows are iid draws from the same prior as generation.
                Z = torch.randn(len(X),config.latent_dim,generator=self.rng(1,epoch)).to(X.device)
                with torch.no_grad():
                    old_train = self._behavior.log_prob(X,Z)
            self.optimizer.zero_grad(set_to_none=True)
            result = self.estimator.estimate(self.policy,X,Z,utility,self._old_joint_logp_gen,old_train,config.ppo_kl_coef)
            result.loss.backward()
            norm = clip_joint_grad_norm(self.policy.parameters(),config.grad_clip)
            self.optimizer.step()
            self.generator_updates += 1
        with torch.no_grad():
            final = self.estimator.estimate(self.policy,X,Z,utility,self._old_joint_logp_gen,old_train,config.ppo_kl_coef)
        if raw:
            self.processor.observe(rewards)
        self.population += 1
        return {'policy_loss':final.loss.item(),**final.diagnostics,**utility_stats,
                'grad_norm':norm.item(),'generator_updates':self.generator_updates,
                'population_unique_fraction':len(torch.unique(X,dim=0))/len(X)}

    def _train_replay_only(self, auxiliary):
        norm = None
        steps = 0 if auxiliary is None else self.config.ppo_epochs
        for epoch in range(steps):
            self.optimizer.zero_grad(set_to_none=True)
            loss = auxiliary(epoch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite replay NLL loss')
            loss.backward()
            norm = clip_joint_grad_norm(self.policy.parameters(),self.config.grad_clip)
            self.optimizer.step()
        return steps, {'policy_loss':0.,'grad_norm':norm.item() if norm is not None else 0.,'posterior_mh_acceptance':None,
                       'posterior_proposals':0,'posterior_refreshes':0}

    def _update_posterior(self, X, rewards):
        _,generation_latent,_,old_logs,_ = self._rollout
        config = self.config
        buffer = self.replay_buffer
        replay = None
        preference = None
        transfer = None
        auxiliary = None
        seconds = 0.
        conditional = config.replay_variant=='conditional-transfer'
        if conditional:
            transfer_metrics = dict.fromkeys(TRANSFER_FIELDS)
            transfer_metrics.update(transfer_valid_anchors=0,transfer_teacher_samples=0,
                transfer_effective_coef=0.,transfer_loss_weighted=0.,transfer_balance_seconds=0.,
                transfer_balance_status='disabled' if buffer is None else 'empty_archive')
        if config.uses_replay:
            replay_metrics = dict.fromkeys(REPLAY_FIELDS)
            replay_metrics.update(replay_enabled=False,replay_pool_size=0,replay_buffer_size=0,
                                  replay_batch_size=0,replay_loss_weighted=0.)
            if config.replay_variant=='preference-transfer':
                replay_metrics['replay_valid_pairs'] = 0
        # Synchronize only timed replay work. Shared backward and Adam are timed by the runner.
        def replay_clock():
            if X.is_cuda:
                torch.cuda.synchronize(X.device)
            return perf_counter()

        replay_only = config.replay_variant=='replay-only'
        chain = None
        if not replay_only:
            chain = PosteriorChain(X,generation_latent,old_logs,
                lambda latent:self._behavior.action_logits(X,latent).log_softmax(-1),
                lambda latent,generator:propose_pcn(latent,generator,config.posterior_pcn_beta),
                self.rng(4,-1))
        if buffer:
            start = replay_clock()
            elites = buffer.select_elites()
            replay_metrics.update(replay_pool_size=len(buffer),replay_buffer_size=len(elites))
            if conditional:
                transfer = ConditionalTransferContext.prepare(X,rewards,elites,config,self.rng(24,-1))
                if transfer is not None:
                    replay_metrics.update(replay_enabled=True,replay_batch_size=transfer.columns.numel())
                else:
                    transfer_metrics['transfer_balance_status'] = 'no_eligible_anchors'
            elif config.replay_variant=='preference-transfer':
                preference = PreferenceReplay.prepare(X,rewards,elites,config.replay_temperature,self.rng(21,-1))
                if preference is not None:
                    count = len(preference.rows)
                    replay_metrics.update(replay_enabled=True,replay_batch_size=count,replay_valid_pairs=count)
            else:
                use_saved_latents = config.replay_variant in ('replay-generation','both-generation')
                sample_kwargs = {'include_latents':True} if use_saved_latents else {}
                replay_x,replay_rewards,sampling_ess,*saved_latents = buffer.sample(
                    config.replay_batch_size,config.replay_temperature,self.rng(21,-1),**sample_kwargs)
                bank_rng = None if use_saved_latents else self.rng(22,-1)
                replay_rng = None if use_saved_latents else self.rng(23,-1)
                replay = ReplayContext.prepare(self._behavior,replay_x,replay_rewards,config,bank_rng,
                                                generation_latents=saved_latents[0] if saved_latents else None)
                replay_metrics.update(replay_enabled=True,replay_batch_size=len(replay_x),
                                      replay_sampling_ess=sampling_ess,replay_nll_before=replay.nll_before)

            if replay is not None or preference is not None:
                def auxiliary(epoch):
                    nonlocal seconds
                    start = replay_clock()
                    if preference is None:
                        loss = replay.loss(self.policy,replay_rng)
                    else:
                        if epoch%config.posterior_refresh_every==0:
                            preference.refresh(self._behavior,chain.context)
                        loss = preference.loss(self.policy)
                    seconds += replay_clock()-start
                    return config.replay_coef*loss
            seconds += replay_clock()-start
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        self.latent_records = []
        if replay_only or (config.fresh_ppo_coef==0 and auxiliary is None and transfer is None):
            steps,metrics = self._train_replay_only(auxiliary)
        else:
            steps = config.ppo_epochs
            metrics = train_posterior_ppo(self.policy,self.optimizer,X,rewards,chain,
                lambda latent:self.policy.action_logits(X,latent).log_softmax(-1),config,
                auxiliary_loss_fn=auxiliary,
                auxiliary_controller=transfer,
                fresh_coef=config.fresh_ppo_coef,
                old_generation_log_probs=old_logs.detach().clone(),
                advance_posterior=config.latent_dim>0 and not (config.latent_off or config.fresh_generation_latent))
        if config.uses_replay:
            if buffer is not None:
                start = replay_clock()
                if replay is not None:
                    replay_metrics.update(replay.diagnostics(self.policy))
                    replay_metrics['replay_loss_weighted'] = config.replay_coef*replay_metrics['replay_nll_after']
                elif preference is not None:
                    replay_metrics.update(preference.diagnostics(self.policy))
                    replay_metrics['replay_loss_weighted'] = config.replay_coef*replay_metrics['replay_preference_loss_after']
                elif transfer is not None:
                    transfer_metrics.update(transfer.diagnostics(self.policy,self._behavior))
                    replay_metrics.update(replay_nll_before=transfer_metrics['transfer_nll_before'],
                        replay_nll_after=transfer_metrics['transfer_nll_after'],
                        replay_loss_weighted=transfer_metrics['transfer_loss_weighted'])
                buffer.add(X,rewards,generation_latent,self.population)
                seconds += replay_clock()-start
            fresh_enabled = not replay_only and config.fresh_ppo_coef>0
            replay_metrics['fresh_policy_loss'] = metrics['policy_loss'] if fresh_enabled else None
            replay_metrics['replay_seconds'] = seconds
            metrics['policy_loss'] = config.fresh_ppo_coef*metrics['policy_loss']+replay_metrics['replay_loss_weighted']
            metrics.update(replay_metrics)
        if conditional:
            metrics.update(transfer_metrics)
        self.generator_updates += steps
        self.population += 1
        return {
            **metrics, 'generator_updates':self.generator_updates,
            'population_unique_fraction':len(torch.unique(X,dim=0))/len(X),
            'posterior_latent_l2':((chain.context-generation_latent).norm(dim=1).mean().item()
                                   if chain and config.latent_dim else None),
            'latent_context_sensitivity':(self.policy.latent_context_sensitivity(self._probe_solutions,self._probe_latents)
                                          if config.latent_dim else None),
        }

    def updateDistribution(self, X, rewards):
        if self._rollout is None or X is not self._rollout[0]:
            raise ValueError('Update requires the freshly sampled population')
        try:
            if self.config.uses_posterior_ppo:
                return self._update_posterior(X,rewards)
            if self.config.objective=='joint-ratio':
                return self._update_joint_ratio(X,rewards)
            _,U_gen,old_actions,old_all,_ = self._rollout
            weights = self.processor.advantages(rewards).detach()
            mi_diagnostics={}
            if self.config.mi_coef>0:
                bonus,mi_diagnostics=specialization_bonus(self._behavior,X,U_gen)
                weights=(weights+self.config.mi_coef*bonus.to(weights.dtype)).detach()
            if self.config.latent_pairing_cost == 'alignment':
                reference=reference_gradient(self._behavior,X,U_gen,rewards)
                self._alignment_context=(weights,old_actions,old_all,reference)
            self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=self.config.lr)
            if self.config.latent_pairing == 'lookahead':
                self._lookahead_context={'U_gen':U_gen.detach(),'rewards':rewards.detach(),
                    'old_actions':old_actions,'old_all':old_all,
                    'behavior_joint_logs':old_actions.detach().double().sum(-1)}
            self.latent_records = []
            U_train = U_gen
            kl_all = old_all
            train_orders = None
            hybrid = self.config.permutation_mode=='independent'
            soft = self.config.latent_pairing=='sinkhorn-soft'
            for epoch in range(self.config.ppo_epochs):
                if self.config.resolved_cross_training!='none' and epoch%self.config.latent_refresh_every==0:
                    U_train = (self.hybrid_training_latents(X,epoch) if hybrid else self.training_latents(X,epoch))
                    if self.config.resolved_kl_reference == 'training' and not hybrid and not soft:
                        with torch.no_grad():
                            kl_all = self._behavior.action_logits(X,U_train).log_softmax(-1).detach()
                    self.latent_records[-1]['kl_reference'] = self.config.resolved_kl_reference
                if hybrid:
                    train_orders = self.sample_orders(len(X),4,epoch)
                    if self.config.resolved_kl_reference=='training':
                        with torch.no_grad():
                            kl_all = self._behavior.action_logits(X,U_train,orders=train_orders).log_softmax(-1).detach()
                self.optimizer.zero_grad(set_to_none=True)
                if soft:
                    bank,alpha,reference=self._soft_context
                    result=self.estimator.estimate_soft(self.policy,X,bank,alpha,weights,old_actions,
                        old_all if reference is None else reference,self.config,backward=True)
                else:
                    result = self.estimator.estimate(self.policy,X,U_train,weights,old_actions,kl_all,self.config,
                                                    **({'train_orders':train_orders} if hybrid else {}))
                    result.loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(),self.config.grad_clip or float('inf'),error_if_nonfinite=True)
                self.optimizer.step()
                self.generator_updates += 1
            with torch.no_grad():
                if soft:
                    final=self.estimator.estimate_soft(self.policy,X,bank,alpha,weights,old_actions,
                        old_all if reference is None else reference,self.config)
                else:
                    final = self.estimator.estimate(self.policy,X,U_train,weights,old_actions,kl_all,self.config,
                                                   **({'train_orders':train_orders} if hybrid else {}))
            self.population += 1
            extra={}
            if soft:
                records=self.latent_records
                extra={key:(max(r[key] for r in records) if 'error' in key else
                            sum(r[key] for r in records)/len(records)) for key in SOFT_FIELDS}
                extra.update(pairing_converged=all(r['pairing_converged'] for r in records),
                    pairing_marginal_error=max(r['pairing_marginal_error'] for r in records),
                    pairing_iters=max(r['pairing_iters'] for r in records),
                    pairing_seconds=sum(r['pairing_seconds'] for r in records),
                    pairing_live_pairs=len(X)**2*self.config.ppo_epochs)
            if self.config.latent_pairing == 'lookahead':
                records=[r['lookahead'] for r in self.latent_records]
                steps=sum(r['virtual_steps'] for r in records)
                self.virtual_steps+=steps
                gains=[r['score_gain'] for r in records if r['score_gain'] is not None]
                peaks=[r['peak_memory_bytes'] for r in records if r['peak_memory_bytes'] is not None]
                extra=dict(zip(LOOKAHEAD_FIELDS,[sum(r['seconds'] for r in records),steps,
                    sum(r['virtual_backwards'] for r in records),self.virtual_steps,
                    sum(r['candidates_evaluated'] for r in records),sum(r['valid_candidates'] for r in records),
                    len(records),sum(r['fallback_reason'] is not None for r in records),
                    sum(gains)/len(gains) if gains else None,max(peaks) if peaks else None,
                    sum(r['outer_gradient_evaluations'] for r in records)]))
            return {'policy_loss':final.loss.item(),**final.diagnostics,'grad_norm':norm.item(),
                    'generator_updates':self.generator_updates,
                    'population_unique_fraction':len(torch.unique(X,dim=0))/len(X),**extra,**mi_diagnostics}
        finally:
            self._rollout = self._behavior = None
            self._old_joint_logp_gen = None
            self._generation_orders = None
            self._soft_context = None
            self._alignment_context = None
            self._lookahead_context = None
