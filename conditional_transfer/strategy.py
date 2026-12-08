"""Same-generation conditional-transfer population strategy."""
from copy import deepcopy
from time import perf_counter

import torch

from main_olco import EXPERT_OBJECTIVE
from utils.continuous_policy import sample_orders
from utils.elite_replay import EliteReplayBuffer
from utils.logging_utils import restore_rng_state
from utils.rewards import rank_advantages
from utils.olco_utils import make_policy
from .classifier import CLASSIFIER_FIELDS, ClassifierTeacher, PairwiseClassifierTeacher
from .improvement_teacher import (AcquisitionPanel, TEACHER_NLL_FIELDS, TEACHER_SELECTION_FIELDS,
                                  ImprovementTeacherContext, SampledTeacherContext, VerifiedTeacherEndpoints)
from .margin import MARGIN_FIELDS, RetainedMassMargin
from .scale import RecentFitnessScale
from .trainer import train_acquisition_ppo, train_improvement_teacher, train_pairwise, train_same_generation, train_variational_nll
from conditional_transfer.teacher import TRANSFER_FIELDS, ConditionalTransferContext


REPLAY_METRICS = ('fresh_policy_loss','replay_enabled','replay_pool_size','replay_buffer_size',
                  'replay_batch_size','replay_nll_before','replay_nll_after','replay_loss_weighted','replay_seconds')
CLASSIFIER_METRICS = (*CLASSIFIER_FIELDS,*TEACHER_SELECTION_FIELDS,*TEACHER_NLL_FIELDS,
                      'transfer_teacher_status','ppo_entropy_bonus')
VERIFIED_TEACHER_METRICS = ('fresh_evaluations','fresh_mean_reward','teacher_evaluated_count',
                            'teacher_fallback_evaluations','teacher_verified_count','teacher_verified_fraction',
                            'teacher_evaluated_best','teacher_evaluated_mean')
AUDIT_METRICS = ('teacher_audit_pairs','teacher_audit_correct','teacher_audit_accuracy',
                 'teacher_audit_improvement_rate','teacher_audit_oracle_evaluations')


class ConditionalOLCO:
    def __init__(self, config, alphabet_size, device):
        self.config,self.device = config,device
        self.policy = make_policy(config,alphabet_size,device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        conditional = config.training_objective=='conditional-transfer'
        self.fitness_scale = RecentFitnessScale(config) if config.uses_fitness_scale else None
        self.replay_buffer = (EliteReplayBuffer(config.replay_pool_size,config.replay_capacity,config.replay_topk,
                                               selection=config.replay_selection,action_sizes=self.policy.action_sizes)
                              if config.uses_replay_buffer else None)
        action_sizes = self.policy.action_sizes or (alphabet_size,)*config.n
        classifier_type = (PairwiseClassifierTeacher if config.uses_acquisition_ppo or config.uses_variational_nll
                           else ClassifierTeacher)
        self.classifier = (classifier_type(config,action_sizes,device)
                           if conditional and config.transfer_teacher=='classifier' and config.replay_coef>0 else None)
        self.margin_schedule = (RetainedMassMargin(config)
                                if conditional and config.transfer_margin_schedule=='retained-mass'
                                and config.replay_coef>0 else None)
        self.population = self.generator_updates = 0
        self._rollout = self._behavior = None
        self._acquisition = None
        self._variational = None
        self.audit_evaluate = None

    @staticmethod
    def _audit_metrics(prediction, label, evaluations):
        correct = (prediction==label).sum().item()
        return dict(teacher_audit_pairs=len(label),teacher_audit_correct=correct,
                    teacher_audit_accuracy=correct/len(label),
                    teacher_audit_improvement_rate=label.double().mean().item(),
                    teacher_audit_oracle_evaluations=evaluations)

    @torch.no_grad()
    def _audit_threshold_teacher(self, context, thresholds, *, endpoints=None, fitness=None):
        if self.audit_evaluate is None:
            return {}
        if endpoints is None:
            if context.anchor_indices is not None:
                thresholds = thresholds[context.anchor_indices.to(thresholds.device)]
            if isinstance(context,SampledTeacherContext):
                indices = torch.multinomial(context.weights,1,generator=self.rng(46))[:,0]
                endpoints = context.pool[indices.to(context.pool.device)]
            else:
                endpoints = context.audit_endpoints
        thresholds = thresholds[:len(endpoints)]
        prediction = self.classifier.logits(endpoints,thresholds)>=0
        evaluations = 0 if fitness is not None else len(endpoints)
        if fitness is None:
            fitness = self.audit_evaluate(endpoints)
        return self._audit_metrics(prediction,fitness>thresholds.to(fitness.device),evaluations)

    def rng(self, stream, device='cpu'):
        seed = (self.config.seed+104729*self.population+1000000007*stream)%(2**63-1)
        return torch.Generator(device=device).manual_seed(seed)

    def checkpoint_state(self):
        state = {'population':self.population}
        if self.replay_buffer is not None:
            state['replay_buffer'] = self.replay_buffer.state_dict()
        if self.fitness_scale is not None:
            state['recent_fitness_scale'] = self.fitness_scale.state_dict()
        if self.config.training_objective=='conditional-transfer' and self.config.transfer_teacher=='classifier':
            state['classifier_teacher'] = self.classifier.state_dict() if self.classifier is not None else None
        if self.margin_schedule is not None:
            state['margin_schedule'] = self.margin_schedule.state_dict()
        return state

    def load_round_state(self, payload):
        """Restore the strategy and its RNG at a saved population boundary."""
        saved = payload['resolved_config']
        if self.config.history_context!=saved.history_context:
            raise ValueError('Checkpoint history conditioning does not match strategy')
        if (saved.trainer_objective_id,saved.pairwise_source)!=(
                self.config.trainer_objective_id,self.config.pairwise_source):
            raise ValueError('Checkpoint objective or pairwise source does not match strategy')
        if self.config.uses_sampled_teacher and saved.teacher_prior!=self.config.teacher_prior:
            raise ValueError('Checkpoint teacher prior does not match strategy')
        if self.config.uses_sampled_teacher and saved.teacher_score_power!=self.config.teacher_score_power:
            raise ValueError('Checkpoint teacher score power does not match strategy')
        if saved.classifier_signal!=self.config.classifier_signal:
            raise ValueError('Checkpoint classifier signal does not match strategy')
        if self.classifier is not None and saved.classifier_margin_schedule!=self.config.classifier_margin_schedule:
            raise ValueError('Checkpoint classifier margin schedule does not match strategy')
        if self.config.uses_acquisition_ppo:
            fields = ('teacher_score_power','teacher_score_transform','teacher_prob_floor','teacher_candidates',
                      'transfer_delta','acquisition_sampler','acquisition_max_blocks')
            if any(getattr(saved,key)!=getattr(self.config,key) for key in fields):
                raise ValueError('Checkpoint acquisition settings do not match strategy')
        if self.config.uses_variational_nll:
            fields = ('teacher_score_power','teacher_candidates','transfer_delta','transfer_samples','budget',
                      'variational_proposal','variational_proposal_uniform_prob','variational_refreshes','variational_steps_per_refresh')
            if any(getattr(saved,key)!=getattr(self.config,key) for key in fields):
                raise ValueError('Checkpoint variational settings do not match strategy')
        if (saved.transfer_teacher,saved.transfer_margin_schedule)!=(self.config.transfer_teacher,self.config.transfer_margin_schedule):
            raise ValueError('Checkpoint teacher mode or margin schedule does not match strategy')
        self.policy.load_state_dict(payload['policy'])
        self.optimizer.load_state_dict(deepcopy(payload['generator_optimizer']))
        if self.replay_buffer is not None:
            self.replay_buffer.load_state_dict(payload['replay_buffer'])
        if self.fitness_scale is not None:
            self.fitness_scale.load_state_dict(payload['recent_fitness_scale'])
        if self.classifier is not None:
            self.classifier.load_state_dict(payload['classifier_teacher'])
        if self.margin_schedule is not None:
            self.margin_schedule.load_state_dict(payload['margin_schedule'])
        self.population,self.generator_updates = payload['population'],payload['generator_updates']
        self._rollout = self._behavior = None
        self._acquisition = None
        self._variational = None
        restore_rng_state(payload)

    def sample_solutions(self, batch_size=None):
        count = self.config.batch_size if batch_size is None else batch_size
        d = self.config.latent_dim
        latent = (torch.randn(count,d,generator=self.rng(25)).to(self.device) if d
                  else next(self.policy.parameters()).new_empty(count,0))
        if self.config.uses_acquisition_ppo:
            sampling_started = perf_counter()
        self._behavior = deepcopy(self.policy).eval().requires_grad_(False)
        if self.config.uses_variational_nll:
            metrics = self.classifier.fit(None,self.rng(30),self.rng(34))
            metrics.update(actor_objective=self.config.actor_objective,
                           variational_status=metrics['transfer_classifier_status'])
            self._variational = (None,metrics)
            if metrics['transfer_classifier_ready']:
                baseline = self._behavior.sample(latent,generator=self.rng(50,latent.device))
                self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=self.config.lr)
                updates,inner = train_variational_nll(self.policy,self.optimizer,self.classifier,self._behavior,baseline,
                    self.rng(51),self.rng(52,latent.device),self.rng(53,latent.device))
                started = perf_counter()
                X = self.policy.sample(latent,generator=self.rng(54,latent.device))
                if X.is_cuda:
                    torch.cuda.synchronize(X.device)
                metrics.update(inner,variational_status='active',
                               variational_final_sampling_seconds=perf_counter()-started)
                self._variational = (updates,metrics)
                self._rollout = X,latent,None,None
                return X
        if self.config.history_context:
            self.policy.history.snapshot()
            self._behavior.history.snapshot()
            with torch.no_grad():
                self._behavior.history.cached = self._behavior.history()
        order = None
        if self.config.teacher_order=='random':
            order = sample_orders(count,self.config.n,self.rng(38),latent.device)
            X = self._behavior.sample(latent,order=order)
        else:
            X = self._behavior.sample(latent)
        old = None
        if self.config.training_objective!='pairwise':
            with torch.no_grad():
                if self.config.training_objective==EXPERT_OBJECTIVE:
                    old,self._expert_neural = self._behavior.score_behavior(X,latent)
                else:
                    old = self._behavior.action_logits(X,latent,order=order).log_softmax(-1).detach()
        if self.config.uses_acquisition_ppo:
            if X.is_cuda:
                torch.cuda.synchronize(X.device)
            baseline_seconds = perf_counter()-sampling_started
            metrics = self.classifier.fit(None,self.rng(30),self.rng(34))
            acquisition_started = perf_counter()
            ready = metrics['transfer_classifier_ready']
            self._acquisition = (AcquisitionPanel.select(self.classifier,self._behavior,X,old,
                                 self.rng(44,X.device),self.rng(45,X.device)) if ready else None)
            if ready:
                X = self._acquisition.endpoints
                metrics.update(self._acquisition.metrics)
            self._acquisition_metrics = dict(metrics,actor_objective=self.config.actor_objective,
                acquisition_status='active' if ready else metrics['transfer_classifier_status'],
                acquisition_sampling_seconds=baseline_seconds+perf_counter()-acquisition_started)
        self._rollout = X,latent,old,order
        return X

    def _fit_classifier(self, rewards):
        thresholds,metrics = self.classifier.thresholds(rewards)
        return thresholds,{**self.classifier.fit(thresholds,self.rng(30),self.rng(34)),**metrics}

    def updateDistribution(self, X, rewards, *, teacher_count=0, evaluate_teacher=None):
        if self._rollout is None or X is not self._rollout[0]:
            raise ValueError('Update requires the freshly sampled population')
        _,latent,old,order = self._rollout
        if self.config.teacher_evaluation=='verified':
            if not 0<=teacher_count<=len(X) or evaluate_teacher is None:
                raise ValueError('Verified teacher mode needs an evaluator and a valid endpoint budget')
        elif teacher_count or evaluate_teacher is not None:
            raise ValueError('Additional teacher evaluations require verified teacher mode')
        evaluated_X,evaluated_rewards = X,rewards
        if self.config.training_objective=='pairwise':
            count,metrics = self._update_pairwise(X,rewards)
        elif self.config.training_objective==EXPERT_OBJECTIVE:
            expert_stats = self.policy.update_experts(self._behavior,X,rank_advantages(rewards),
                old,self._expert_neural,self.config.value_expert_lr,self.config.gate_expert_lr)
            self._expert_neural = None
            self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=self.config.lr)
            count,metrics = train_same_generation(self.policy,self.optimizer,X,rewards,latent,old,self.config,None)
            metrics.update(expert_stats)
        elif self.config.uses_variational_nll:
            count,metrics = self._variational
            if count is None:
                self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=self.config.lr)
                count,warmup = train_same_generation(self.policy,self.optimizer,X,rewards,latent,old,self.config,None)
                metrics.update(warmup)
            self.classifier.observe(X,rewards)
        elif self.config.uses_acquisition_ppo:
            self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=self.config.lr)
            started = perf_counter()
            if self._acquisition is None:
                count,metrics = train_same_generation(self.policy,self.optimizer,X,rewards,latent,old,self.config,None)
            else:
                rank = self.classifier.rank_rewards(rewards)
                count,metrics = train_acquisition_ppo(self.policy,self.optimizer,self._acquisition,rank,self.config)
                if self.audit_evaluate is not None:
                    panel = self._acquisition
                    baseline_fitness = self.audit_evaluate(panel.baseline)
                    label = rewards.double()>=baseline_fitness.double()+self.classifier.margin
                    metrics.update(self._audit_metrics(panel.prediction,label,len(panel.baseline)))
            metrics.update(self._acquisition_metrics,acquisition_actor_seconds=perf_counter()-started)
            self.classifier.observe(X,rewards)
        elif self.config.uses_teacher_actor:
            count,metrics = self._update_teacher_actor(X,rewards,latent,old,order)
        elif self.config.uses_hybrid_classifier:
            count,metrics,extra = self._update_classifier_hybrid(X,rewards,latent,old,teacher_count,evaluate_teacher)
            if extra is not None:
                evaluated_X = torch.cat((X,extra[0]))
                evaluated_rewards = torch.cat((rewards,extra[1]))
                latent = latent.new_empty(len(evaluated_X),0)
            if self.classifier is not None:
                self.classifier.observe(evaluated_X,evaluated_rewards)
        else:
            count,metrics = self._update_conditional(X,rewards,latent,old)
        self.generator_updates += count
        if self.config.history_context:
            metrics.update(self.policy.history.metrics())
            self.policy.history.observe(evaluated_X.unsqueeze(0),evaluated_rewards.unsqueeze(0))
        if self.replay_buffer is not None:
            self.replay_buffer.add(evaluated_X,evaluated_rewards,latent,self.population)
        self.population += 1
        self._rollout = self._behavior = None
        self._acquisition = None
        self._variational = None
        return {**metrics,'generator_updates':self.generator_updates,
                'population_unique_fraction':len(evaluated_X.unique(dim=0))/len(evaluated_X)}

    def _update_pairwise(self, X, rewards):
        config,buffer = self.config,self.replay_buffer
        scale,status = self.fitness_scale.observe(rewards)
        elites = buffer.select_elites() if buffer else ()
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        count,metrics = train_pairwise(self.policy,self._behavior,self.optimizer,X,rewards,scale,status,
                                      elites,self.rng(36),config)
        return count,{**metrics,'replay_enabled':bool(elites),'replay_pool_size':len(buffer) if buffer else 0,
                      'replay_buffer_size':len(elites)}

    def _update_teacher_actor(self, X, rewards, latent, old, order):
        config = self.config
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        started = perf_counter()
        is_ppo = config.actor_objective=='teacher-ppo'
        context,training_args = None,{}
        if config.uses_empirical_teacher_ppo:
            metrics = {}
            elites = self.replay_buffer.select_elites()
            archive = self.replay_buffer.pool_solutions() if elites and config.transfer_density_lambda else None
            panel = ConditionalTransferContext.prepare(X,rewards,elites,config,self.rng(33),
                prior_diagnostics=metrics,archive_solutions=archive,margin_schedule=self.margin_schedule,exact=True)
            if not elites and self.margin_schedule is not None:
                metrics.update(self.margin_schedule.advance(len(X)))
            metrics.update(teacher_archive_unique=len(elites),transfer_valid_anchors=0,
                           teacher_status='no_eligible_anchors' if elites else 'empty_archive')
            if panel is not None:
                context = ImprovementTeacherContext.from_archive(panel,self._behavior,latent,config,self.rng(37,X.device))
                metrics.update(transfer_valid_anchors=panel.metrics['transfer_valid_anchors'],
                               transfer_valid_anchor_fraction=panel.metrics['transfer_valid_anchor_fraction'],
                               transfer_fitness_gap_mean=panel.metrics['transfer_fitness_gap_mean'])
        else:
            thresholds,metrics = self._fit_classifier(rewards)
            metrics['teacher_status'] = metrics['transfer_classifier_status']
        metrics.update(actor_objective=config.actor_objective,teacher_warmup_actor=config.teacher_warmup_actor)
        if metrics.get('transfer_classifier_ready'):
            if is_ppo:
                audit_args = {'audit_rng':self.rng(46)} if self.audit_evaluate is not None else {}
                context = ImprovementTeacherContext.prepare(self.classifier,self._behavior,latent,thresholds,
                    self.rng(31),self.rng(32,X.device),self.rng(33),self.rng(37,X.device),**audit_args)
            else:
                context = SampledTeacherContext.prepare(self.classifier,self._behavior,latent,thresholds,
                    self.rng(32,X.device),order_rng=self.rng(39) if order is not None else None)
                training_args = dict(endpoint_rng=self.rng(33),diagnostic_rng=self.rng(41),
                                     order_rng=self.rng(40) if order is not None else None)
        if context is not None:
            actor_started = perf_counter()
            count,actor = train_improvement_teacher(self.policy,self.optimizer,context,config,
                X=X,latents=latent,old=old,order=order,**training_args)
            if not is_ppo:
                metrics['teacher_update_seconds'] = perf_counter()-actor_started
            metrics.update(context.metrics,teacher_status='active')
            if self.classifier is not None:
                metrics.update(self._audit_threshold_teacher(context,thresholds))
        else:
            if is_ppo:
                metrics['teacher_actor_samples'] = 0
            if metrics.get('transfer_classifier_ready'):
                metrics['teacher_status'] = 'no_credible_challenger'
            if config.teacher_warmup_actor=='fresh-ppo':
                count,actor = train_same_generation(self.policy,self.optimizer,X,rewards,latent,old,config,None,order=order)
            else:
                count,actor = 0,{'policy_loss':0.,'grad_norm':0.}
        metrics.update(actor,teacher_actor_seconds=perf_counter()-started)
        if self.classifier is not None:
            self.classifier.observe(X,rewards)
        return count,metrics

    def _verify_teacher_endpoints(self, context, thresholds, latent, teacher_count, evaluate):
        if not teacher_count:
            return None,None,dict(teacher_evaluated_count=0,teacher_fallback_evaluations=0,teacher_verified_count=0)
        if context is None:
            fallback = self._behavior.sample(latent[:teacher_count],generator=self.rng(42,latent.device))
            return None,(fallback,evaluate(fallback)),dict(teacher_evaluated_count=0,
                teacher_fallback_evaluations=teacher_count,teacher_verified_count=0)
        anchors = context.anchor_indices
        if anchors is None:
            anchors = torch.arange(teacher_count)
        anchors = anchors[anchors<teacher_count]
        indices = context.sample_indices(1,self.rng(33))[:len(anchors),0]
        selected = context.pool[indices.to(context.pool.device)]
        if len(anchors)==teacher_count:
            endpoints = selected
        else:
            endpoints = self._behavior.sample(latent[:teacher_count],generator=self.rng(42,latent.device))
            endpoints[anchors.to(endpoints.device)] = selected
        fitness = evaluate(endpoints)
        selected_fitness = fitness[anchors.to(fitness.device)]
        selected_thresholds = thresholds[anchors.to(thresholds.device)]
        passed = selected_fitness>selected_thresholds.to(fitness.device)
        verified = selected[passed]
        count = len(verified)
        metrics = dict(teacher_evaluated_count=len(anchors),teacher_fallback_evaluations=teacher_count-len(anchors),
                       teacher_verified_count=count,teacher_verified_fraction=count/len(anchors) if len(anchors) else 0.,
                       teacher_evaluated_best=selected_fitness.max().item() if len(anchors) else None,
                       teacher_evaluated_mean=selected_fitness.mean().item() if len(anchors) else None,
                       teacher_train_endpoints=count,teacher_train_endpoints_unique=len(verified.unique(dim=0)),
                       teacher_selected_novel_count=context.novel[indices].sum().item(),
                       teacher_selected_novel_fraction=context.novel[indices].double().mean().item() if len(anchors) else None)
        if len(anchors):
            metrics.update(self._audit_threshold_teacher(context,selected_thresholds,endpoints=selected,fitness=selected_fitness))
        return (VerifiedTeacherEndpoints(verified) if count else None),(endpoints,fitness),metrics

    def _update_classifier_hybrid(self, X, rewards, latent, old, teacher_count, evaluate_teacher):
        config = self.config
        started = perf_counter()
        context = None
        thresholds = None
        diagnostics = dict(transfer_classifier_status='disabled',transfer_classifier_ready=False)
        if self.classifier is not None:
            thresholds,diagnostics = self._fit_classifier(rewards)
            if diagnostics['transfer_classifier_ready'] and (evaluate_teacher is None or teacher_count):
                context = SampledTeacherContext.prepare(self.classifier,self._behavior,latent,thresholds,
                                                        self.rng(32,X.device))
                if context is not None:
                    diagnostics.update(context.metrics)
        status = ('active' if context is not None else 'no_credible_challenger'
                  if diagnostics['transfer_classifier_ready'] and (evaluate_teacher is None or teacher_count)
                  else diagnostics['transfer_classifier_status'])
        extra = None
        if evaluate_teacher is not None:
            context,extra,verified = self._verify_teacher_endpoints(
                context,thresholds,latent,teacher_count,evaluate_teacher)
            diagnostics.update(verified,fresh_evaluations=len(X),fresh_mean_reward=rewards.mean().item())
            if context is None and status=='active':
                status = 'no_verified_improvement'
        actor_started = perf_counter()
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        rng_args = (dict(endpoint_rng=self.rng(33),diagnostic_rng=self.rng(41))
                    if isinstance(context,SampledTeacherContext) else {})
        count,metrics = train_same_generation(self.policy,self.optimizer,X,rewards,latent,old,config,context,**rng_args)
        actor_seconds = perf_counter()-actor_started
        if isinstance(context,SampledTeacherContext):
            diagnostics.update(self._audit_threshold_teacher(context,thresholds))
        fresh_loss = metrics['policy_loss']
        weighted = metrics.get('transfer_loss_weighted',0.)
        active = context is not None
        endpoints = (len(context.solutions) if isinstance(context,VerifiedTeacherEndpoints) else
                     len(context.weights)*config.transfer_samples if active else 0)
        return count,{**diagnostics,
            'teacher_status':status,'transfer_teacher_status':status,'teacher_prior':config.teacher_prior,
            'transfer_balance_status':status,'transfer_effective_coef':0.,'transfer_loss_weighted':0.,
            'transfer_valid_anchors':endpoints//config.transfer_samples if active else 0,
            'transfer_valid_anchor_fraction':endpoints/(len(X)*config.transfer_samples) if active else 0.,
            'transfer_teacher_samples':metrics.get('teacher_train_endpoints',diagnostics.get('teacher_train_endpoints',0)),
            **metrics,'policy_loss':config.fresh_ppo_coef*fresh_loss+weighted,
            'fresh_policy_loss':fresh_loss if config.fresh_ppo_coef else None,
            'ppo_entropy_bonus':config.ppo_entropy_coef*metrics['ppo_entropy'] if config.fresh_ppo_coef else None,
            'teacher_actor_seconds':actor_seconds,'teacher_update_seconds':actor_seconds,
            'replay_enabled':active,'replay_pool_size':len(self.replay_buffer) if self.replay_buffer is not None else 0,
            'replay_buffer_size':0,'replay_batch_size':endpoints if active else 0,
            'replay_nll_before':metrics.get('transfer_nll_before'),'replay_nll_after':metrics.get('transfer_nll_after'),
            'replay_loss_weighted':weighted,'replay_seconds':perf_counter()-started-actor_seconds},extra

    def _update_conditional(self, X, rewards, latent, old):
        config,buffer = self.config,self.replay_buffer
        started = perf_counter()
        scale,status = self.fitness_scale.observe(rewards) if self.fitness_scale is not None else (None,None)
        diagnostics = dict.fromkeys(TRANSFER_FIELDS)
        elites = buffer.select_elites() if buffer else ()
        archive = buffer.pool_solutions() if elites and config.transfer_density_lambda>0 else None
        transfer = (ConditionalTransferContext.prepare(X,rewards,elites,config,self.rng(24),
                    prior_diagnostics=diagnostics,archive_solutions=archive,
                    margin_schedule=self.margin_schedule) if elites else None)
        if self.margin_schedule is not None and not elites:
            diagnostics.update(self.margin_schedule.advance(len(X)))
        elif buffer is None and config.transfer_margin_schedule=='retained-mass':
            diagnostics.update(dict.fromkeys(MARGIN_FIELDS))
            diagnostics['transfer_margin_status'] = 'disabled'
        status_without_panel = ('disabled' if buffer is None else 'no_eligible_anchors' if elites else 'empty_archive')
        if transfer is not None:
            transfer.bind_behavior(self._behavior,latent,scale)
        replay_seconds = perf_counter()-started
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        count,metrics = train_same_generation(self.policy,self.optimizer,X,rewards,latent,old,config,transfer)
        started = perf_counter()
        diagnostics.update(transfer_valid_anchors=0,transfer_valid_anchor_fraction=0.,
            transfer_teacher_samples=0,transfer_effective_coef=0.,transfer_loss_weighted=0.,
            transfer_balance_seconds=0.,transfer_balance_status=status_without_panel,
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
        return count,{**metrics,**replay,**diagnostics,
            'policy_loss':config.fresh_ppo_coef*fresh_loss+weighted,
            'replay_seconds':replay_seconds+perf_counter()-started}
