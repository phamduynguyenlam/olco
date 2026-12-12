"""Population lifecycle shared by replay CT-NLL and the classifier teacher."""
from copy import deepcopy
from time import perf_counter

import torch

from utils.elite_replay import EliteReplayBuffer
from utils.logging_utils import restore_rng_state
from utils.olco_utils import make_policy
from .classifier import ClassifierTeacher, PairwiseClassifierTeacher, far_enough, solution_keys
from .improvement_teacher import SampledTeacherContext
from .kernel import ImprovementKernel
from .margin import RetainedMassMargin, WarmupRangeMargin, FixedMargin
from .teacher import ConditionalTransferContext
from .trainer import train_replay, train_teacher, train_sequential_nll


TEACHER_FIELDS = ('teacher_pool_draws','teacher_pool_unique','teacher_valid_anchors','teacher_archive_unique',
    'teacher_pool_seconds','teacher_pool_scoring_seconds','teacher_candidate_novel_fraction',
    'teacher_weight_ess','teacher_max_weight','teacher_target_kl')
AUDIT_FIELDS = ('teacher_audit_pairs','teacher_audit_correct','teacher_audit_accuracy',
    'teacher_audit_improvement_rate','teacher_audit_oracle_evaluations')
DEDUP_FIELDS = ('dedup_archive_size','dedup_duplicates_initial','dedup_replaced','dedup_remaining',
    'dedup_extra_draws')
REUSE_FIELDS = ('dedup_reused','dedup_reused_reward_mean')


class ConditionalOLCO:
    def __init__(self, config, alphabet_size, device):
        self.config,self.device = config,device
        self.policy = make_policy(config,alphabet_size,device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=config.lr)
        replay = config.algorithm=='replay-ct-nll'
        self.replay_buffer = (EliteReplayBuffer(config.replay_pool_size,config.replay_capacity,config.replay_topk,
            selection=config.replay_selection,action_sizes=self.policy.action_sizes) if replay and config.replay_coef else None)
        classifier_type = PairwiseClassifierTeacher if config.classifier_type=='pairwise' else ClassifierTeacher
        action_sizes = self.policy.action_sizes or (alphabet_size,)*config.n
        self.classifier = classifier_type(config,action_sizes,device) if not replay else None
        schedules = {'retained-mass':RetainedMassMargin,'warmup-range':WarmupRangeMargin,'fixed':FixedMargin}
        self.margin_schedule = (schedules[config.transfer_margin_schedule](config) if self.replay_buffer is not None
                                and config.transfer_margin_schedule in schedules else None)
        self.population = self.generator_updates = 0
        self._rollout = self._behavior = None
        self.audit_evaluate = None
        # First measured fitness of every evaluated solution, keyed by solution; only kept with dedup.
        self.evaluated = {} if config.dedup_evaluations!='off' else None
        self._dedup_info = {}
        self._reuse = None
        # Anchor-conditioned improvement kernel K(x'|x) (kernel-mode distill or evaluate).
        self.kernel = ImprovementKernel(config,self.policy,device) if config.kernel_mode!='off' else None
        self.evaluate_kernel = config.kernel_mode=='evaluate'
        if self.evaluate_kernel:
            # Evaluate mode has no NLL teacher whose unevaluated endpoints could be audited.
            self.supports_teacher_audit = False
        self._kernel_split = None
        self._kernel_info = {}

    def rng(self, stream, device='cpu'):
        seed = (self.config.seed+104729*self.population+1000000007*stream)%(2**63-1)
        return torch.Generator(device=device).manual_seed(seed)

    def _duplicate_rows(self, X):
        """Rows of X repeating an evaluated solution or an earlier kept row, plus the kept keys."""
        taken,duplicates = set(),[]
        for index,key in enumerate(solution_keys(X)):
            if key in self.evaluated or key in taken:
                duplicates.append(index)
            else:
                taken.add(key)
        return duplicates,taken

    @torch.no_grad()
    def _set_reuse(self, behavior, proposals, latent):
        """reuse mode: proposals already in the archive join the update with their stored fitness.

        Each occurrence is kept, so the update sees what the behavior proposed; none costs an FE.
        """
        self._reuse = None
        if self.config.dedup_evaluations!='reuse':
            return
        keys = solution_keys(proposals)
        archived = [index for index,key in enumerate(keys) if key in self.evaluated]
        self._dedup_info['dedup_reused'] = len(archived)
        if archived:
            rows = torch.tensor(archived,device=proposals.device)
            X,z = proposals[rows],latent[rows.to(latent.device)]
            self._reuse = dict(X=X,latent=z,fitness=[self.evaluated[keys[index]] for index in archived],
                               old=behavior.action_logits(X,z).log_softmax(-1).detach())

    def _with_reused(self, X, rewards, latent, old):
        """Append reused archive proposals to the evaluated batch for the generator update only."""
        reuse,self._reuse = self._reuse,None
        if self.config.dedup_evaluations!='reuse':
            return X,rewards,latent,old
        if reuse is None:
            self._dedup_info['dedup_reused_reward_mean'] = None
            return X,rewards,latent,old
        fitness = torch.tensor(reuse['fitness'],dtype=rewards.dtype,device=rewards.device)
        self._dedup_info['dedup_reused_reward_mean'] = fitness.double().mean().item()
        return (torch.cat([X,reuse['X'].to(X.device)]),torch.cat([rewards,fitness]),
                torch.cat([latent,reuse['latent'].to(latent)]),torch.cat([old,reuse['old'].to(old)]))

    @torch.no_grad()
    def _fill_novel(self, behavior, X, latent, duplicates, taken):
        """Replace the given rows of X in place with fresh behavior draws that are unevaluated and new
        in the batch.

        Draws come in blocks of dedup_block_size and are taken in order, so a replaced row is a
        sample of the behavior restricted to novel solutions. Rows still duplicated after
        dedup_max_blocks blocks are kept and evaluated as they are.
        """
        config = self.config
        info = dict(self._dedup_info,dedup_archive_size=len(self.evaluated),
                    dedup_duplicates_initial=len(duplicates),dedup_extra_draws=0)
        pending = list(duplicates)
        if pending:
            sample_rng,latent_rng = self.rng(56,X.device),self.rng(57)
            d,block = latent.shape[1],config.dedup_block_size
            for _ in range(config.dedup_max_blocks):
                z = torch.randn(block,d,generator=latent_rng).to(latent) if d else latent.new_empty(block,0)
                draws = behavior.sample(z,generator=sample_rng)
                info['dedup_extra_draws'] += block
                for index,key in enumerate(solution_keys(draws)):
                    if key in self.evaluated or key in taken:
                        continue
                    taken.add(key)
                    row = pending.pop(0)
                    X[row] = draws[index]
                    if d:
                        latent[row] = z[index]
                    if not pending:
                        break
                if not pending:
                    break
        info.update(dedup_replaced=info['dedup_duplicates_initial']-len(pending),dedup_remaining=len(pending))
        self._dedup_info = info
        return X

    def _observe_evaluated(self, X, rewards):
        if self.evaluated is not None:
            for key,fitness in zip(solution_keys(X),rewards.detach().double().cpu().tolist(),strict=True):
                self.evaluated.setdefault(key,fitness)

    def _kernel_ready(self):
        """Evaluate mode spends kernel rows once the classifier has been fitted on the archive."""
        return (self.evaluate_kernel and self.classifier.mu0 is not None
                and bool(self.classifier.known_fitness))

    def sample_solutions(self, batch_size=None):
        count = self.config.batch_size if batch_size is None else batch_size
        self._kernel_split,self._kernel_info = None,{}
        kernel_rows = max(0,count-self.config.kernel_q_rows) if self._kernel_ready() else 0
        X,latent = self._sample_behavior(count-kernel_rows)
        if kernel_rows:
            X,latent = self._append_kernel_rows(X,latent,kernel_rows)
        with torch.no_grad():
            old = self._behavior.action_logits(X,latent).log_softmax(-1).detach()
        self._rollout = X,latent,old
        return X

    @torch.no_grad()
    def _append_kernel_rows(self, X, latent, count):
        """Evaluate mode: one K * score candidate per top-archive elite; rows without an unevaluated
        candidate are filled with fresh behavior draws, which then count as behavior rows."""
        elites = self.classifier.elite_solutions(count)
        anchors = elites[torch.arange(count)%len(elites)].to(X.device)
        taken = set(solution_keys(X))
        picks,rows,info = self.kernel.select(self.classifier,self._behavior,anchors,self.rng(61,X.device),taken)
        missing = count-len(picks)
        if missing:
            draws = self._behavior.sample(latent.new_empty(self.config.dedup_block_size,0),
                                          generator=self.rng(64,X.device))
            novel = []
            for index,key in enumerate(solution_keys(draws)):
                if key not in self.classifier.known_fitness and key not in taken:
                    taken.add(key)
                    novel.append(index)
            chosen = (novel+[index for index in range(len(draws)) if index not in novel])[:missing]
            X = torch.cat([X,draws[torch.tensor(chosen,device=X.device)]])
        behavior_rows = len(X)
        X = torch.cat([X,picks.to(X)])
        self._kernel_split = behavior_rows
        self._kernel_info = dict(info,kernel_anchor_fitness=[self.classifier.known_fitness[key]
                                                             for key in solution_keys(anchors[rows])])
        return X,latent.new_empty(len(X),0)

    def _sample_behavior(self, count):
        d = self.policy.conditioning_dim
        latent = (torch.randn(count,d,generator=self.rng(25)).to(self.device) if d else
                  next(self.policy.parameters()).new_empty(count,0))
        self._behavior = deepcopy(self.policy).eval().requires_grad_(False)
        X = self._behavior.sample(latent)
        if self.evaluated is not None:
            self._dedup_info = {}
            proposals,proposal_latent = X.clone(),latent.clone()
            duplicates,taken = self._duplicate_rows(X)
            X = self._fill_novel(self._behavior,X,latent,duplicates,taken)
            # Rows still duplicated after the block budget are evaluated, so they are not reused.
            replaced = torch.tensor(duplicates[:self._dedup_info['dedup_replaced']],dtype=torch.long)
            self._set_reuse(self._behavior,proposals[replaced.to(X.device)],proposal_latent[replaced.to(latent.device)])
        return X,latent

    def updateDistribution(self, X, rewards):
        if self._rollout is None or X is not self._rollout[0]:
            raise ValueError('Update requires the freshly sampled population')
        _,latent,old = self._rollout
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=self.config.lr)
        # Archive state (replay buffer, margins, classifier) only receives the evaluated rows.
        trained = self._with_reused(X,rewards,latent,old)
        if self.classifier is None:
            count,metrics = self._replay_update(*trained)
            if self.replay_buffer is not None:
                self.replay_buffer.add(X,rewards,latent,self.population)
            if isinstance(self.margin_schedule,(WarmupRangeMargin,FixedMargin)):
                self.margin_schedule.observe(rewards)
        elif self.config.algorithm=='sequential-ct-nll':
            update = self._kernel_evaluate_update if self.evaluate_kernel else self._sequential_update
            count,metrics = update(*trained)
            self.classifier.observe(X,rewards)
            if self.kernel is not None:
                metrics.update(self._train_kernel(X,rewards))
        else:
            count,metrics = self._teacher_update(*trained)
            self.classifier.observe(X,rewards)
        self._observe_evaluated(X,rewards)
        dedup,self._dedup_info = self._dedup_info,{}
        self.generator_updates += count
        self.population += 1
        self._rollout = self._behavior = None
        return {**metrics,**dedup,'generator_updates':self.generator_updates,
                'population_unique_fraction':len(X.unique(dim=0))/len(X)}

    def _replay_update(self, X, rewards, latent, old):
        config,buffer = self.config,self.replay_buffer
        started = perf_counter() if config.debug else None
        elites = buffer.select_elites() if buffer is not None else ()
        diagnostics = dict(replay_pool_size=len(buffer) if buffer is not None else 0,
                           replay_buffer_size=len(elites),transfer_valid_anchors=0,transfer_teacher_samples=0)
        archive = buffer.pool_solutions() if elites and config.transfer_density_lambda else None
        transfer = ConditionalTransferContext.prepare(rewards,latent,elites,config,self.rng(24),
            diagnostics,archive_solutions=archive,margin_schedule=self.margin_schedule)
        if transfer is not None:
            with torch.no_grad():
                transfer.old_nll = transfer.loss(self._behavior).item()
        status = ('active' if transfer is not None else 'disabled' if buffer is None
                  else 'no-valid-teacher' if elites else 'empty-archive')
        diagnostics.update(teacher_status=status,replay_enabled=transfer is not None,
            replay_batch_size=diagnostics['transfer_teacher_samples'] or 0,
            transfer_effective_coef=config.replay_coef if transfer is not None else 0.)
        if config.debug:
            diagnostics['replay_sampling_seconds'] = perf_counter()-started
        count,metrics = train_replay(self.policy,self.optimizer,X,rewards,latent,old,config,transfer,
                                   latent_rng=self.rng(48) if config.cross_training=='prior' else None,
                                   replay_latent_rng=self.rng(49) if config.replay_latent_sampling=='uniform-batch' else None)
        return count,{**diagnostics,**metrics}

    def _teacher_update(self, X, rewards, latent, old):
        config,classifier = self.config,self.classifier
        if config.classifier_type=='threshold':
            thresholds,metrics = classifier.thresholds(rewards)
        else:
            thresholds,metrics = None,{}
        metrics.update(classifier.fit(thresholds,self.rng(30),self.rng(34)))
        ready = metrics['transfer_classifier_ready']
        if ready:
            panel = SampledTeacherContext.prepare(classifier,self._behavior,X,thresholds,
                                                   self.rng(32,X.device),self.rng(39))
            metrics.update(panel.metrics)
            if len(panel.anchor_indices):
                count,actor = train_teacher(self.policy,self.optimizer,panel,X,latent,old,config,
                                            self.rng(33),self.rng(41),rewards)
                metrics.update(actor,teacher_status='active')
                if self.audit_evaluate is not None:
                    metrics.update(self._audit_teacher(panel,X,rewards,thresholds))
                return count,metrics
        metrics['teacher_status'] = 'no-valid-teacher' if ready else metrics['transfer_classifier_status']
        metrics['teacher_fallback'] = config.teacher_warmup_actor
        if config.teacher_warmup_actor=='fresh-ppo':
            count,actor = train_replay(self.policy,self.optimizer,X,rewards,latent,old,config,warmup=True)
        else:
            count,actor = 0,dict(policy_loss=0.,grad_norm=0.)
        return count,{**metrics,**actor}

    def _sequential_update(self, X, rewards, latent, old):
        config,classifier = self.config,self.classifier
        thresholds,metrics = classifier.thresholds(rewards) if config.classifier_type=='threshold' else (None,{})
        metrics['transfer_classifier_tau'] = classifier.margin
        if config.sequential_teacher=='classifier':
            metrics.update(classifier.fit(thresholds,self.rng(30),self.rng(34)))
        # Prior cross-training: PPO trains at fresh latents refreshed every latent-refresh-every
        # epochs (ratios and KL keep the generation-latent probabilities), as in replay-ct-nll.
        cross = config.cross_training=='prior'
        training_latents = [] if cross else None
        if config.kernel_skip_ppo:
            first,ppo = 0,dict(policy_loss=0.,grad_norm=0.)
        else:
            first,ppo = train_replay(self.policy,self.optimizer,X,rewards,latent,old,config,warmup=True,
                                     latent_rng=self.rng(48) if cross else None,latent_out=training_latents)
        # The proposal is the policy after PPO, frozen throughout the NLL phase.
        post_ppo = deepcopy(self.policy).eval().requires_grad_(False)
        ready = config.sequential_teacher=='empirical' or metrics['transfer_classifier_ready']
        if not ready:
            return first,{**metrics,**ppo,'teacher_status':'classifier-warmup',
                          'sequential_ppo_updates':first,'sequential_nll_updates':0}
        # Latent streams are drawn only when the policy is latent-conditioned, so
        # unconditional runs consume exactly the same random numbers as before.
        conditioning = self.policy.conditioning_dim
        latent_rng = self.rng(51) if conditioning else None
        if config.sequential_teacher=='empirical':
            panel = SampledTeacherContext.from_known_fitness(classifier,post_ppo,X,rewards,self.rng(32,X.device),
                                                             latent_rng=latent_rng)
        elif self.kernel is not None:
            # Distill mode: per-anchor candidates from K(x'|x_a) built on the post-PPO policy.
            panel = self.kernel.panel(classifier,post_ppo,X,self.rng(61,X.device))
        else:
            extras = config.teacher_perturb_candidates or config.teacher_best_neighbors
            panel = SampledTeacherContext.prepare(classifier,post_ppo,X,thresholds,
                                                   self.rng(32,X.device),self.rng(39),latent_rng=latent_rng,
                                                   extra_rng=self.rng(60) if extras else None)
        metrics.update(panel.metrics)
        if not len(panel.anchor_indices):
            return first,{**metrics,**ppo,'teacher_status':'no-valid-teacher',
                          'sequential_ppo_updates':first,'sequential_nll_updates':0}
        with torch.no_grad():
            reg_latent = (torch.randn(config.sequential_kl_samples,conditioning,generator=self.rng(52),
                                      dtype=latent.dtype).to(latent.device) if conditioning else
                          next(post_ppo.parameters()).new_empty(config.sequential_kl_samples,0))
            reg_solutions = post_ppo.sample(reg_latent,generator=self.rng(50,X.device))
            reg_old_logs = post_ppo.action_logits(reg_solutions,reg_latent).log_softmax(-1).detach().clone()
        second,nll = train_sequential_nll(self.policy,self.optimizer,panel,config,self.rng(33),
                                          reg_solutions,reg_old_logs,reg_latent=reg_latent,
                                          endpoint_latents=self._sequential_endpoint_latents(
                                              panel,latent,training_latents[0] if cross else None))
        if self.audit_evaluate is not None and config.sequential_teacher=='classifier':
            metrics.update(self._audit_teacher(panel,X,rewards,thresholds))
        return first+second,{**metrics,**ppo,**nll,
            'policy_loss':ppo['policy_loss']+nll['policy_loss'],
            'teacher_status':'active','sequential_ppo_updates':first,'sequential_nll_updates':second}

    def _kernel_evaluate_update(self, X, rewards, latent, old):
        """Evaluate mode: fit the classifier, then PPO on the behavior rows (or every evaluated row
        with kernel-ppo-rows all); no NLL phase. Kernel rows are scored against their anchors' fitness."""
        config,classifier = self.config,self.classifier
        metrics = dict(transfer_classifier_tau=classifier.margin)
        metrics.update(classifier.fit(None,self.rng(30),self.rng(34)))
        split = len(X) if self._kernel_split is None else self._kernel_split
        rows = slice(None) if config.kernel_ppo_rows=='all' else slice(0,split)
        count,ppo = train_replay(self.policy,self.optimizer,X[rows],rewards[rows],latent[rows],old[rows],config,
                                 warmup=True)
        info = dict(self._kernel_info)
        anchor_fitness = info.pop('kernel_anchor_fitness',None)
        if self._kernel_split is not None:
            kernel_rewards = rewards[split:].detach().double().cpu()
            reference = torch.tensor(anchor_fitness,dtype=torch.double)+classifier.margin
            info.update(kernel_ppo_rows=len(X) if config.kernel_ppo_rows=='all' else split,
                        kernel_improvement_rate=(kernel_rewards>reference).double().mean().item()
                        if len(kernel_rewards) else None,
                        kernel_batch_best_from_kernel=float(rewards.argmax().item()>=split))
        status = 'kernel-evaluate' if self._kernel_split is not None else (
            'classifier-warmup' if classifier.mu0 is None else 'kernel-behavior-only')
        return count,{**metrics,**ppo,**info,'teacher_status':status,
                      'sequential_ppo_updates':count,'sequential_nll_updates':0}

    def _train_kernel(self, X, rewards):
        """Archive the evaluated rows' verified improving pairs and train the kernel adapter on the
        current policy (frozen), whose post-update weights are the base of the next kernel draws."""
        if self.kernel.adapter is None:
            return {}
        target = self.kernel.target_distance(self.classifier)
        self.kernel._ensure_gamma(target)
        self.kernel.observe(X,rewards,self.rng(62))
        base = deepcopy(self.policy).eval().requires_grad_(False)
        return self.kernel.train(base,self.classifier.margin,self.rng(63))

    def _sequential_endpoint_latents(self, panel, latent, training=None):
        """Latent under which each sampled NLL endpoint is scored.

        anchor: endpoints drawn for anchor a are scored under the generation latent
        of a, so z_a learns the anchor-conditional teacher T(. | x_a).
        panel: each endpoint keeps the fresh latent that generated it from the
        post-PPO policy, i.e. distillation on the joint (z, x') teacher.
        training: endpoints of anchor a use a's final PPO cross-training latent.
        fresh: endpoints of anchor a share a new Gaussian latent, independent of both
        the generation and PPO training latents, redrawn every latent-refresh-every
        NLL steps.
        """
        config = self.config
        if not self.policy.conditioning_dim:
            return None
        mode = config.sequential_latent
        if mode=='panel':
            return lambda indices: panel.latents[indices.flatten().to(panel.latents.device)]
        rows = panel.anchor_indices.to(latent.device)
        if mode=='fresh':
            rng,state = self.rng(59),dict(step=0,anchors=None)

            def fresh(indices):
                if state['step']%config.latent_refresh_every==0:
                    state['anchors'] = torch.randn(len(rows),latent.shape[1],generator=rng,
                                                   dtype=latent.dtype).to(latent.device)
                state['step'] += 1
                return state['anchors'].repeat_interleave(indices.shape[1],0)
            return fresh
        source = training if mode=='training' else latent
        anchors = source[rows].detach()
        return lambda indices: anchors.repeat_interleave(indices.shape[1],0)

    @torch.no_grad()
    def _audit_teacher(self, panel, anchors, rewards, thresholds):
        indices = torch.multinomial(panel.weights,1,generator=self.rng(46))
        predicted = panel.scores.gather(1,indices)[:,0]>=.5
        fitness = self.audit_evaluate(panel.pool[indices[:,0].to(panel.pool.device)]).double()
        rows = panel.anchor_indices
        if thresholds is None:
            label = fitness>rewards[rows.to(rewards.device)].double()+self.classifier.margin
            endpoints = panel.pool[indices[:,0].to(panel.pool.device)]
            if self.config.classifier_distance_mode=='label':
                label = label&far_enough(endpoints,anchors[rows.to(anchors.device)].to(endpoints.device),
                                         self.classifier.min_distance).to(label.device)
        else:
            label = fitness>thresholds[rows.to(thresholds.device)].to(fitness.device)
        correct = (predicted==label.cpu()).sum().item()
        return dict(teacher_audit_pairs=len(label),teacher_audit_correct=correct,
                    teacher_audit_accuracy=correct/len(label),
                    teacher_audit_improvement_rate=label.double().mean().item(),
                    teacher_audit_oracle_evaluations=len(label))

    def checkpoint_state(self):
        state = dict(population=self.population)
        if self.classifier is not None:
            state['classifier_teacher'] = self.classifier.state_dict()
        if self.replay_buffer is not None:
            state['replay_buffer'] = self.replay_buffer.state_dict()
        if self.margin_schedule is not None:
            state['margin_schedule'] = self.margin_schedule.state_dict()
        if self.kernel is not None:
            state['improvement_kernel'] = self.kernel.state_dict()
        if self.evaluated is not None:
            keys = sorted(self.evaluated)
            state['dedup_evaluated_keys'] = keys
            if self.config.dedup_evaluations=='reuse':
                state['dedup_evaluated_fitness'] = [self.evaluated[key] for key in keys]
        return state

    def load_round_state(self, payload):
        saved = payload['resolved_config'].to_dict()
        current = self.config.to_dict()
        for key in ('out','device','threads','log_every','save_every','debug'):
            saved.pop(key,None)
            current.pop(key,None)
        if saved!=current:
            raise ValueError('Checkpoint training configuration does not match strategy')
        self.policy.load_state_dict(payload['policy'])
        self.optimizer.load_state_dict(deepcopy(payload['generator_optimizer']))
        if self.classifier is not None:
            self.classifier.load_state_dict(payload['classifier_teacher'])
        if self.kernel is not None:
            if 'improvement_kernel' not in payload:
                raise ValueError('Checkpoint is missing the improvement kernel state')
            self.kernel.load_state_dict(payload['improvement_kernel'])
        if self.replay_buffer is not None:
            self.replay_buffer.load_state_dict(payload['replay_buffer'])
        if self.margin_schedule is not None:
            if 'margin_schedule' in payload:
                self.margin_schedule.load_state_dict(payload['margin_schedule'])
            elif isinstance(self.margin_schedule,FixedMargin):
                self.margin_schedule.fe = payload['counter'].evaluations
            else:
                raise ValueError('Checkpoint is missing margin schedule state')
        if self.evaluated is not None:
            if 'dedup_evaluated_keys' not in payload:
                raise ValueError('Checkpoint is missing the deduplication archive')
            keys = payload['dedup_evaluated_keys']
            if self.config.dedup_evaluations=='reuse':
                if 'dedup_evaluated_fitness' not in payload:
                    raise ValueError('Checkpoint is missing the deduplication archive fitness')
                self.evaluated = dict(zip(keys,payload['dedup_evaluated_fitness'],strict=True))
            else:
                self.evaluated = dict.fromkeys(keys)
        self.population,self.generator_updates = payload['population'],payload['generator_updates']
        self._rollout = self._behavior = None
        self._dedup_info,self._reuse = {},None
        self._kernel_split,self._kernel_info = None,{}
        restore_rng_state(payload)
