"""Evaluated conditional teacher acquisition: acquisition-ppo and acquisition-nll.

Each round freezes the current policy as the behavior q_b, draws B unevaluated
anchors and one shared candidate panel from q_b, and selects exactly one
teacher endpoint per anchor from T(x'|x_a) ∝ q_b(x') s(x', x_a). Only these B
endpoints are evaluated (one FE each). The generator is then trained on the
evaluated endpoints alone, using signed ranks of their true fitness:

- acquisition-ppo: per-variable clipped surrogate with ratios against q_b on the
  endpoints' own prefixes. Endpoints are drawn from the teacher, not from q_b,
  so this is a teacher-guided off-policy clipped surrogate, not on-policy PPO;
  no inverse acquisition importance weights are applied.
- acquisition-nll: joint NLL weighted by exp(beta * percentile relative to the
  top evaluated archive fitness), normalized over the batch.

Both add the forward prefix KL(q_b || q_theta) on the same endpoints.
Anchors never enter any loss and are never evaluated.
"""
from copy import deepcopy
from types import SimpleNamespace

import torch

from utils.loss import fresh_actor_terms, fresh_prefix_kl, sampled_endpoint_nll
from utils.rewards import rank_advantages
from .classifier import solution_keys
from .classifier_panel import _uniform_solutions
from .improvement_teacher import SampledTeacherContext, joint_log_probs
from .strategy import ConditionalOLCO
from .trainer import _step


ACQUISITION_ALGORITHMS = ('acquisition-ppo','acquisition-nll')
ACQUISITION_FIELDS = (
    'acquisition_status','acquisition_update','acquisition_anchors','acquisition_valid_anchors',
    'acquisition_fallback_count','acquisition_selected_unique','acquisition_selected_novel_fraction',
    'acquisition_selected_score_mean','acquisition_selected_anchor_match_fraction',
    'acquisition_rank_weight_max','acquisition_rank_weight_ess',
    'acquisition_rank_reference_size','acquisition_rank_min','acquisition_rank_mean','acquisition_rank_max',
)


def normalized_archive_ranks(rewards, reference):
    """Fraction of reference fitness <= each endpoint; ties receive equal ranks."""
    values = rewards.detach().double()
    reference = reference.detach().to(device=values.device,dtype=values.dtype).sort().values
    if not len(reference):
        reference = values.sort().values
    return torch.searchsorted(reference,values,right=True).double()/len(reference)


def rank_nll_weights(rewards, reference, beta=10.):
    """Normalized exp(beta * archive percentile), computed stably."""
    return (beta*normalized_archive_ranks(rewards,reference)).softmax(0)


class AcquisitionOLCO(ConditionalOLCO):
    # Anchors are never evaluated, so pairwise teacher labels cannot be audited without extra FE.
    supports_teacher_audit = False

    def __init__(self, config, alphabet_size, device):
        if config.algorithm not in ACQUISITION_ALGORITHMS:
            raise ValueError('AcquisitionOLCO requires an acquisition algorithm')
        super().__init__(config,alphabet_size,device)

    def _empty_latent(self, count):
        return next(self.policy.parameters()).new_empty(count,0)

    def _acquisition_draw(self, behavior, count, generator):
        """The configured acquisition base supplies anchors, warmup and fallbacks."""
        if self.config.teacher_prior=='uniform':
            return _uniform_solutions(count,self.classifier.action_sizes,
                                      next(behavior.parameters()).device,generator)
        return behavior.sample(self._empty_latent(count),generator=generator)

    def _distinct_novel_picks(self, pool, order, count):
        """First `count` panel indices in `order` that are unevaluated and distinct; pads with
        duplicates (replaced later by fresh behavior draws) when the panel has too few."""
        picks,taken = [],set()
        for index,key in zip(order.tolist(),solution_keys(pool[order.to(pool.device)])):
            if key not in self.evaluated and key not in taken:
                taken.add(key)
                picks.append(index)
                if len(picks)==count:
                    break
        picks += order[:count-len(picks)].tolist()
        return torch.tensor(picks,dtype=torch.long)

    def _masked_teacher_picks(self, panel, rng):
        """One endpoint per valid anchor from the teacher restricted to unevaluated candidates not
        picked by an earlier anchor of this round; -1 when that restriction leaves no mass.

        Anchors draw in row order, so each later anchor samples its teacher conditioned on the
        solutions already acquired this round.
        """
        _,groups = torch.unique(panel.pool,dim=0,return_inverse=True)
        groups = groups.cpu()
        available = torch.tensor([key not in self.evaluated for key in solution_keys(panel.pool)])
        picks = torch.full((len(panel.weights),),-1,dtype=torch.long)
        for row,weights in enumerate(panel.weights):
            masked = weights.cpu()*available.to(weights.dtype)
            if masked.sum()>0:
                pick = torch.multinomial(masked,1,generator=rng).item()
                picks[row] = pick
                available &= groups!=groups[pick]
        return picks

    def sample_solutions(self, batch_size=None):
        count = self.config.batch_size if batch_size is None else batch_size
        # Fit on the archive of previously evaluated solutions only (needs autograd).
        metrics = self.classifier.fit(None,self.rng(30),self.rng(34))
        metrics['transfer_classifier_tau'] = self.classifier.margin
        with torch.no_grad():
            return self._acquire(count,metrics)

    def _acquire(self, count, metrics):
        config,classifier = self.config,self.classifier
        behavior = deepcopy(self.policy).eval().requires_grad_(False)
        device = next(behavior.parameters()).device
        size = config.teacher_candidates
        info = dict(acquisition_anchors=count,acquisition_fallback_count=0,
                    acquisition_selected_score_mean=None,acquisition_selected_anchor_match_fraction=None)
        dedup = self.evaluated is not None
        # reuse: the unrestricted selection is drawn first (as without dedup); its archived picks join
        # the update with stored fitness, and the evaluated picks come from an independent stream.
        reuse = config.dedup_evaluations=='reuse'
        proposals = None
        self._dedup_info = {}
        if not metrics['transfer_classifier_ready']:
            # Warmup: uniform selection from a behavior panel, without classifier scores or anchors.
            pool = self._acquisition_draw(behavior,size,self.rng(32,device))
            if reuse:
                proposals = pool[torch.randint(size,(count,),generator=self.rng(54)).to(device)]
            if dedup:
                picks = self._distinct_novel_picks(pool,torch.randperm(size,generator=self.rng(58 if reuse else 54)),count)
            else:
                picks = torch.randint(size,(count,),generator=self.rng(54))
            endpoints = pool[picks.to(device)]
            keys = solution_keys(pool)
            novel = torch.tensor([key not in classifier.known_fitness for key in keys])
            metrics.update(teacher_pool_draws=size,teacher_pool_unique=len(set(keys)),
                           teacher_archive_unique=len(classifier.known_fitness),
                           teacher_candidate_novel_fraction=novel.double().mean().item())
            info.update(acquisition_status='warmup',acquisition_valid_anchors=0,
                        acquisition_selected_novel_fraction=novel[picks].double().mean().item())
            anchors = source = None
        else:
            anchors = self._acquisition_draw(behavior,count,self.rng(53,device))
            panel = SampledTeacherContext.prepare(classifier,behavior,anchors,None,
                                                   self.rng(32,device),self.rng(39))
            metrics.update(panel.metrics)
            rows = panel.anchor_indices
            # Row i of the returned batch is the endpoint acquired for anchor i; -1 marks a fallback.
            source = torch.full((count,),-1,dtype=torch.long)
            endpoints = torch.empty_like(anchors)
            novel = torch.zeros(count,dtype=torch.bool)
            if len(rows):
                if reuse:
                    unrestricted = panel.sample_indices(1,self.rng(33))[:,0]
                    proposals = panel.pool[unrestricted.to(panel.pool.device)].to(device)
                if dedup:
                    # -1: every candidate with teacher mass is evaluated or already picked this round.
                    picks = self._masked_teacher_picks(panel,self.rng(58 if reuse else 33))
                    chosen = picks>=0
                else:
                    picks = panel.sample_indices(1,self.rng(33))[:,0]
                    chosen = torch.ones(len(rows),dtype=torch.bool)
                if chosen.any():
                    picked_rows,picked = rows[chosen],picks[chosen]
                    source[picked_rows] = picked
                    endpoints[picked_rows.to(device)] = panel.pool[picked.to(panel.pool.device)].to(device)
                    novel[picked_rows] = panel.novel[picked]
                    info['acquisition_selected_score_mean'] = panel.scores[chosen].gather(1,picked[:,None]).mean().item()
            missing = (source<0).nonzero(as_tuple=True)[0]
            if len(missing):
                fallback = self._acquisition_draw(behavior,len(missing),self.rng(55,device))
                endpoints[missing.to(device)] = fallback
                novel[missing] = torch.tensor([key not in classifier.known_fitness for key in solution_keys(fallback)])
            info.update(acquisition_status='classifier',acquisition_valid_anchors=len(rows),
                        acquisition_fallback_count=len(missing),
                        acquisition_selected_novel_fraction=novel.double().mean().item(),
                        acquisition_selected_anchor_match_fraction=(endpoints==anchors).all(1).double().mean().item())
        if dedup:
            if proposals is not None:
                self._set_reuse(behavior,proposals,self._empty_latent(len(proposals)))
            elif reuse:
                self._dedup_info['dedup_reused'] = 0
            # Panel picks are already novel and distinct; this replaces fallbacks and warmup padding.
            duplicates,taken = self._duplicate_rows(endpoints)
            sampler = (SimpleNamespace(sample=lambda latent,generator:
                       self._acquisition_draw(behavior,len(latent),generator))
                       if config.teacher_prior=='uniform' else behavior)
            endpoints = self._fill_novel(sampler,endpoints,self._empty_latent(count),duplicates,taken)
            info['acquisition_selected_novel_fraction'] = sum(
                key not in classifier.known_fitness for key in solution_keys(endpoints))/count
        info['acquisition_selected_unique'] = len(endpoints.unique(dim=0))
        old = behavior.action_logits(endpoints,self._empty_latent(count)).log_softmax(-1).detach()
        self._behavior = behavior
        self._rollout = endpoints,self._empty_latent(count),old
        self._acquisition = dict(metrics=metrics,info=info,anchors=anchors,source=source)
        return endpoints

    def updateDistribution(self, X, rewards):
        if self._rollout is None or X is not self._rollout[0]:
            raise ValueError('Update requires the freshly acquired teacher endpoints')
        _,latent,old = self._rollout
        acquired = self._acquisition
        metrics = {**acquired['metrics'],**acquired['info']}
        warmup = acquired['info']['acquisition_status']=='warmup'
        self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=self.config.lr)
        trained = self._with_reused(X,rewards.to(X.device),latent,old)
        if warmup and self.config.acquisition_warmup_update=='skip':
            count,update = 0,dict(policy_loss=0.,grad_norm=0.)
            metrics.update(acquisition_update='skipped',teacher_status='acquisition-warmup')
        else:
            count,update = self._train(*trained)
            metrics.update(acquisition_update='trained',
                           teacher_status='acquisition-warmup' if warmup else 'active')
        self.classifier.observe(X,rewards)
        self._observe_evaluated(X,rewards)
        dedup,self._dedup_info = self._dedup_info,{}
        self.generator_updates += count
        self.population += 1
        self._rollout = self._behavior = self._acquisition = None
        return {**metrics,**update,**dedup,'generator_updates':self.generator_updates,
                'population_unique_fraction':len(X.unique(dim=0))/len(X)}

    def _train(self, X, rewards, latent, old):
        config = self.config
        advantages = rank_advantages(rewards)
        dimension = X.shape[1]
        ppo = config.algorithm=='acquisition-ppo'
        weights = None
        if not ppo:
            # History excludes the current evaluated batch until after this update.
            elite = sorted(self.classifier.known_fitness.values(),reverse=True)[:config.acquisition_nll_reference_size]
            reference = rewards.new_tensor(elite)
            ranks = normalized_archive_ranks(rewards,reference)
            weights = rank_nll_weights(rewards,reference,config.acquisition_nll_beta)

        def losses():
            live = self.policy.action_logits(X,latent).log_softmax(-1)
            kl = fresh_prefix_kl(live,old,sum_variables=False)
            if ppo:
                actor,entropy,ratio,clip_fraction = fresh_actor_terms(live,old,X,advantages,
                    config.ppo_clip if config.surrogate_clipping=='on' else None,config.ppo_entropy_coef)
                objective = actor-config.ppo_entropy_coef*entropy if config.ppo_entropy_coef else actor
                return objective,kl,dict(actor=actor,entropy=entropy,ratio=ratio,clip_fraction=clip_fraction)
            log_probs = joint_log_probs(self.policy,X,latent)
            nll = (weights.to(log_probs.dtype)*-log_probs).sum()/dimension
            return nll,kl,dict(nll=nll)

        with torch.no_grad():
            before = losses()[0].item()
        norm = torch.zeros(())
        for _ in range(config.ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            objective,kl,_ = losses()
            norm = _step(objective+config.ppo_kl_coef*kl,self.policy,self.optimizer,config.grad_clip)
        with torch.no_grad():
            objective,kl,parts = losses()
        result = dict(policy_loss=objective.item()+config.ppo_kl_coef*kl.item(),grad_norm=norm.item(),
                      kl=kl.item(),kl_penalty=config.ppo_kl_coef*kl.item())
        if ppo:
            ratio = parts['ratio']
            result.update(ppo_actor_loss=parts['actor'].item(),fresh_actor_weighted=parts['actor'].item(),
                          fresh_policy_loss=result['policy_loss'],ppo_entropy=parts['entropy'].item(),
                          entropy_bonus=config.ppo_entropy_coef*parts['entropy'].item(),
                          ppo_clip_fraction=parts['clip_fraction'].item(),ratio_mean=ratio.mean().item(),
                          ratio_max=ratio.max().item())
        else:
            # Unweighted endpoint NLL, for comparison with the rank-weighted objective.
            uniform = sampled_endpoint_nll(joint_log_probs(self.policy,X,latent).detach(),dimension=dimension)
            result.update(transfer_nll_before=before,transfer_nll_after=objective.item(),
                          transfer_loss_weighted=objective.item(),teacher_nll_joint_after=uniform.item(),
                          acquisition_rank_reference_size=len(reference) or len(rewards),
                          acquisition_rank_min=ranks.min().item(),acquisition_rank_mean=ranks.mean().item(),
                          acquisition_rank_max=ranks.max().item(),acquisition_rank_weight_max=weights.max().item(),
                          acquisition_rank_weight_ess=(1/weights.square().sum()).item())
        return config.ppo_epochs,result
