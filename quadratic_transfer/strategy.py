"""QACT population lifecycle: sequential-ct-nll with a structural second phase."""
from copy import deepcopy
from time import perf_counter

import torch

from conditional_transfer.improvement_teacher import SampledTeacherContext
from conditional_transfer.strategy import ConditionalOLCO
from conditional_transfer.trainer import train_replay
from .structure import CubeBank, difference_summary
from .trainer import PrefixKL, train_qact_nll


# Dedicated random streams. Existing OLCO streams (24-49) are never reused, so
# turning the structural term on or off leaves every original stream intact.
KL_PREFIX_STREAM = 60
BANK_MIX_STREAM = 61
BANK_UNIFORM_STREAM = 62
BANK_POLICY_STREAM = 63
BANK_TRIPLE_STREAM = 64
CUBE_SUBSET_STREAM = 65


def skipped_quadratic_metrics(config):
    return dict(quadratic_bank_size=0,quadratic_cubes_per_step=config.quadratic_cubes_per_step,
                quadratic_active_steps=0,quadratic_extra_likelihood_evaluations=0,
                quadratic_extra_oracle_evaluations=0)


class QuadraticConditionalOLCO(ConditionalOLCO):
    def __init__(self, config, alphabet_size, device):
        if config.algorithm!='sequential-ct-nll':
            raise ValueError('QACT requires the sequential-ct-nll reference lifecycle')
        super().__init__(config,alphabet_size,device)
        self.bank = None

    def build_bank(self, reference):
        device = next(reference.parameters()).device
        config = self.config
        return CubeBank.build(reference,config.quadratic_bank_size,config.quadratic_uniform_mix,
            config.likelihood_chunk_size,mix_rng=self.rng(BANK_MIX_STREAM),
            uniform_rng=self.rng(BANK_UNIFORM_STREAM),policy_rng=self.rng(BANK_POLICY_STREAM,device),
            triple_rng=self.rng(BANK_TRIPLE_STREAM))

    def _sequential_update(self, X, rewards, latent, old):
        config,classifier = self.config,self.classifier
        thresholds,metrics = classifier.thresholds(rewards) if config.classifier_type=='threshold' else (None,{})
        metrics['transfer_classifier_tau'] = classifier.margin
        metrics.update(skipped_quadratic_metrics(config))
        self.bank = None
        if config.sequential_teacher=='classifier':
            metrics.update(classifier.fit(thresholds,self.rng(30),self.rng(34)))
        # Phase I is the unchanged fresh PPO + prefix-KL update.
        first,ppo = train_replay(self.policy,self.optimizer,X,rewards,latent,old,config,warmup=True)
        # q_s: the post-PPO policy, frozen for the panel, the KL reference and the cube bank.
        post_ppo = deepcopy(self.policy).eval().requires_grad_(False)
        ready = config.sequential_teacher=='empirical' or metrics['transfer_classifier_ready']
        if not ready:
            return first,{**metrics,**ppo,'teacher_status':'classifier-warmup',
                          'sequential_ppo_updates':first,'sequential_nll_updates':0}
        if config.sequential_teacher=='empirical':
            panel = SampledTeacherContext.from_known_fitness(classifier,post_ppo,X,rewards,self.rng(32,X.device))
        else:
            panel = SampledTeacherContext.prepare(classifier,post_ppo,X,thresholds,
                                                   self.rng(32,X.device),self.rng(39))
        metrics.update(panel.metrics)
        if not len(panel.anchor_indices):
            return first,{**metrics,**ppo,'teacher_status':'no-valid-teacher',
                          'sequential_ppo_updates':first,'sequential_nll_updates':0}
        prefix_kl = None
        if config.nll_kl_enabled:
            prefixes = post_ppo.sample(latent.new_empty(config.sequential_kl_samples,0),
                                       generator=self.rng(KL_PREFIX_STREAM,X.device))
            prefix_kl = PrefixKL(post_ppo,prefixes)
        structural = {}
        if config.structural_enabled:
            started = perf_counter()
            self.bank = self.build_bank(post_ppo)
            before = self.bank.log_prob_mixed_differences(self.policy,config.likelihood_chunk_size)
            structural.update(quadratic_bank_size=len(self.bank),
                              quadratic_bank_uniform_count=int(self.bank.uniform.sum()),
                              quadratic_reference_seconds=perf_counter()-started,
                              **difference_summary(before,'quadratic_logq_mixed_diff_before'))
        second,nll = train_qact_nll(self.policy,self.optimizer,panel,config,self.rng(33),prefix_kl=prefix_kl,
            bank=self.bank,subset_rng=self.rng(CUBE_SUBSET_STREAM) if self.bank is not None else None)
        if self.bank is not None:
            after = self.bank.log_prob_mixed_differences(self.policy,config.likelihood_chunk_size)
            structural.update(difference_summary(after,'quadratic_logq_mixed_diff_after'))
            # Reference cache (8C) plus the two fixed-bank log q diagnostics (2 x 8C).
            nll['quadratic_extra_likelihood_evaluations'] += 3*self.bank.vertices.shape[0]*self.bank.vertices.shape[1]
        if self.audit_evaluate is not None and config.sequential_teacher=='classifier':
            metrics.update(self._audit_teacher(panel,X,rewards,thresholds))
        return first+second,{**metrics,**ppo,**structural,**nll,
            'policy_loss':ppo['policy_loss']+nll['policy_loss'],'quadratic_extra_oracle_evaluations':0,
            'teacher_status':'active','sequential_ppo_updates':first,'sequential_nll_updates':second}
