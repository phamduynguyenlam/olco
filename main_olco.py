"""Configuration and CLI for the two OLCO training algorithms."""
import argparse
from dataclasses import asdict, dataclass, fields
import math

from benchmarks.catalog import resolve_instance_source


POLICY_ARCH = 'continuous-ar'
ACQUISITION_ALGORITHMS = ('acquisition-ppo','acquisition-nll')


@dataclass
class Config:
    algorithm: str = 'replay-ct-nll'
    problem: str = 'qubo'
    n: int = 128
    epistasis: int = 5
    bot_k: int = 5
    bot_modes: int = 4
    instance: str | None = None
    instance_path: str | None = None
    instance_seed: int = 123
    latent_dim: int = 0
    generation_order: str = 'natural'
    cross_training: str = 'none'
    latent_refresh_every: int = 5
    replay_latent_sampling: str = 'anchor'
    hidden: int | None = None
    layers: int | None = None
    embedding_dim: int = 16
    likelihood_chunk_size: int = 64
    budget: int = 10000
    batch_size: int = 10
    ppo_epochs: int = 50
    lr: float = .001
    ppo_uniform_mix: float = .01
    ppo_clip: float = .2
    ppo_kl_coef: float = 1.
    ppo_entropy_coef: float = 0.
    surrogate_clipping: str = 'on'
    fresh_ppo_coef: float = 1.
    reward: str = 'rank'
    utility_scale: float = 200.
    grad_clip: float = 10.
    debug: bool = False
    replay_pool_size: int = 512
    replay_capacity: int = 128
    replay_topk: int = 64
    replay_selection: str = 'top'
    replay_temperature: float = .5
    replay_coef: float = 1.
    transfer_teacher_normalization: str = 'rank'
    transfer_density_lambda: float = 0.
    transfer_density_bandwidth: float = 4.
    transfer_margin_schedule: str = 'auto'
    transfer_margin_retain: float = .8
    transfer_margin_anchor_fraction: float = .8
    transfer_margin_rise: float = .2
    transfer_margin_warmup_fe: int = 200
    margin_start_fraction: float = .05
    margin_end_fraction: float = .01
    margin_floor: float = 1e-8
    margin_mode: str = 'positive'
    margin_negative_start_fe: int = 2000
    transfer_delta: float = 0.
    transfer_samples: int = 2
    classifier_type: str | None = None
    classifier_hidden: int = 128
    classifier_steps: int = 50
    classifier_batch_size: int = 128
    classifier_lr: float = .001
    classifier_warmup_fe: int = 200
    classifier_signal: str = 'fitness'
    classifier_rank_window: int = 512
    classifier_rank_rho: float = .05
    classifier_rank_kappa: float = .5
    classifier_margin_schedule: str = 'auto'
    classifier_min_distance: int = 0
    classifier_distance_mode: str = 'label'
    classifier_distance_schedule: str = 'fixed'
    classifier_distance_step_fraction: float = .02
    classifier_distance_max_fraction: float = .25
    classifier_distance_fe_fraction: float = .02
    classifier_distance_stall_fe: int = 300
    classifier_distance_panel_quantile: float = 0.
    teacher_perturb_candidates: int = 0
    teacher_best_neighbors: bool = False
    kernel_mode: str = 'off'
    kernel_train: str = 'archive'
    kernel_rank: int = 8
    kernel_candidates: int = 32
    kernel_distance: int = 0
    kernel_steps: int = 50
    kernel_lr: float = .001
    kernel_batch_size: int = 128
    kernel_q_rows: int = 5
    kernel_ppo_rows: str = 'behavior'
    kernel_skip_ppo: bool = False
    teacher_prior: str | None = None
    teacher_proposal: str | None = None
    teacher_uniform_prob: float = .1
    teacher_score_transform: str | None = None
    teacher_score_power: float | None = None
    teacher_prob_floor: float | None = None
    teacher_candidates: int = 128
    teacher_warmup_actor: str = 'fresh-ppo'
    teacher_audit: bool = True
    sequential_teacher: str = 'classifier'
    sequential_kl_samples: int = 10
    teacher_prior_temperature: float = 1.
    sequential_latent: str = 'anchor'
    acquisition_warmup_update: str = 'skip'
    acquisition_nll_beta: float = 10.
    acquisition_nll_reference_size: int = 128
    dedup_evaluations: str = 'off'
    dedup_block_size: int = 128
    dedup_max_blocks: int = 4
    seed: int = 0
    device: str = 'auto'
    log_every: int = 1
    save_every: int = 100
    out: str | None = None
    threads: int = 1
    sequential_nll_epochs: int = 20

    def __post_init__(self):
        if self.sequential_nll_epochs is None:
            self.sequential_nll_epochs = self.ppo_epochs
        compact = ('replay-ct-nll','classifier-ct-nll','sequential-ct-nll',*ACQUISITION_ALGORITHMS)
        if self.hidden is None:
            self.hidden = 20 if self.algorithm in compact else 64
        if self.layers is None:
            self.layers = 1 if self.algorithm in compact else 2
        if self.instance is None:
            self.instance = '1' if self.problem=='qubo' and self.instance_source!='generated' else '0'
        if self.teacher_prior is None:
            self.teacher_prior = 'behavior'
        if self.teacher_proposal is None:
            self.teacher_proposal = 'behavior'
        if self.classifier_type is None:
            self.classifier_type = ('pairwise' if self.algorithm in ('classifier-ct-nll','sequential-ct-nll',
                                                                     *ACQUISITION_ALGORITHMS) else 'threshold')
        if self.teacher_score_transform is None:
            self.teacher_score_transform = 'exponential' if self.algorithm in ('classifier-ct-nll','sequential-ct-nll') else 'identity'
        if self.teacher_score_power is None:
            if self.teacher_score_transform=='exponential':
                self.teacher_score_power = 5. if self.algorithm=='sequential-ct-nll' else 10.
            else:
                self.teacher_score_power = 1.
        if self.teacher_prob_floor is None:
            self.teacher_prob_floor = (.0001 if self.classifier_type=='threshold' else 0.) if self.algorithm=='teacher-nll' else 0.
        if self.transfer_margin_schedule=='auto':
            self.transfer_margin_schedule = 'fixed' if self.transfer_delta else 'warmup-range'
        if self.classifier_margin_schedule=='auto':
            self.classifier_margin_schedule = 'fixed' if self.transfer_delta else 'warmup-range'

    @property
    def instance_source(self):
        return resolve_instance_source(self)

    @property
    def conditioned(self):
        """The policy takes a per-row conditioning vector: a latent, order keys, or both."""
        return self.latent_dim>0 or self.generation_order=='random'

    def validate(self):
        if not math.isfinite(self.acquisition_nll_beta) or self.acquisition_nll_beta<0:
            raise ValueError('acquisition-nll-beta must be finite and nonnegative')
        if type(self.acquisition_nll_reference_size) is not int or self.acquisition_nll_reference_size<1:
            raise ValueError('acquisition-nll-reference-size must be positive')
        if self.algorithm!='acquisition-nll' and (self.acquisition_nll_beta!=10. or self.acquisition_nll_reference_size!=128):
            raise ValueError('acquisition-nll weight options require acquisition-nll')
        if self.classifier_distance_mode not in ('label','train-filter'):
            raise ValueError('Invalid classifier-distance-mode')
        if self.classifier_distance_mode=='train-filter' and not (
                self.classifier_type=='pairwise' and self.classifier_signal=='fitness'
                and self.classifier_min_distance>0 and self.classifier_distance_schedule=='fixed'
                and not self.classifier_distance_panel_quantile
                and self.algorithm!='replay-ct-nll'
                and (self.algorithm!='sequential-ct-nll' or self.sequential_teacher=='classifier')):
            raise ValueError('train-filter requires a pairwise fitness classifier with fixed positive min distance')
        if (isinstance(self.teacher_prior_temperature,bool) or not isinstance(self.teacher_prior_temperature,(int,float))
                or not math.isfinite(self.teacher_prior_temperature) or not 0<self.teacher_prior_temperature<=1):
            raise ValueError('teacher-prior-temperature must lie in (0, 1]')
        if self.teacher_prior_temperature!=1 and self.algorithm!='sequential-ct-nll':
            raise ValueError('teacher-prior-temperature below 1 requires sequential-ct-nll')
        if type(self.margin_negative_start_fe) is not int or self.margin_negative_start_fe<0:
            raise ValueError('margin-negative-start-fe must be nonnegative')
        if (not all(math.isfinite(x) for x in (self.margin_start_fraction,self.margin_end_fraction,self.margin_floor))
                or not 0 < self.margin_end_fraction <= self.margin_start_fraction or self.margin_floor<0):
            raise ValueError('Invalid positive margin scale')
        if self.transfer_margin_warmup_fe<0:
            raise ValueError('Margin warmup FE must be nonnegative')
        if self.transfer_margin_schedule=='warmup-range' and self.transfer_delta:
            raise ValueError('Use fixed replay margin schedule with nonzero transfer delta')
        if self.acquisition_warmup_update!='skip' and self.algorithm not in ACQUISITION_ALGORITHMS:
            raise ValueError('acquisition-warmup-update applies only to acquisition algorithms')
        if self.generation_order=='random' and self.algorithm!='sequential-ct-nll':
            raise ValueError('Random generation order is implemented for sequential-ct-nll')
        if self.sequential_latent!='anchor' and (self.algorithm!='sequential-ct-nll' or not self.conditioned):
            raise ValueError('Non-anchor sequential latents require sequential-ct-nll with positive latent-dim '
                             'or random generation order')
        if self.sequential_latent=='training' and self.cross_training!='prior':
            raise ValueError('Training sequential latents require --cross-training prior')
        if self.algorithm=='sequential-ct-nll' and self.conditioned and self.teacher_prior_temperature!=1:
            raise ValueError('teacher-prior-temperature below 1 needs the marginal post-PPO density; '
                             'use --latent-dim 0 and natural generation order')
        if self.replay_latent_sampling=='uniform-batch' and (self.algorithm!='replay-ct-nll' or self.latent_dim<1):
            raise ValueError('Uniform batch replay latents require replay-ct-nll and positive latent-dim')
        if self.cross_training=='prior' and not (
                (self.algorithm=='replay-ct-nll' and self.latent_dim>=1)
                or (self.algorithm=='sequential-ct-nll' and self.conditioned)):
            raise ValueError('Prior cross-training requires replay-ct-nll with positive latent-dim, or '
                             'sequential-ct-nll with positive latent-dim or random generation order')
        if (not math.isfinite(self.classifier_distance_panel_quantile)
                or not 0<=self.classifier_distance_panel_quantile<=1):
            raise ValueError('classifier-distance-panel-quantile must lie in [0, 1]')
        if self.classifier_distance_panel_quantile and not (
                self.classifier_type=='pairwise' and self.algorithm=='sequential-ct-nll'
                and self.sequential_teacher=='classifier'
                and (self.classifier_min_distance or self.classifier_distance_schedule=='adaptive')):
            raise ValueError('classifier-distance-panel-quantile caps a minimum distance; it needs '
                             'sequential-ct-nll with the pairwise classifier teacher and a minimum distance')
        if type(self.teacher_perturb_candidates) is not int or self.teacher_perturb_candidates<0:
            raise ValueError('teacher-perturb-candidates must be a nonnegative integer')
        if (self.teacher_perturb_candidates or self.teacher_best_neighbors) and not (
                self.algorithm=='sequential-ct-nll' and self.sequential_teacher=='classifier'
                and self.classifier_type=='pairwise'):
            raise ValueError('Perturbation and best-neighbour candidates require sequential-ct-nll with the '
                             'pairwise classifier teacher')
        if (self.teacher_perturb_candidates or self.teacher_best_neighbors) and self.sequential_latent=='panel':
            raise ValueError('Added panel candidates have no generating latent; use a non-panel sequential latent')
        if self.latent_refresh_every<1:
            raise ValueError('latent-refresh-every must be positive')
        if type(self.classifier_min_distance) is not int or not 0<=self.classifier_min_distance<=self.n:
            raise ValueError('classifier-min-distance must be an integer in [0, n]')
        if self.classifier_min_distance and (self.algorithm=='replay-ct-nll' or self.classifier_type!='pairwise'):
            raise ValueError('classifier-min-distance requires a pairwise classifier')
        if self.classifier_distance_schedule=='adaptive':
            if self.algorithm=='replay-ct-nll' or self.classifier_type!='pairwise':
                raise ValueError('Adaptive classifier distance requires a pairwise classifier')
            if self.classifier_min_distance:
                raise ValueError('Adaptive classifier distance sets D itself; leave classifier-min-distance at 0')
            fractions = (self.classifier_distance_step_fraction,self.classifier_distance_max_fraction,
                         self.classifier_distance_fe_fraction)
            if (not all(math.isfinite(x) and 0<=x<=1 for x in fractions) or self.classifier_distance_step_fraction<=0
                    or self.classifier_distance_max_fraction<=0):
                raise ValueError('Adaptive distance fractions must lie in [0, 1], with positive step and max')
            if type(self.classifier_distance_stall_fe) is not int or self.classifier_distance_stall_fe<1:
                raise ValueError('classifier-distance-stall-fe must be a positive integer')
        if type(self.dedup_max_blocks) is not int or self.dedup_max_blocks<0:
            raise ValueError('dedup-max-blocks must be a nonnegative integer')
        for name, choices in CHOICES.items():
            if getattr(self,name) not in choices:
                raise ValueError(f'{name} must be one of {choices}')
        for name in ('n','hidden','layers','embedding_dim','likelihood_chunk_size','budget','batch_size',
                     'ppo_epochs','sequential_nll_epochs','log_every','save_every','threads',
                     'transfer_samples','sequential_kl_samples','dedup_block_size'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('lr','utility_scale'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name)<=0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('ppo_kl_coef','ppo_entropy_coef','fresh_ppo_coef','replay_coef','grad_clip','transfer_delta'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name)<0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not 0<self.ppo_uniform_mix<1 or not 0<self.ppo_clip<1 or self.latent_dim<0:
            raise ValueError('Invalid PPO mix, clip, or latent dimension')
        if not 0<=self.seed<2**32 or not 0<=self.instance_seed<2**32:
            raise ValueError('Seeds must lie in [0, 2**32)')
        if self.problem in ('nk','nk3') and not 0<=self.epistasis<self.n:
            raise ValueError('NK epistasis must satisfy 0 <= K < n')
        if self.problem=='nasbench101' and (self.n!=26 or str(self.instance)!='0'):
            raise ValueError('NAS-Bench-101 requires --n 26 and instance 0')
        if self.problem=='bot' and (self.bot_k<2 or self.n%self.bot_k or self.bot_modes<1):
            raise ValueError('BoT requires n divisible by bot-k >= 2 and positive bot-modes')
        if self.algorithm=='replay-ct-nll':
            if not self.replay_pool_size>=self.replay_capacity>=1:
                raise ValueError('Replay requires pool size >= capacity >= 1')
            if self.replay_selection=='diverse' and not self.replay_capacity>=self.replay_topk>=1:
                raise ValueError('Diverse replay requires capacity >= topk >= 1')
            for name in ('replay_temperature','transfer_density_bandwidth','transfer_density_lambda'):
                value = getattr(self,name)
                if not math.isfinite(value) or value<0 or (name!='transfer_density_lambda' and value==0):
                    raise ValueError(f'Invalid {name}')
            if self.transfer_margin_schedule=='retained-mass' and (
                self.transfer_delta or self.transfer_margin_warmup_fe<0 or not all(0<x<=1 for x in
                    (self.transfer_margin_retain,self.transfer_margin_anchor_fraction,self.transfer_margin_rise))):
                raise ValueError('Invalid retained-mass margin settings')
        else:
            if self.latent_dim and self.algorithm!='sequential-ct-nll':
                raise ValueError('Classifier teacher requires --latent-dim 0 outside sequential-ct-nll')
            if self.algorithm=='sequential-ct-nll' and (self.teacher_prior!='behavior' or self.teacher_proposal!='behavior'):
                raise ValueError('Sequential teacher samples from the post-PPO policy; prior and proposal must be behavior')
            if self.algorithm in ACQUISITION_ALGORITHMS:
                if self.teacher_prior!=self.teacher_proposal or self.teacher_prior not in ('behavior','uniform'):
                    raise ValueError('Acquisition prior and proposal must match: both behavior or both uniform')
                if self.classifier_type!='pairwise':
                    raise ValueError('Acquisition scores anchor-candidate pairs; use --classifier-type pairwise')
                if self.reward!='rank':
                    raise ValueError('Acquisition updates use signed ranks of true endpoint fitness')
            if self.algorithm=='sequential-ct-nll' and self.replay_coef<=0:
                raise ValueError('Sequential NLL requires positive replay-coef')
            if self.algorithm=='classifier-ct-nll' and self.teacher_warmup_actor!='fresh-ppo':
                raise ValueError('classifier-ct-nll keeps fresh PPO during classifier warmup')
            if self.classifier_type=='pairwise' and self.classifier_signal!='fitness':
                raise ValueError('Pairwise classifier uses raw-fitness labels')
            if self.classifier_margin_schedule=='warmup-range' and self.transfer_delta:
                raise ValueError('Use fixed classifier margin schedule with a nonzero transfer delta')
            if self.classifier_signal=='rank' and (self.transfer_delta or self.classifier_rank_window<1 or
                    not all(0<=x<=1 for x in (self.classifier_rank_rho,self.classifier_rank_kappa))):
                raise ValueError('Invalid classifier rank settings')
            if min(self.classifier_hidden,self.classifier_steps,self.classifier_batch_size,self.teacher_candidates)<1:
                raise ValueError('Classifier sizes, steps and candidate count must be positive')
            if self.classifier_warmup_fe<0 or not math.isfinite(self.classifier_lr) or self.classifier_lr<=0:
                raise ValueError('Invalid classifier warmup or learning rate')
            if not 0<=self.teacher_prob_floor<=1 or not math.isfinite(self.teacher_score_power) or self.teacher_score_power<=0:
                raise ValueError('Invalid teacher probability floor or score exponent')
            if self.teacher_proposal=='mixture' and not 0<self.teacher_uniform_prob<1:
                raise ValueError('Mixture proposal requires uniform probability in (0, 1)')
        self._validate_kernel()
        return self

    def _validate_kernel(self):
        if self.kernel_mode=='off':
            changed = [name for name,default in KERNEL_DEFAULTS.items() if getattr(self,name)!=default]
            if changed:
                raise ValueError('Kernel options need --kernel-mode distill or evaluate: '+', '.join(changed))
            return
        if (self.algorithm!='sequential-ct-nll' or self.sequential_teacher!='classifier'
                or self.classifier_type!='pairwise'):
            raise ValueError('The improvement kernel requires sequential-ct-nll with the pairwise classifier teacher')
        if self.conditioned or self.cross_training!='none':
            raise ValueError('The improvement kernel conditions on the anchor; use --latent-dim 0, natural '
                             'generation order and no cross-training')
        if self.problem not in ('qubo','nk','bot'):
            raise ValueError('The improvement kernel copies binary anchor bits')
        if (self.teacher_prior_temperature!=1 or self.teacher_perturb_candidates or self.teacher_best_neighbors
                or self.classifier_distance_panel_quantile):
            raise ValueError('Kernel candidates replace the behavior panel; prior tempering, panel extras and the '
                             'panel distance cap do not apply')
        for name in ('kernel_rank','kernel_candidates','kernel_steps','kernel_batch_size','kernel_q_rows'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('kernel_distance',):
            if type(getattr(self,name)) is not int or not 0<=getattr(self,name)<=self.n:
                raise ValueError(f'{name} must be an integer in [0, n] (0 = automatic)')
        if not math.isfinite(self.kernel_lr) or self.kernel_lr<=0:
            raise ValueError('kernel-lr must be finite and positive')
        if self.kernel_mode=='evaluate':
            if self.kernel_skip_ppo:
                raise ValueError('kernel-skip-ppo requires --kernel-mode distill')
            if not self.kernel_q_rows<self.batch_size:
                raise ValueError('kernel-q-rows must leave at least one kernel row in the batch')
            if self.dedup_evaluations=='reuse':
                raise ValueError('Kernel evaluation selects unevaluated candidates; use --dedup-evaluations off or archive')
        elif self.kernel_q_rows!=KERNEL_DEFAULTS['kernel_q_rows'] or self.kernel_ppo_rows!='behavior':
            raise ValueError('kernel-q-rows and kernel-ppo-rows apply to --kernel-mode evaluate')

    def to_dict(self):
        settings = asdict(self)
        if self.algorithm!='acquisition-nll':
            settings.pop('acquisition_nll_beta')
            settings.pop('acquisition_nll_reference_size')
        if self.kernel_mode=='off':
            # Off: keep earlier run tags and checkpoint configs unchanged.
            for name in KERNEL_DEFAULTS:
                settings.pop(name)
        else:
            if not self.kernel_skip_ppo:
                settings.pop('kernel_skip_ppo')
            if self.kernel_train=='none':
                for name in ('kernel_rank','kernel_steps','kernel_lr','kernel_batch_size'):
                    settings.pop(name)
            if self.kernel_mode!='evaluate':
                settings.pop('kernel_q_rows')
                settings.pop('kernel_ppo_rows')
            else:
                # PPO only: no NLL phase, no NLL-phase KL samples, no endpoint draws, no teacher audit.
                for name in ('sequential_nll_epochs','sequential_kl_samples','transfer_samples','teacher_audit'):
                    settings.pop(name)
        if self.cross_training=='none' and self.sequential_latent!='fresh':
            settings.pop('latent_refresh_every')
        if self.algorithm=='replay-ct-nll':
            for name in tuple(settings):
                if name.startswith(('teacher_','classifier_')):
                    settings.pop(name)
            if self.replay_selection=='top':
                settings.pop('replay_topk')
            if not self.transfer_density_lambda:
                settings.pop('transfer_density_bandwidth')
            if self.transfer_margin_schedule!='retained-mass':
                for name in ('transfer_margin_retain','transfer_margin_anchor_fraction','transfer_margin_rise'):
                    settings.pop(name)
            if self.transfer_margin_schedule=='fixed':
                settings.pop('transfer_margin_warmup_fe')
        else:
            for name in tuple(settings):
                if (name.startswith(('replay_','transfer_density_','transfer_margin_'))
                        and not (self.algorithm in ('classifier-ct-nll','sequential-ct-nll') and name=='replay_coef')) or name in (
                        'transfer_teacher_normalization',):
                    settings.pop(name)
            if self.algorithm=='teacher-nll':
                settings.pop('fresh_ppo_coef')
            if self.teacher_proposal!='mixture':
                settings.pop('teacher_uniform_prob')
            if self.teacher_score_transform=='identity':
                settings.pop('teacher_score_power')
            if self.teacher_prior_temperature==1:
                # Untempered target: keep earlier run tags and checkpoint configs unchanged.
                settings.pop('teacher_prior_temperature')
            if self.classifier_signal!='rank':
                for name in ('classifier_rank_window','classifier_rank_rho','classifier_rank_kappa'):
                    settings.pop(name)
            if not self.classifier_min_distance:
                # Off: keep earlier run tags and checkpoint configs unchanged.
                settings.pop('classifier_min_distance')
            if self.classifier_distance_schedule=='fixed':
                for name in ('classifier_distance_schedule','classifier_distance_step_fraction',
                             'classifier_distance_max_fraction','classifier_distance_fe_fraction',
                             'classifier_distance_stall_fe'):
                    settings.pop(name)
            if self.teacher_warmup_actor=='skip' and self.algorithm=='teacher-nll':
                for name in ('ppo_clip','ppo_entropy_coef','surrogate_clipping','reward','utility_scale'):
                    settings.pop(name)
        if self.algorithm in ACQUISITION_ALGORITHMS:
            # One endpoint per anchor, no audit, no separate fresh actor or replay coefficient.
            for name in ('transfer_samples','teacher_warmup_actor','teacher_audit','fresh_ppo_coef',
                         'teacher_uniform_prob'):
                settings.pop(name,None)
            if self.algorithm=='acquisition-nll':
                for name in ('ppo_clip','surrogate_clipping','ppo_entropy_coef'):
                    settings.pop(name,None)
        else:
            settings.pop('acquisition_warmup_update')
        if self.algorithm!='sequential-ct-nll' or not self.conditioned:
            # Only latent- or order-conditioned sequential runs choose endpoint latents.
            settings.pop('sequential_latent')
        if self.classifier_distance_mode=='label':
            settings.pop('classifier_distance_mode',None)
        if self.generation_order=='natural':
            # Off: keep earlier run tags and checkpoint configs unchanged.
            settings.pop('generation_order')
        for name,default in (('classifier_distance_panel_quantile',0.),('teacher_perturb_candidates',0),
                             ('teacher_best_neighbors',False)):
            if getattr(self,name)==default:
                settings.pop(name,None)
        if self.algorithm!='sequential-ct-nll':
            settings.pop('sequential_teacher')
            settings.pop('sequential_kl_samples',None)
            settings.pop('sequential_nll_epochs',None)
        if self.dedup_evaluations=='off':
            # Without deduplication, keep earlier run tags and checkpoint configs unchanged.
            for name in ('dedup_evaluations','dedup_block_size','dedup_max_blocks'):
                settings.pop(name)
        if settings.get('reward')!='raw':
            settings.pop('utility_scale',None)
        if self.problem!='bot':
            settings.pop('bot_k')
            settings.pop('bot_modes')
        return settings


KERNEL_DEFAULTS = dict(kernel_mode='off',kernel_train='archive',kernel_rank=8,kernel_candidates=32,
                       kernel_distance=0,kernel_steps=50,kernel_lr=.001,kernel_batch_size=128,
                       kernel_q_rows=5,kernel_ppo_rows='behavior',kernel_skip_ppo=False)


CHOICES = {
    'classifier_distance_mode': ('label','train-filter'),
    'kernel_mode': ('off','distill','evaluate'),
    'kernel_train': ('none','archive'),
    'kernel_ppo_rows': ('behavior','all'),
    'margin_mode': ('positive','zero','negative-after-fe'),
    'replay_latent_sampling': ('anchor','uniform-batch'),
    'cross_training': ('none','prior'),
    'generation_order': ('natural','random'),
    'algorithm': ('replay-ct-nll','teacher-nll','classifier-ct-nll','sequential-ct-nll',*ACQUISITION_ALGORITHMS),
    'acquisition_warmup_update': ('skip','train'),
    'dedup_evaluations': ('off','archive','reuse'),
    'classifier_distance_schedule': ('fixed','adaptive'),
    'sequential_teacher': ('classifier','empirical'),
    'sequential_latent': ('anchor','panel','training','fresh'),
    'problem': ('qubo','nk','nk3','bot','nasbench101'),
    'surrogate_clipping': ('on','off'),
    'reward': ('rank','raw'),
    'replay_selection': ('top','diverse'),
    'transfer_teacher_normalization': ('rank','elite-zscore','raw'),
    'transfer_margin_schedule': ('auto','fixed','retained-mass','warmup-range'),
    'classifier_type': ('threshold','pairwise'),
    'classifier_signal': ('fitness','rank'),
    'classifier_margin_schedule': ('auto','warmup-range','fixed'),
    'teacher_prior': ('behavior','uniform'),
    'teacher_proposal': ('behavior','uniform','mixture'),
    'teacher_score_transform': ('identity','power','exponential'),
    'teacher_warmup_actor': ('fresh-ppo','skip'),
}


def parser():
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False,
                                  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for field in fields(Config):
        flag = '--'+field.name.replace('_','-')
        if isinstance(field.default,bool):
            cli.add_argument(flag,action=argparse.BooleanOptionalAction,default=field.default)
            continue
        kind = int if field.name in ('hidden','layers','sequential_nll_epochs') else float if field.name in ('teacher_score_power','teacher_prob_floor','teacher_prior_temperature') else (
            str if field.default is None else type(field.default))
        cli.add_argument(flag,type=kind,default=field.default,choices=CHOICES.get(field.name))
    return cli
