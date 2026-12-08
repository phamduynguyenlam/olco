"""Configuration for same-generation conditional transfer."""
import argparse
from dataclasses import asdict, dataclass, fields
import math

from benchmarks.catalog import resolve_instance_source


# Retain the recorded objective name for historical conditional-transfer artifacts.
OBJECTIVE = 'continuous-posterior-ppo-replay'
PAIRWISE_OBJECTIVE = 'pairwise-policy-improvement'
EXPERT_OBJECTIVE = 'expert-ppo'
TEACHER_OBJECTIVE = 'teacher-improvement'
REPLAY_VARIANT = 'conditional-transfer'
POLICY_ARCH = 'continuous-ar'


@dataclass
class Config:
    problem: str = 'qubo'
    n: int = 128
    epistasis: int = 5
    bot_k: int = 5
    bot_modes: int = 4
    instance: str | None = None
    instance_path: str | None = None
    instance_seed: int = 123
    training_objective: str = 'conditional-transfer'
    actor_objective: str = 'hybrid'
    teacher_order: str = 'natural'
    teacher_prior: str | None = None
    teacher_evaluation: str = 'synthetic'
    pairwise_source: str = 'fresh'
    value_expert_lr: float = .1
    gate_expert_lr: float = .1
    latent_dim: int = 0
    history_context: bool = False
    history_window: int = 16
    history_hidden: int = 32
    history_dim: int = 16
    fresh_ppo_coef: float = 1.
    surrogate_clipping: str = 'auto'
    utility_scale: float = 200.
    ppo_kl_coef: float | None = None
    ppo_clip: float = .2
    ppo_entropy_coef: float = 0.
    ppo_uniform_mix: float = .01
    replay_pool_size: int = 512
    replay_capacity: int = 128
    replay_topk: int = 64
    replay_selection: str = 'top'
    replay_temperature: float = .5
    replay_coef: float = 1.
    transfer_weight: str = 'fixed'
    transfer_teacher: str = 'empirical'
    transfer_teacher_normalization: str | None = None
    transfer_density_lambda: float = 0.
    transfer_density_bandwidth: float = 4.
    classifier_hidden: int = 128
    classifier_steps: int = 50
    classifier_batch_size: int = 128
    classifier_lr: float = .001
    classifier_warmup_fe: int = 200
    classifier_signal: str = 'fitness'
    classifier_rank_window: int = 512
    classifier_rank_rho: float = .05
    classifier_rank_kappa: float = .5
    teacher_uniform_prob: float = .1
    teacher_candidates: int | None = None
    teacher_actor_samples: int = 256
    teacher_prob_floor: float = .0001
    teacher_score_power: float | None = None
    teacher_score_transform: str = 'auto'
    acquisition_sampler: str = 'panel'
    acquisition_max_blocks: int = 8
    variational_proposal_uniform_prob: float = .1
    variational_proposal: str = 'auto'
    variational_refreshes: int = 4
    variational_steps_per_refresh: int = 5
    teacher_warmup_actor: str = 'fresh-ppo'
    transfer_grad_ratio: float = .25
    transfer_delta: float = 0.
    classifier_margin_schedule: str = 'auto'
    transfer_margin_schedule: str = 'fixed'
    transfer_margin_retain: float = .8
    transfer_margin_anchor_fraction: float = .8
    transfer_margin_rise: float = .2
    transfer_margin_warmup_fe: int = 200
    transfer_samples: int | None = None
    transfer_loss: str = 'nll'
    transfer_eta: float = .1
    transfer_scale_mode: str = 'recent-std'
    transfer_scale_window: int = 512
    transfer_scale_eps: float = 1e-8
    transfer_scale_fallback: float = 1.
    transfer_scale: float | None = None
    ppo_epochs: int = 50
    hidden: int = 64
    layers: int = 2
    embedding_dim: int = 16
    likelihood_chunk_size: int = 128
    budget: int = 10000
    batch_size: int = 10
    lr: float | None = None
    reward: str = 'auto'
    grad_clip: float = 10.
    seed: int = 0
    device: str = 'auto'
    log_every: int = 1
    save_every: int = 10
    out: str | None = None
    threads: int = 1

    def __post_init__(self):
        if self.teacher_prior is None:
            self.teacher_prior = 'uniform' if self.uses_variational_nll else 'behavior'
        if self.uses_variational_nll and self.variational_proposal=='auto':
            self.variational_proposal = 'behavior' if self.teacher_prior=='behavior' else 'snapshot-mixture'
        if self.lr is None:
            self.lr = .0001 if self.uses_variational_nll else .001
        if self.teacher_score_transform=='auto':
            self.teacher_score_transform = 'exponential' if (self.uses_acquisition_ppo or self.uses_variational_nll) else 'power'
        if self.teacher_score_power is None:
            self.teacher_score_power = (10. if self.uses_variational_nll else
                                        100. if self.teacher_score_transform=='exponential' else 1.)
        if self.classifier_margin_schedule=='auto':
            self.classifier_margin_schedule = 'fixed' if self.transfer_delta else 'warmup-range'
        if self.transfer_teacher_normalization is None:
            self.transfer_teacher_normalization = 'elite-zscore' if self.uses_empirical_teacher_ppo else 'rank'
        if self.ppo_kl_coef is None:
            self.ppo_kl_coef = 0. if self.training_objective==EXPERT_OBJECTIVE else 1.
        if self.transfer_samples is None:
            self.transfer_samples = 1 if self.teacher_evaluation=='verified' else 2
        if self.teacher_candidates is None:
            self.teacher_candidates = 128 if self.uses_sampled_teacher else 64
        if self.instance is None:
            self.instance = '1' if self.problem=='qubo' and self.instance_source!='generated' else '0'

    @property
    def instance_source(self):
        return resolve_instance_source(self)

    @property
    def trainer_objective_id(self):
        if self.uses_variational_nll:
            return 'variational-nll-v1'
        if self.uses_acquisition_ppo:
            return 'acquisition-ppo-v1'
        if self.uses_empirical_teacher_ppo:
            return 'teacher-ppo-empirical-v1'
        if self.teacher_order=='random':
            return 'teacher-nll-random-order-v3'
        if self.actor_objective=='teacher-nll':
            return 'teacher-nll-v3'
        if self.uses_teacher_actor:
            return f'{self.actor_objective}-v2'
        if self.uses_hybrid_classifier:
            return ('hybrid-classifier-verified-nll-v1' if self.teacher_evaluation=='verified'
                    else 'hybrid-classifier-sampled-nll-v1')
        if self.training_objective=='pairwise':
            return f'{PAIRWISE_OBJECTIVE}-v1'
        if self.training_objective==EXPERT_OBJECTIVE:
            return f'{EXPERT_OBJECTIVE}-v1'
        return f'conditional-transfer-{self.transfer_loss}-v1'

    @property
    def uses_fitness_scale(self):
        return (self.training_objective=='pairwise' or
                (self.training_objective=='conditional-transfer' and self.transfer_loss=='relative'))

    @property
    def uses_replay_buffer(self):
        if self.uses_empirical_teacher_ppo:
            return True
        if self.uses_teacher_actor or self.training_objective==EXPERT_OBJECTIVE:
            return False
        if self.training_objective=='pairwise':
            return self.pairwise_source=='fresh-replay'
        return self.replay_coef>0

    @property
    def replay_variant(self):
        if self.uses_empirical_teacher_ppo:
            return 'evaluated-elite-teacher'
        if self.uses_teacher_actor or self.training_objective==EXPERT_OBJECTIVE:
            return 'none'
        if self.training_objective=='pairwise':
            return 'evaluated-elite-pairs' if self.uses_replay_buffer else 'none'
        return REPLAY_VARIANT

    @property
    def uses_teacher_actor(self):
        return self.actor_objective!='hybrid'

    @property
    def uses_acquisition_ppo(self):
        return self.actor_objective=='acquisition-ppo'

    @property
    def uses_variational_nll(self):
        return self.actor_objective=='variational-nll'

    @property
    def uses_empirical_teacher_ppo(self):
        return self.actor_objective=='teacher-ppo' and self.transfer_teacher=='empirical'

    @property
    def uses_hybrid_classifier(self):
        return (self.training_objective=='conditional-transfer' and self.actor_objective=='hybrid'
                and self.transfer_teacher=='classifier')

    @property
    def uses_sampled_teacher(self):
        return self.uses_hybrid_classifier or self.actor_objective in ('teacher-nll','variational-nll')

    @property
    def resolved_surrogate_clipping(self):
        if self.training_objective=='pairwise':
            return 'off'
        return 'on' if self.surrogate_clipping=='auto' else self.surrogate_clipping

    @property
    def resolved_reward(self):
        if self.training_objective=='pairwise':
            return 'raw'
        return 'rank' if self.reward=='auto' else self.reward

    def validate(self):
        if self.transfer_teacher=='classifier' and self.classifier_margin_schedule=='warmup-range' and self.transfer_delta:
            raise ValueError('Use --classifier-margin-schedule fixed with a nonzero --transfer-delta')
        if self.history_context and (self.actor_objective!='teacher-nll' or
                                     min(self.history_window,self.history_hidden,self.history_dim)<1):
            raise ValueError('OLCO history context requires teacher-NLL and positive history dimensions')
        for field, options in CHOICES.items():
            if getattr(self,field) not in options:
                raise ValueError(f'{field} must be one of {options}')
        for name in ('n','ppo_epochs','hidden','layers','embedding_dim','likelihood_chunk_size',
                     'budget','batch_size','log_every','save_every','threads','transfer_scale_window'):
            if getattr(self,name)<1:
                raise ValueError(f'{name} must be positive')
        if self.latent_dim<0:
            raise ValueError('latent_dim must be nonnegative')
        for name in ('lr','utility_scale','replay_temperature','transfer_eta','transfer_scale_eps',
                     'transfer_scale_fallback','transfer_density_bandwidth'):
            value = getattr(self,name)
            if not math.isfinite(value) or value<=0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('grad_clip','ppo_kl_coef','ppo_entropy_coef','fresh_ppo_coef','replay_coef','transfer_delta',
                     'transfer_density_lambda'):
            value = getattr(self,name)
            if not math.isfinite(value) or value<0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not 0<self.ppo_uniform_mix<1:
            raise ValueError('Uniform mixture must be in (0,1)')
        pairwise = self.training_objective=='pairwise'
        experts = self.training_objective==EXPERT_OBJECTIVE
        if experts:
            if (self.uses_teacher_actor or self.transfer_teacher!='empirical' or self.fresh_ppo_coef!=1
                    or self.transfer_loss!='nll' or self.transfer_margin_schedule!='fixed'
                    or self.reward not in ('auto','rank')):
                raise ValueError('Expert PPO uses fresh signed-rank PPO and requires the default teacher settings')
            if not all(math.isfinite(x) and x>=0 for x in (self.value_expert_lr,self.gate_expert_lr)):
                raise ValueError('Expert learning rates must be finite and nonnegative')
        if self.classifier_signal=='rank':
            if pairwise or self.transfer_teacher!='classifier':
                raise ValueError('Rank classifier signal requires a classifier teacher')
            if self.transfer_delta!=0:
                raise ValueError('Rank classifier signal requires --transfer-delta 0')
            if type(self.classifier_rank_window) is not int or self.classifier_rank_window<1:
                raise ValueError('classifier-rank-window must be a positive integer')
            if not all(0<=x<=1 for x in (self.classifier_rank_rho,self.classifier_rank_kappa)):
                raise ValueError('Classifier rank rho and kappa must lie in [0,1]')
        if self.teacher_prior=='uniform' and not self.uses_sampled_teacher:
            raise ValueError('--teacher-prior uniform requires a sampled classifier teacher')
        if self.teacher_evaluation=='verified':
            if not self.uses_hybrid_classifier:
                raise ValueError('--teacher-evaluation verified requires hybrid classifier NLL')
            if self.transfer_samples!=1:
                raise ValueError('Verified teacher evaluation requires exactly one endpoint per anchor')
        if self.uses_hybrid_classifier and self.latent_dim!=0:
            raise ValueError('Hybrid sampled classifier teacher requires --latent-dim 0')
        if self.transfer_teacher=='classifier' and not 0<self.teacher_prob_floor<=1:
            raise ValueError('teacher-prob-floor must lie in (0,1]')
        if not math.isfinite(self.teacher_score_power) or self.teacher_score_power<=0:
            raise ValueError('teacher-score-power must be finite and positive')
        if self.teacher_score_transform=='exponential' and not (self.uses_acquisition_ppo or self.uses_variational_nll):
            raise ValueError('Exponential teacher scores require acquisition PPO or variational NLL')
        if self.uses_variational_nll:
            if (self.transfer_teacher,self.teacher_score_transform,self.classifier_signal,
                self.teacher_warmup_actor)!=('classifier','exponential','fitness','fresh-ppo'):
                raise ValueError('Variational NLL requires a pairwise classifier, exponential scores and fresh-PPO warmup')
            if not 0<=self.variational_proposal_uniform_prob<=1 or min(
                    self.variational_refreshes,self.variational_steps_per_refresh)<1:
                raise ValueError('Variational NLL requires positive refresh counts and uniform proposal probability in [0,1]')
        if self.acquisition_max_blocks<1:
            raise ValueError('acquisition-max-blocks must be positive')
        if self.acquisition_sampler=='rejection' and (
                not self.uses_acquisition_ppo or self.teacher_score_transform!='exponential'):
            raise ValueError('Rejection sampling requires acquisition PPO with exponential teacher scores')
        if self.teacher_score_power!=1 and not (self.uses_acquisition_ppo or self.uses_sampled_teacher):
            raise ValueError('Nondefault teacher-score-power requires acquisition PPO or a sampled classifier NLL teacher')
        if self.teacher_order=='random' and self.actor_objective!='teacher-nll':
            raise ValueError('--teacher-order random requires --actor-objective teacher-nll')
        if self.uses_acquisition_ppo:
            if (self.transfer_teacher!='classifier' or self.teacher_prior!='behavior'
                    or self.classifier_signal!='fitness' or self.reward not in ('auto','rank')
                    or self.teacher_warmup_actor!='fresh-ppo'):
                raise ValueError('Acquisition PPO requires classifier teacher, behavior prior, fitness labels, rank reward and fresh-PPO warmup')
        if self.uses_teacher_actor:
            if pairwise or self.latent_dim!=0:
                raise ValueError('Teacher actors require --training-objective conditional-transfer and --latent-dim 0')
            if ((self.transfer_loss,self.transfer_weight)!=('nll','fixed')
                    or self.actor_objective=='teacher-nll' and self.transfer_teacher!='classifier'):
                raise ValueError('Teacher actors require --transfer-loss nll and fixed weighting; teacher-NLL requires a classifier')
            if (self.fresh_ppo_coef,self.replay_coef,self.ppo_entropy_coef)!=(1.,1.,0.):
                raise ValueError('Teacher actors require fresh-ppo-coef=1, replay-coef=1 and ppo-entropy-coef=0')
            if self.actor_objective=='teacher-ppo' and (
                    type(self.teacher_actor_samples) is not int or self.teacher_actor_samples<1):
                raise ValueError('teacher-actor-samples must be a positive integer for teacher-PPO')
        if pairwise and self.latent_dim!=0:
            raise ValueError('Pairwise joint likelihood requires --latent-dim 0')
        if not pairwise and self.pairwise_source!='fresh':
            raise ValueError('--pairwise-source fresh-replay requires --training-objective pairwise')
        uses_ppo = not pairwise and (self.actor_objective!='teacher-nll' or self.teacher_warmup_actor=='fresh-ppo')
        if uses_ppo and self.resolved_surrogate_clipping=='on' and not 0<self.ppo_clip<1:
            raise ValueError('Enabled PPO clipping epsilon must be in (0,1)')
        if not pairwise and self.fresh_ppo_coef==0 and self.replay_coef==0:
            raise ValueError('Disabling fresh PPO requires a positive replay-coef')
        if not pairwise and self.fresh_ppo_coef!=1 and self.transfer_weight!='fixed':
            raise ValueError('Changing fresh-ppo-coef requires --transfer-weight fixed')
        if not pairwise and self.transfer_margin_schedule=='retained-mass':
            if self.transfer_teacher!='empirical' or self.transfer_delta!=0:
                raise ValueError('retained-mass requires --transfer-teacher empirical and --transfer-delta 0')
            if self.transfer_margin_warmup_fe<0 or not all(0<value<=1 for value in (
                    self.transfer_margin_retain,self.transfer_margin_anchor_fraction,self.transfer_margin_rise)):
                raise ValueError('Margin warmup must be nonnegative and margin fractions must be in (0,1]')
        if not pairwise and self.transfer_teacher=='classifier':
            if self.transfer_density_lambda>0:
                raise ValueError('Inverse-density weighting requires --transfer-teacher empirical')
            if self.transfer_loss!='nll':
                raise ValueError('Classifier teacher requires --transfer-loss nll; synthetic endpoints have no true fitness gap')
            if min(self.classifier_hidden,self.classifier_steps,self.classifier_batch_size,self.teacher_candidates)<1:
                raise ValueError('Classifier dimensions, steps, batch size and candidate count must be positive')
            if self.classifier_warmup_fe<0 or not math.isfinite(self.classifier_lr) or self.classifier_lr<=0:
                raise ValueError('Classifier warmup must be nonnegative and learning rate finite and positive')
            if self.actor_objective=='teacher-ppo' and not 0<=self.teacher_uniform_prob<=1:
                raise ValueError('Teacher-PPO uniform proposal probability must be in [0,1]')
        if not 0<self.transfer_grad_ratio<1:
            raise ValueError('transfer-grad-ratio must be finite and in (0,1)')
        if type(self.transfer_samples) is not int or self.transfer_samples<0:
            raise ValueError('transfer-samples must be nonnegative')
        if self.uses_sampled_teacher and self.transfer_samples==0:
            raise ValueError('Sampled classifier teacher requires --transfer-samples to be a positive integer')
        if not self.replay_pool_size>=self.replay_capacity>=1:
            raise ValueError('Replay requires pool size >= capacity >= 1')
        if self.replay_selection=='diverse' and not self.replay_capacity>=self.replay_topk>=1:
            raise ValueError('Replay requires pool size >= capacity >= topk >= 1')
        if self.uses_fitness_scale and self.transfer_scale_mode=='fixed':
            if self.transfer_scale is None or not math.isfinite(self.transfer_scale) or self.transfer_scale<=0:
                raise ValueError('Fixed relative or pairwise scale requires positive --transfer-scale')
        elif self.transfer_scale is not None:
            raise ValueError('--transfer-scale only applies to relative or pairwise loss with fixed scale')
        if not 0<=self.seed<2**32:
            raise ValueError('seed must lie in [0,2**32)')
        if self.problem in ('nk','nk3') and not 0<=self.epistasis<self.n:
            raise ValueError('NK epistasis must satisfy 0 <= K < n')
        if self.problem=='bot':
            from benchmarks.bot import validate_shape
            validate_shape(self.n,self.bot_k,self.bot_modes)
        if self.problem=='nasbench101' and (self.n!=26 or str(self.instance)!='0'):
            raise ValueError('NAS-Bench-101 requires --n 26 and instance 0')
        return self

    def to_dict(self):
        saved = {**asdict(self),'reward':self.resolved_reward,
                 'surrogate_clipping':self.resolved_surrogate_clipping}
        if self.uses_sampled_teacher:
            saved.pop('teacher_actor_samples')
            saved.pop('teacher_uniform_prob')
        else:
            saved.pop('teacher_prior')
        if self.uses_empirical_teacher_ppo:
            saved.pop('teacher_uniform_prob')
        if self.uses_acquisition_ppo:
            for key in ('teacher_uniform_prob','teacher_actor_samples','transfer_samples'):
                saved.pop(key)
        elif not self.uses_sampled_teacher or self.teacher_score_power==1:
            saved.pop('teacher_score_power')
        if not (self.uses_acquisition_ppo or self.uses_variational_nll):
            saved.pop('teacher_score_transform')
        if not self.uses_variational_nll:
            for key in ('variational_proposal','variational_proposal_uniform_prob','variational_refreshes','variational_steps_per_refresh'):
                saved.pop(key)
        if self.acquisition_sampler=='panel':
            saved.pop('acquisition_sampler')
            saved.pop('acquisition_max_blocks')
        if self.classifier_signal=='fitness':
            for key in ('classifier_signal','classifier_rank_window','classifier_rank_rho','classifier_rank_kappa'):
                saved.pop(key)
        if self.teacher_evaluation=='synthetic':
            saved.pop('teacher_evaluation')
        if self.training_objective!=EXPERT_OBJECTIVE:
            saved.pop('value_expert_lr')
            saved.pop('gate_expert_lr')
        return saved


CHOICES = {
    'teacher_evaluation': ('synthetic','verified'),
    'classifier_margin_schedule': ('auto','warmup-range','fixed'),
    'teacher_score_transform': ('auto','power','exponential'),
    'acquisition_sampler': ('panel','rejection'),
    'classifier_signal': ('fitness','rank'),
    'teacher_prior': ('behavior','uniform'),
    'variational_proposal': ('auto','behavior','snapshot-mixture'),
    'teacher_order': ('natural','random'),
    'training_objective': ('conditional-transfer','pairwise',EXPERT_OBJECTIVE),
    'actor_objective': ('hybrid','teacher-nll','teacher-ppo','acquisition-ppo','variational-nll'),
    'teacher_warmup_actor': ('fresh-ppo','skip'),
    'pairwise_source': ('fresh','fresh-replay'),
    'problem': ('qubo','nk','nk3','bot','nasbench101'),
    'reward': ('auto','rank','raw'),
    'surrogate_clipping': ('auto','on','off'),
    'replay_selection': ('top','diverse'),
    'transfer_weight': ('fixed','grad'),
    'transfer_teacher': ('empirical','classifier'),
    'transfer_margin_schedule': ('fixed','retained-mass'),
    'transfer_teacher_normalization': ('rank','elite-zscore','raw'),
    'transfer_loss': ('nll','relative'),
    'transfer_scale_mode': ('recent-std','fixed'),
}

HELP = {
    'teacher_evaluation': 'Hybrid only: evaluate one teacher endpoint per behavior sample and train NLL on confirmed improvements',
    'classifier_signal': 'Raw fitness margin or archive percentile margin for classifier thresholds',
    'classifier_rank_window': 'Number of prior evaluation attempts in the rank reference window',
    'classifier_rank_rho': 'Maximum classifier percentile increase on the [0,1] scale',
    'classifier_rank_kappa': 'Fraction of remaining percentile headroom allowed as margin',
    'teacher_prior': 'Teacher target prior for variational NLL; candidate pool prior for other sampled teachers',
    'variational_proposal': 'Variational candidate source (default behavior for behavior targets; snapshot-mixture otherwise)',
    'teacher_order': 'Natural order or independent uniform generation and teacher-NLL orders',
    'training_objective': 'Conditional transfer, joint pairwise policy improvement, or two-expert mixture PPO',
    'value_expert_lr': 'Per-round statistical action-table learning rate',
    'gate_expert_lr': 'Per-round expert gate learning rate',
    'actor_objective': 'Hybrid transfer, teacher joint NLL, or teacher joint PPO',
    'teacher_actor_samples': 'Independent behavior draws for the teacher-PPO actor only',
    'teacher_score_power': 'Positive beta for teacher score weighting (100 for exponential, 1 for power)',
    'teacher_score_transform': 'Acquisition PPO weighting transform (default exponential)',
    'teacher_prob_floor': 'Positive additive smoothing mass for classifier event probabilities',
    'teacher_warmup_actor': 'Update rule before the classifier is ready',
    'pairwise_source': 'All fresh pairs, optionally with one past elite draw per fresh solution',
    'n': 'Problem dimension',
    'epistasis': 'PUBOi type or NK neighborhood size K',
    'bot_k': 'Best-of-Traps block size',
    'bot_modes': 'Number of Best-of-Traps components',
    'instance': 'Instance ID in the benchmark catalog',
    'instance_path': 'Override the bundled instance with a local file or directory',
    'instance_seed': 'Benchmark seed independent of the training seed for generated shapes',
    'latent_dim': 'Gaussian latent dimension (default 0 disables latent conditioning)',
    'fresh_ppo_coef': 'Fresh PPO weight (0 trains only on eligible transfers)',
    'surrogate_clipping': 'PPO clipping (auto enables it)',
    'utility_scale': 'Raw-fitness leave-one-out advantage scale',
    'ppo_kl_coef': 'Old-to-live KL coefficient (defaults to 0 for expert PPO and 1 otherwise)',
    'ppo_clip': 'PPO ratio clipping epsilon',
    'ppo_entropy_coef': 'Entropy bonus coefficient',
    'ppo_uniform_mix': 'Uniform action mass (default 0.01)',
    'replay_pool_size': 'Maximum number of unique past candidates',
    'replay_capacity': 'Maximum elite view size',
    'replay_topk': 'Mandatory highest-fitness entries in the diverse replay view',
    'replay_selection': 'Top fitness (default) or fitness core with Hamming diversity',
    'replay_temperature': 'Teacher softmax temperature in score units (default 0.5 for signed ranks)',
    'replay_coef': 'Transfer coefficient or cap in grad mode (0 trains only with fresh PPO)',
    'transfer_weight': 'Fixed coefficient or population-start gradient balance',
    'transfer_teacher': 'Historical empirical teacher or classifier-guided NLL teacher',
    'transfer_teacher_normalization': 'Empirical teacher scores (default elite-zscore for teacher-PPO, rank for hybrid)',
    'transfer_density_lambda': 'Empirical inverse-density exponent (0 disables density weighting)',
    'transfer_density_bandwidth': 'Empirical density kernel bandwidth in differing variables',
    'classifier_hidden': 'Hidden width of both classifier layers',
    'classifier_steps': 'Classifier Adam updates per ready round',
    'classifier_batch_size': 'Classifier training pairs per update and held-out pairs per round',
    'classifier_lr': 'Persistent classifier Adam learning rate',
    'classifier_warmup_fe': 'Past evaluated attempts required before fitting the classifier',
    'teacher_uniform_prob': 'Whole-solution uniform mixture proposal probability for classifier teacher-PPO',
    'teacher_candidates': 'Shared pool size for sampled teachers (128), candidates per anchor for teacher-PPO (64)',
    'transfer_grad_ratio': 'Target initial ratio of weighted transfer to PPO actor gradient norms',
    'transfer_delta': 'Strict raw-fitness improvement margin',
    'classifier_margin_schedule': 'Classifier margin: warmup-range decays from 0.10 to 0.02 times the warmup range; fixed uses transfer-delta',
    'transfer_margin_schedule': 'Fixed margin or adaptive empirical retained prior mass',
    'transfer_margin_retain': 'Required retained mass fraction per protected anchor',
    'transfer_margin_anchor_fraction': 'Required fraction of protected anchors with positive base mass',
    'transfer_margin_rise': 'Fraction of an upward margin change applied each round',
    'transfer_margin_warmup_fe': 'Evaluations through which the adaptive margin stays zero',
    'transfer_samples': 'Sampled endpoints per anchor (default 2, or 1 for verified teacher evaluation)',
    'transfer_loss': 'Teacher NLL (default) or relative raw MSE',
    'transfer_eta': 'Relative target multiplier',
    'transfer_scale_mode': 'Recent raw-fitness dispersion or fixed scale for relative or pairwise regression',
    'transfer_scale_window': 'Number of recent fitness observations for relative scaling',
    'transfer_scale_eps': 'Minimum usable recent-fitness dispersion',
    'transfer_scale_fallback': 'Initial scale if recent dispersion is unusable',
    'transfer_scale': 'Positive scale for fixed relative transfer',
    'ppo_epochs': 'Full-batch updates per population',
    'hidden': 'Hidden width of each variable MLP',
    'layers': 'Hidden layers of each variable MLP',
    'embedding_dim': 'Target-variable embedding size',
    'likelihood_chunk_size': 'Maximum teacher likelihood rows per forward pass',
    'budget': 'Objective evaluation budget',
    'batch_size': 'Population size',
    'lr': 'Adam learning rate',
    'reward': 'Fresh PPO reward (auto uses signed rank)',
    'grad_clip': 'Global gradient norm cap (0 disables clipping)',
    'seed': 'Training seed',
    'device': 'Torch device or auto',
    'log_every': 'Terminal and text log interval in populations',
    'save_every': 'Checkpoint interval in populations',
    'out': 'Exact output directory override',
    'threads': 'Number of CPU threads used by torch',
}


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for field in fields(Config):
        default = field.default
        if field.name=='history_context':
            cli.add_argument('--history-context',action='store_true',help='Condition the policy on past evaluated populations')
            continue
        value_type = (float if field.name in ('transfer_scale','ppo_kl_coef','teacher_score_power','lr') else
                      int if field.name in ('teacher_candidates','transfer_samples') else
                      type(default) if default is not None else str)
        cli.add_argument('--'+field.name.replace('_','-'), type=value_type, default=default,
                         choices=CHOICES.get(field.name), help=HELP.get(field.name))
    return cli
