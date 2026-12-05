"""Continuous latent autoregressive online combinatorial optimization."""
import argparse
from dataclasses import asdict,dataclass,fields
import math

from benchmark_functions.catalog import resolve_instance_source

OBJECTIVE_IDS = {
    'rl-eda': 'rl-eda-per-bit-v1',
    'joint-ratio': 'joint-ratio-reverse-kl-v1',
    'diffusion-weighted-elbo': 'diffusion-weighted-elbo-v1',
    'continuous-posterior-ppo': 'continuous-posterior-ppo-v1',
    'continuous-posterior-ppo-replay': 'continuous-posterior-ppo-replay-v1',
    'diffusion-posterior-ppo': 'diffusion-posterior-ppo-v1',
    'diffusion-posterior-ppo-replay': 'diffusion-posterior-ppo-replay-v1',
    'prior-ppo': 'prior-ppo-v1',
}
CONTINUOUS_POSTERIOR_OBJECTIVES = ('continuous-posterior-ppo','continuous-posterior-ppo-replay')
DIFFUSION_POSTERIOR_OBJECTIVES = ('diffusion-posterior-ppo','diffusion-posterior-ppo-replay')
POSTERIOR_OBJECTIVES = (*CONTINUOUS_POSTERIOR_OBJECTIVES,*DIFFUSION_POSTERIOR_OBJECTIVES)
DIFFUSION_OBJECTIVES = ('diffusion-weighted-elbo',*DIFFUSION_POSTERIOR_OBJECTIVES)
REPLAY_OBJECTIVES = ('continuous-posterior-ppo-replay','diffusion-posterior-ppo-replay')


@dataclass
class Config:
    problem: str = "qubo"
    n: int = 128
    epistasis: int = 5
    bot_k: int = 5
    bot_modes: int = 4
    instance: str | None = None
    instance_path: str | None = None
    instance_seed: int = 123
    objective: str = "rl-eda"
    cross_training: str = "auto"
    fresh_latent: str = "auto"
    fresh_ppo_coef: float = 1.
    latent_dim: int | None = None
    latent_conditioning: str = 'linear'
    latent_interaction_rank: int = 4
    mi_coef: float = 0.0
    permutation_mode: str = "fixed"
    latent_candidates: int = 40
    latent_refresh_every: int = 5
    latent_pairing: str = "random"
    latent_pairing_cost: str = "logprob"
    ot_eps: float = 0.1
    ot_max_iters: int = 200
    soft_coupling_chunk_size: int = 1
    lookahead_candidates: int = 8
    lookahead_steps: int = 1
    lookahead_ess_ratio: float = 0.5
    lookahead_max_probe_kl: float = 0.1
    lookahead_selector: str = "nonlinear"
    ratio_reference: str = "auto"
    kl_reference: str = "auto"
    surrogate_clipping: str = "auto"
    probability_floor: float = 0.0
    policy_arch: str = "continuous-ar"
    diffusion_steps: int = 16
    attention_heads: int = 4
    ffn_dim: int = 256
    trajectory_training: str = "auto"
    trajectory_refresh_every: int = 5
    utility_scale: float = 200.
    reward_temperature: float = 200.
    ppo_kl_coef: float = 1.0
    ppo_clip: float = .2
    ppo_entropy_coef: float = 0.
    ppo_uniform_mix: float | None = None
    posterior_refresh_every: int = 5
    posterior_mh_steps: int = 4
    posterior_pcn_beta: float = .3
    posterior_reveal_block: int = 8
    replay_pool_size: int = 512
    replay_capacity: int = 128
    replay_topk: int = 64
    replay_selection: str | None = None
    replay_batch_size: int = 10
    replay_latent_candidates: int = 32
    replay_temperature: float | None = None
    replay_coef: float | None = None
    replay_variant: str = 'baseline'
    replay_ot_eps: float = .25
    replay_ot_iters: int = 1000
    transfer_weight: str | None = None
    transfer_teacher_normalization: str | None = None
    transfer_grad_ratio: float = .25
    transfer_delta: float = 0.
    transfer_samples: int = 2
    transfer_loss: str = 'nll'
    transfer_eta: float = .1
    transfer_scale_mode: str = 'recent-std'
    transfer_scale_window: int = 512
    transfer_scale_eps: float = 1e-8
    transfer_scale_fallback: float = 1.
    transfer_scale: float | None = None
    prior_mode: str = 'off'
    prior_coef: float = .1
    prior_warmup_fe: int = 200
    prior_capacity: int = 128
    prior_every: int = 10
    prior_steps: int = 50
    prior_batch_size: int = 32
    prior_samples: int = 32
    prior_lr: float = .0001
    ppo_epochs: int = 50
    hidden: int | None = None
    layers: int | None = None
    embedding_dim: int = 16
    likelihood_chunk_size: int = 128
    budget: int = 10000
    batch_size: int = 10
    lr: float = .001
    reward: str = "auto"
    grad_clip: float = 10.0
    seed: int = 0
    device: str = "auto"
    log_every: int = 1
    save_every: int = 10
    out: str | None = None
    threads: int = 1

    def __post_init__(self):
        conditional = self.replay_variant=='conditional-transfer'
        if self.latent_dim is None:
            self.latent_dim = 16
        if self.replay_temperature is None:
            self.replay_temperature = .5 if conditional else 200.
        if self.transfer_teacher_normalization is None:
            self.transfer_teacher_normalization = 'rank' if conditional else 'elite-zscore'
        if self.replay_selection is None:
            self.replay_selection = 'top' if conditional else 'diverse'
        if self.replay_coef is None:
            self.replay_coef = 1. if conditional else .1
        if self.transfer_weight is None:
            self.transfer_weight = 'fixed' if conditional else 'grad'
        if self.ppo_uniform_mix is None:
            self.ppo_uniform_mix = .005 if conditional and self.transfer_loss=='nll' else .02
        diffusion = self.policy_arch=='masked-diffusion'
        if self.hidden is None:
            self.hidden = 128 if diffusion else 64
        if self.layers is None:
            self.layers = 3 if diffusion else 2
        if self.instance is None:
            self.instance = '1' if self.problem=='qubo' and self.instance_source!='generated' else '0'

    @property
    def instance_source(self):
        return resolve_instance_source(self)

    def validate(self):
        if self.objective=='diffusion-path-ratio':
            raise ValueError('diffusion-path-ratio was removed; choose a diffusion posterior PPO or weighted ELBO objective')
        choices = {'problem':('qubo','nk','nk3','bot','nasbench101'),
            'policy_arch':('continuous-ar','masked-diffusion','ar'),
            'prior_mode':('off','empirical','learned'),
            'objective':tuple(OBJECTIVE_IDS), 'reward':('auto','rank','raw'),
            'permutation_mode':('fixed','independent'), 'latent_conditioning':('linear','bilinear'),
            'cross_training':('auto','none','prior','low-pop-likelihood','posterior'),
            'fresh_latent':('auto','posterior','generation'),
            'ratio_reference':('auto','generation','training'), 'kl_reference':('auto','generation','training'),
            'surrogate_clipping':('auto','on','off'), 'latent_pairing':('random','hungarian','lookahead','sinkhorn-soft'),
            'latent_pairing_cost':('logprob','alignment'), 'lookahead_selector':('nonlinear','linear'),
            'trajectory_training':('auto','same','cross','posterior'),
            'replay_variant':('baseline','latent-off','balanced','preference-transfer','conditional-transfer',
                              'fresh-generation','replay-generation','both-generation','replay-only')}
        for name,options in choices.items():
            if getattr(self,name) not in options:
                raise ValueError(f'{name} must be one of {options}')
        diffusion = self.policy_arch=='masked-diffusion'
        prior_ppo = self.objective=='prior-ppo'
        if (self.policy_arch=='ar')!=prior_ppo:
            raise ValueError('prior-ppo requires --policy-arch ar and vice versa')
        if not prior_ppo and self.prior_mode!='off':
            raise ValueError('An active prior mode requires --objective prior-ppo')
        if prior_ppo:
            if (self.latent_dim!=0 or self.resolved_cross_training!='none'
                    or self.resolved_trajectory_training!='same' or self.resolved_reward!='rank'):
                raise ValueError('prior-ppo requires latent-dim 0, no cross-training, and rank reward')
            if not math.isfinite(self.prior_coef) or self.prior_coef<0:
                raise ValueError('prior-coef must be finite and nonnegative')
            if self.prior_warmup_fe<0 or min(self.prior_capacity,self.prior_every,self.prior_steps,
                    self.prior_batch_size,self.prior_samples)<1:
                raise ValueError('Prior warmup must be nonnegative and prior sizes and intervals must be positive')
            if not math.isfinite(self.prior_lr) or self.prior_lr<=0:
                raise ValueError('prior-lr must be finite and positive')
        if self.latent_interaction_rank<1:
            raise ValueError('latent-interaction-rank must be positive')
        if self.latent_conditioning=='bilinear' and self.objective not in CONTINUOUS_POSTERIOR_OBJECTIVES:
            raise ValueError('Bilinear latent conditioning requires a continuous posterior PPO objective')
        if diffusion!=(self.objective in DIFFUSION_OBJECTIVES):
            raise ValueError('Diffusion objectives require --policy-arch masked-diffusion and vice versa')
        if self.replay_variant=='conditional-transfer' and (self.resolved_cross_training!='none'
                                                            or self.fresh_latent=='posterior'):
            raise ValueError('Conditional-transfer requires same-generation context; use cross-training none')
        if (self.resolved_cross_training=='posterior')!=(self.objective in CONTINUOUS_POSTERIOR_OBJECTIVES
                                                        and self.replay_variant!='conditional-transfer'):
            raise ValueError('Posterior latent training requires a continuous posterior PPO objective and vice versa')
        if self.fresh_latent!='auto' and (self.objective not in CONTINUOUS_POSTERIOR_OBJECTIVES
                                         or self.replay_variant in ('latent-off','replay-only')):
            raise ValueError('fresh-latent requires a continuous posterior PPO objective with active latents')
        if not math.isfinite(self.fresh_ppo_coef) or self.fresh_ppo_coef<0:
            raise ValueError('fresh-ppo-coef must be finite and nonnegative')
        if self.fresh_ppo_coef!=1 and (self.objective!='continuous-posterior-ppo-replay'
                                     or self.replay_variant not in ('preference-transfer','conditional-transfer')):
            raise ValueError('Changing fresh-ppo-coef requires continuous preference-transfer or conditional-transfer replay')
        if self.fresh_ppo_coef==0 and self.replay_coef==0:
            raise ValueError('Disabling fresh PPO requires a positive replay-coef')
        if (self.resolved_trajectory_training=='posterior')!=(self.objective in DIFFUSION_POSTERIOR_OBJECTIVES):
            raise ValueError('Posterior trajectory training requires a diffusion posterior PPO objective and vice versa')
        if not self.uses_categorical_ppo:
            if self.ratio_reference!='auto' and (self.objective,self.ratio_reference)!=('rl-eda','generation'):
                raise ValueError('ratio-reference is configurable for posterior PPO; RL-EDA uses generation')
            if self.objective=='joint-ratio' and self.kl_reference=='generation':
                raise ValueError('This objective uses a fixed training KL reference')
            if diffusion and self.kl_reference!='auto':
                raise ValueError('kl-reference is fixed for diffusion objectives')
        if self.objective not in CONTINUOUS_POSTERIOR_OBJECTIVES:
            supported = ('auto','on') if self.uses_categorical_ppo else ('auto','off') if self.objective=='rl-eda' else ('auto',)
            if self.surrogate_clipping not in supported:
                raise ValueError(f'surrogate-clipping for {self.objective} must be one of {supported}')
        if self.uses_categorical_ppo:
            if (self.permutation_mode!='fixed' or self.mi_coef!=0
                    or self.latent_pairing!='random' or self.latent_pairing_cost!='logprob'
                    or self.probability_floor!=0):
                raise ValueError('Categorical PPO uses the uniform mixture; leave permutation, MI, pairing and hard floor at their defaults')
            if not 0<self.ppo_uniform_mix<1 or (self.resolved_surrogate_clipping=='on' and not 0<self.ppo_clip<1):
                raise ValueError('Posterior PPO uniform mixture and enabled clipping epsilon must be in (0,1)')
            if not math.isfinite(self.ppo_entropy_coef) or self.ppo_entropy_coef<0:
                raise ValueError('ppo-entropy-coef must be finite and nonnegative')
            if not math.isfinite(self.utility_scale) or self.utility_scale<=0:
                raise ValueError('utility-scale must be finite and positive')
        if self.uses_posterior_ppo:
            if min(self.posterior_refresh_every,self.posterior_mh_steps,self.posterior_reveal_block)<1:
                raise ValueError('Posterior refresh interval, MH steps and reveal block must be positive')
            if not 0<self.posterior_pcn_beta<=1:
                raise ValueError('posterior-pcn-beta must be in (0,1]')
        conditional = self.replay_variant=='conditional-transfer'
        if conditional:
            if self.objective!='continuous-posterior-ppo-replay':
                raise ValueError('conditional-transfer requires continuous-posterior-ppo-replay')
            if self.transfer_weight not in ('grad','fixed'):
                raise ValueError('transfer-weight must be grad or fixed')
            if self.transfer_teacher_normalization not in ('elite-zscore','rank','raw'):
                raise ValueError('transfer-teacher-normalization must be elite-zscore, rank, or raw')
            if self.latent_conditioning!='linear':
                raise ValueError('Conditional-transfer requires linear latent conditioning')
            if self.transfer_loss not in ('nll','relative') or self.transfer_scale_mode not in ('recent-std','fixed'):
                raise ValueError('Invalid transfer-loss or transfer-scale-mode')
            if not all(math.isfinite(v) and v>0 for v in (
                    self.transfer_eta,self.transfer_scale_eps,self.transfer_scale_fallback)) or self.transfer_scale_window<1:
                raise ValueError('Relative eta and scale settings must be finite and positive')
            if self.transfer_loss=='relative' and self.transfer_scale_mode=='fixed':
                if self.transfer_scale is None or not math.isfinite(self.transfer_scale) or self.transfer_scale<=0:
                    raise ValueError('Fixed relative scale requires positive --transfer-scale')
            elif self.transfer_scale is not None:
                raise ValueError('--transfer-scale only applies to relative loss with fixed scale')
            if self.fresh_ppo_coef!=1 and self.transfer_weight!='fixed':
                raise ValueError('Changing fresh-ppo-coef for conditional-transfer requires --transfer-weight fixed')
            if not 0<self.transfer_grad_ratio<1:
                raise ValueError('transfer-grad-ratio must be finite and in (0,1)')
            if (not math.isfinite(self.transfer_delta) or self.transfer_delta<0
                    or type(self.transfer_samples) is not int or self.transfer_samples<0):
                raise ValueError('transfer-delta must be finite and nonnegative; transfer-samples must be nonnegative')
        if not self.uses_replay and self.replay_variant!='baseline':
            raise ValueError('Non-baseline replay variants require a posterior PPO replay objective')
        if self.objective=='diffusion-posterior-ppo-replay' and self.replay_variant not in ('baseline','preference-transfer'):
            raise ValueError('Diffusion replay supports baseline and preference-transfer')
        if self.uses_replay:
            if self.replay_selection not in ('top','diverse'):
                raise ValueError('replay-selection must be top or diverse')
            if not self.replay_pool_size>=self.replay_capacity>=1:
                raise ValueError('Replay requires pool size >= capacity >= 1')
            if self.replay_selection=='diverse' and not self.replay_capacity>=self.replay_topk>=1:
                raise ValueError('Replay requires pool size >= capacity >= topk >= 1')
            if self.replay_variant not in ('preference-transfer','conditional-transfer') and min(self.replay_batch_size,self.replay_latent_candidates)<1:
                raise ValueError('Replay batch size and latent candidates must be positive')
            if not math.isfinite(self.replay_temperature) or self.replay_temperature<=0:
                raise ValueError('Replay temperature must be finite and positive')
            if not math.isfinite(self.replay_coef) or self.replay_coef<0:
                raise ValueError('Replay coefficient must be finite and nonnegative')
            if self.replay_variant=='replay-only' and self.replay_coef==0:
                raise ValueError('replay-only requires a positive replay coefficient')
            if not conditional and (not math.isfinite(self.replay_ot_eps) or self.replay_ot_eps<=0 or self.replay_ot_iters<1):
                raise ValueError('Replay OT epsilon and iteration limit must be positive')
        if diffusion:
            if (self.resolved_cross_training!='none' or self.permutation_mode!='fixed' or self.mi_coef!=0
                    or self.latent_pairing!='random' or self.latent_pairing_cost!='logprob'
                    or self.probability_floor!=0):
                raise ValueError('Masked diffusion uses trajectory training; leave continuous context controls at their defaults')
            if min(self.diffusion_steps,self.attention_heads,self.ffn_dim,self.trajectory_refresh_every)<1:
                raise ValueError('Diffusion dimensions, steps and refresh interval must be positive')
            if self.hidden%self.attention_heads:
                raise ValueError('hidden must be divisible by attention-heads')
            for name in ('utility_scale','reward_temperature'):
                if not math.isfinite(getattr(self,name)) or getattr(self,name)<=0:
                    raise ValueError(f'{name} must be finite and positive')
        elif self.objective=='joint-ratio':
            if self.permutation_mode!='fixed' or self.resolved_cross_training!='prior':
                raise ValueError('joint-ratio requires fixed order and independent prior training latents')
            if self.latent_pairing!='random' or self.latent_pairing_cost!='logprob' or self.mi_coef!=0:
                raise ValueError('joint-ratio uses direct Gaussian draws; leave pairing, pairing cost and MI at their defaults')
        elif not self.uses_posterior_ppo and self.resolved_reward!='rank':
            raise ValueError('The rl-eda objective requires --reward rank (or auto)')
        if not math.isfinite(self.mi_coef) or self.mi_coef<0:
            raise ValueError('mi-coef must be finite and nonnegative')
        if self.mi_coef>0:
            if self.resolved_cross_training!='none':
                raise ValueError('Specialization v1 requires --cross-training none')
            if self.permutation_mode!='fixed':
                raise ValueError('Specialization v1 requires --permutation-mode fixed')
        if self.permutation_mode=='independent' and (self.resolved_cross_training!='prior' or
                self.latent_pairing!='random' or self.latent_pairing_cost!='logprob'):
            raise ValueError('Independent permutation pilot requires --cross-training prior and random pairing with logprob cost (no filtering/OT)')
        if self.resolved_cross_training=='none' and (self.latent_pairing!='random' or self.latent_pairing_cost!='logprob'):
            raise ValueError('Optimized matching/alignment needs prior or low-pop-likelihood; none retains generation pairs')
        if self.latent_pairing=='lookahead' and self.latent_pairing_cost!='alignment':
            raise ValueError('Lookahead v1 requires --latent-pairing-cost alignment')
        for name in ('n',
                     'ppo_epochs','hidden','layers','embedding_dim','likelihood_chunk_size','budget','batch_size',
                     'log_every','save_every','threads'):
            if getattr(self,name)<1:
                raise ValueError(f'{name} must be positive')
        if not diffusion and not prior_ppo:
            if self.latent_dim<1 and not (conditional and self.latent_dim==0):
                raise ValueError('latent_dim must be positive')
            for name in ('latent_candidates','latent_refresh_every','lookahead_candidates',
                         'lookahead_steps','ot_max_iters','soft_coupling_chunk_size'):
                if getattr(self,name)<1:
                    raise ValueError(f'{name} must be positive')
        if not math.isfinite(self.lr) or self.lr<=0:
            raise ValueError('lr must be finite and positive')
        if not math.isfinite(self.ot_eps) or self.ot_eps<=0:
            raise ValueError('ot-eps must be finite and positive')
        for name in ('grad_clip','ppo_kl_coef','lookahead_max_probe_kl'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name)<0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not math.isfinite(self.lookahead_ess_ratio) or not 0<self.lookahead_ess_ratio<=1:
            raise ValueError('lookahead-ess-ratio must be in (0,1]')
        if not math.isfinite(self.probability_floor) or not 0<=self.probability_floor<.5:
            raise ValueError('probability-floor must be finite and in [0,0.5)')
        if self.objective=='rl-eda' and self.resolved_cross_training!='none' and self.latent_candidates<min(self.batch_size,self.budget):
            raise ValueError('latent-candidates must cover the largest actual population')
        if not 0<=self.seed<2**32:
            raise ValueError('seed must lie in [0,2**32)')
        if self.problem in ('nk','nk3') and not 0<=self.epistasis<self.n:
            raise ValueError('NK epistasis must satisfy 0 <= K < n')
        if self.problem=='nk3' and (self.policy_arch!='continuous-ar' or self.objective not in CONTINUOUS_POSTERIOR_OBJECTIVES or self.latent_conditioning!='linear'):
            raise ValueError('NK3 requires continuous-ar with a continuous posterior PPO objective and linear conditioning')
        if self.problem=='bot':
            from benchmark_functions.bot import validate_shape
            validate_shape(self.n,self.bot_k,self.bot_modes)
        if self.problem=='nasbench101':
            if self.n!=26 or str(self.instance)!='0':
                raise ValueError('NAS-Bench-101 requires --n 26 and instance 0')
            if self.policy_arch!='continuous-ar' or self.objective not in CONTINUOUS_POSTERIOR_OBJECTIVES or self.latent_conditioning!='linear':
                raise ValueError('NAS-Bench-101 requires continuous-ar with a continuous posterior PPO objective and linear conditioning')
        return self

    @property
    def unconditional_transfer(self):
        return self.replay_variant=='conditional-transfer' and self.latent_dim==0

    @property
    def trainer_objective_id(self):
        if self.replay_variant=='conditional-transfer':
            return f'conditional-transfer-{self.transfer_loss}-v1'
        return OBJECTIVE_IDS[self.objective]

    @property
    def resolved_cross_training(self):
        if self.cross_training!='auto':
            return self.cross_training
        if self.objective in CONTINUOUS_POSTERIOR_OBJECTIVES and self.replay_variant!='conditional-transfer':
            return 'posterior'
        return 'prior' if self.objective=='joint-ratio' else 'none'

    @property
    def uses_posterior_ppo(self):
        return self.objective in POSTERIOR_OBJECTIVES

    @property
    def uses_categorical_ppo(self):
        return self.uses_posterior_ppo or self.objective=='prior-ppo'

    @property
    def prior_enabled(self):
        return self.objective=='prior-ppo' and self.prior_mode!='off' and self.prior_coef>0

    @property
    def resolved_ratio_reference(self):
        if self.ratio_reference!='auto':
            return self.ratio_reference
        return 'training' if self.uses_categorical_ppo else 'generation'

    @property
    def resolved_kl_reference(self):
        if self.kl_reference!='auto':
            return self.kl_reference
        if self.uses_categorical_ppo or self.objective=='joint-ratio':
            return 'training'
        return 'generation' if self.objective=='rl-eda' else 'auto'

    @property
    def resolved_surrogate_clipping(self):
        if self.surrogate_clipping!='auto':
            return self.surrogate_clipping
        return 'on' if self.uses_categorical_ppo else 'off'

    @property
    def uses_replay(self):
        return self.objective in REPLAY_OBJECTIVES

    @property
    def latent_off(self):
        return self.uses_replay and self.replay_variant=='latent-off'

    @property
    def fresh_generation_latent(self):
        if self.replay_variant=='conditional-transfer':
            return True
        if self.fresh_latent!='auto':
            return self.fresh_latent=='generation'
        return self.replay_variant in ('fresh-generation','both-generation')

    @property
    def resolved_trajectory_training(self):
        if self.trajectory_training!='auto':
            return self.trajectory_training
        return 'posterior' if self.objective in DIFFUSION_POSTERIOR_OBJECTIVES else 'same'

    @property
    def resolved_reward(self):
        if self.reward!='auto':
            return self.reward
        return 'rank'

    def to_dict(self):
        return {**asdict(self),'cross_training':self.resolved_cross_training,'reward':self.resolved_reward,
                'trajectory_training':self.resolved_trajectory_training,
                'latent_dim':None if self.policy_arch=='masked-diffusion' else self.latent_dim,
                'kl_reference':self.resolved_kl_reference,
                **({'ratio_reference':self.resolved_ratio_reference,
                    'surrogate_clipping':self.resolved_surrogate_clipping}
                   if self.uses_categorical_ppo else {})}


HELP = {'latent_dim': 'Gaussian latent dimension (16 by default; use 0 for unconditional transfer)',
 'prior_mode': 'Unconditional prior PPO auxiliary: off, empirical, or learned',
 'prior_coef': 'Weight of the prior auxiliary loss',
 'prior_warmup_fe': 'Minimum evaluated solutions before prior activation',
 'prior_capacity': 'Maximum unique elites retained',
 'prior_every': 'Population interval for fitting the learned prior',
 'prior_steps': 'Adam updates per learned prior fit',
 'prior_batch_size': 'Elite minibatch size for prior fitting',
 'prior_samples': 'Fixed auxiliary panel size per population',
 'prior_lr': 'Learning rate for the learned prior',
 'latent_conditioning': 'Continuous latent conditioning: linear or context-dependent bilinear',
 'latent_interaction_rank': 'Rank of the bilinear continuous latent adapter',
 'objective': ', '.join(OBJECTIVE_IDS),
 'diffusion_steps': 'Number of monotone reveal steps for masked diffusion',
 'attention_heads': 'Masked diffusion Transformer attention heads',
 'ffn_dim': 'Masked diffusion Transformer feedforward width',
 'trajectory_training': 'Diffusion schedule: same, cross (independent), posterior (MH), or auto by objective',
 'trajectory_refresh_every': 'Adam epochs between cross-trajectory schedule draws',
 'utility_scale': 'Fixed scale for raw-fitness posterior PPO advantages',
 'ppo_clip': 'Per-position PPO ratio clip radius for posterior objectives',
 'ppo_entropy_coef': 'Categorical entropy bonus coefficient for posterior PPO',
 'ppo_uniform_mix': 'Uniform probability mass in posterior PPO (0.005 for conditional-transfer NLL, 0.02 otherwise)',
 'posterior_refresh_every': 'Adam epochs between posterior MH refreshes',
 'posterior_mh_steps': 'MH steps per refresh for each evaluated endpoint',
 'posterior_pcn_beta': 'pCN proposal noise coefficient for continuous latent MH',
 'posterior_reveal_block': 'Number of reveal times resampled per diffusion MH proposal',
 'replay_pool_size': 'Maximum unique historical candidates for continuous PPO replay',
 'replay_capacity': 'Size of the replay view after selecting fitness and Hamming-diverse elites',
 'replay_topk': 'Mandatory highest-fitness entries in the diverse replay view',
 'replay_selection': 'Elite selection: top fitness (conditional-transfer default) or diverse (legacy default)',
 'replay_batch_size': 'Historical endpoints drawn per round, with replacement',
 'replay_latent_candidates': 'Gaussian candidates for the frozen replay latent assignment',
 'replay_temperature': 'Softmax temperature in score units (0.5 for conditional-transfer signed rank, 200 for legacy raw-fitness replay)',
 'replay_coef': 'Auxiliary coefficient (1 for conditional-transfer, 0.1 for legacy replay); zero bypasses replay',
 'replay_variant': 'Replay mode: baseline or preference-transfer for either replay objective; continuous also supports conditional-transfer, latent-off, balanced, fresh-generation, replay-generation, both-generation, and replay-only',
 'replay_ot_eps': 'Balanced replay Sinkhorn epsilon on full-solution NLL',
 'replay_ot_iters': 'Maximum Sinkhorn iterations for balanced replay',
 'transfer_weight': 'Conditional-transfer coefficient: fixed (default) or grad (population-start gradient balance)',
 'transfer_teacher_normalization': 'Teacher scores: rank (default, averaged ties), elite-zscore, or raw fitness',
 'transfer_grad_ratio': 'Target initial ratio of weighted transfer to PPO actor gradient norms',
 'transfer_delta': 'Strict fitness improvement margin for eligible teacher endpoints',
 'transfer_samples': 'Teacher draws per eligible anchor; zero uses the exact weighted expectation',
 'transfer_loss': 'Conditional-transfer objective: nll (default) or relative raw MSE',
 'transfer_eta': 'Relative target multiplier; inactive for NLL',
 'transfer_scale_mode': 'Relative fitness scale: recent-std or fixed; inactive for NLL',
 'transfer_scale_window': 'Recent fitness observations kept for relative scale',
 'transfer_scale_eps': 'Minimum usable recent population standard deviation',
 'transfer_scale_fallback': 'Relative scale before any usable dispersion is observed',
 'transfer_scale': 'Positive scale for relative fixed mode',
 'reward_temperature': 'Raw fitness softmax temperature for diffusion-weighted-elbo',
 'mi_coef': 'Batch contrastive MI bonus added AFTER signed fitness rank; v1 requires none/fixed; 0 disables',
 'ot_eps': 'Soft Sinkhorn entropic temperature in the units of the selected cost',
 'ot_max_iters': 'Soft Sinkhorn iterations; residual tolerance 1e-6, failure raises an error',
 'soft_coupling_chunk_size': 'Soft bank columns per backward chunk; one optimizer step per epoch',
 'permutation_mode': 'fixed: natural order; independent: uniform generation order per solution and fresh uniform training order every Adam epoch (prior/random pilot only)',
 'instance_seed': 'Benchmark seed independent of training seed',
 'policy_arch': 'continuous-ar, masked-diffusion, or unconditional ar',
 'latent_pairing_cost': 'continuous bank cost: logprob (default, reverse NLL) or alignment (centered '
                        'raw-fitness reference; output-layer + latent-W gradients)',
 'lookahead_max_probe_kl': 'Trust gate: conditional live||virtual KL summed over bits, mean over behavior '
                           'panel rows',
 'ppo_epochs': 'Full-batch Adam updates per fresh population; use 50 for research comparisons',
 'batch_size': 'Fresh solutions per population',
 'instance': 'Generated instance label; RL-EDA QUBO IDs 1..10',
 'device': 'auto, cpu, cuda, or cuda:index',
 'likelihood_chunk_size': 'Maximum solution/structure pairs per likelihood evaluation chunk',
 'embedding_dim': 'Target variable embedding width',
 'lookahead_ess_ratio': 'Reject virtual candidates with ESS < max(2,ratio*actual_population)',
 'probability_floor': 'continuous-ar hard clamp p(bit=1) to [epsilon,1-epsilon] in '
                      'sampling/scoring/training; 0 disables; RL-EDA-style experiment: 0.001',
 'latent_candidates': 'continuous-ar training bank candidates (>= batch-size for bank modes)',
 'grad_clip': 'Gradient norm cap for each optimizer; 0 disables',
 'budget': 'Attempted queries including duplicate samples and cache hits',
 'latent_refresh_every': 'continuous-ar training latent refresh interval in Adam epochs',
 'problem': 'qubo, nk, nk3, bot, or nasbench101',
 'bot_k': 'BoT trap block size',
 'bot_modes': 'BoT number of trap components',
 'hidden': 'Hidden width (continuous AR: 64; masked diffusion: 128)',
 'latent_pairing': 'continuous-ar assignment: random, hungarian, sinkhorn-soft, or finite-step lookahead (alignment '
                   'proposals); optimized matchers require prior/filter',
 'save_every': 'Checkpoint interval in populations',
 'ppo_kl_coef': 'KL coefficient for ratio and PPO objectives',
 'epistasis': 'NK epistasis K; RL-EDA QUBO type t',
 'cross_training': 'auto: none for rl-eda, prior for joint-ratio; prior draws Gaussian training latents',
 'fresh_latent': 'Continuous posterior PPO fresh context: posterior MH or generation; auto preserves the replay variant default',
 'fresh_ppo_coef': 'Full fresh PPO weight for continuous preference-transfer or fixed conditional-transfer; zero uses only the selected replay loss',
 'lookahead_steps': 'Virtual full-policy Adam horizon H; does not count as real generator updates',
 'lookahead_selector': 'nonlinear proxy or linear control; same proposals/virtual Adam updates/gates',
 'layers': 'Hidden/encoder layers (continuous AR: 2; masked diffusion: 3)',
 'lookahead_candidates': 'Maximum deduplicated baseline/random/swap proposals per refresh (lookahead only)',
 'out': 'Exact output path override; omit for algorithm_problem_start-time naming; existing directories are '
        'rejected',
 'lr': 'Generator Adam learning rate',
 'ratio_reference': 'Posterior PPO ratio denominator: training or generation; auto follows the objective',
 'kl_reference': 'Old KL reference: training or generation for posterior PPO and RL-EDA',
 'surrogate_clipping': 'Continuous posterior PPO supports on or off; diffusion posterior PPO keeps clipping on',
 'threads': 'PyTorch CPU thread count',
 'log_every': 'Terminal and metrics.txt interval in populations; CSV always logs every population',
 'reward': 'auto uses RL-EDA signed rank; explicit raw is available outside the rl-eda objective',
 'instance_path': 'Override the bundled instance with a local file or directory',
 'seed': 'Initialization and sampling seed',
 'n': 'Number of variables'}


def parser(options=None, description=__doc__):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    config = Config()
    for field in fields(config):
        if options is not None and field.name.replace("_", "-") not in options:
            continue
        value = getattr(config, field.name)
        kwargs = {"default": value, "help": HELP[field.name]}
        if field.name in ('instance','hidden','layers','latent_dim',
                          'replay_temperature','replay_coef','transfer_weight','ppo_uniform_mix','replay_selection',
                          'transfer_teacher_normalization'):
            kwargs["default"] = None
        if isinstance(value, bool):
            kwargs["action"] = "store_true"
        else:
            kwargs["type"] = float if field.name=='transfer_scale' else type(value) if value is not None else str
        p.add_argument("--" + field.name.replace("_", "-"), **kwargs)
    return p


def main():
    cli=parser()
    config=Config(**vars(cli.parse_args()))
    try:
        config.validate()
        from environment.runner import train
        train(config)
    except (ValueError,FileNotFoundError,FileExistsError) as error:
        cli.error(str(error))


if __name__=='__main__':
    main()
