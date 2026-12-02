"""Continuous latent autoregressive online combinatorial optimization."""
import argparse
from dataclasses import asdict,dataclass,fields
import math

OBJECTIVE_IDS = {
    'residual-additive': 'residual-additive-v1',
    'rl-eda': 'rl-eda-per-bit-v1',
    'joint-ratio': 'joint-ratio-reverse-kl-v1',
    'diffusion-path-ratio': 'diffusion-path-ratio-v1',
    'diffusion-weighted-elbo': 'diffusion-weighted-elbo-v1',
    'continuous-posterior-ppo': 'continuous-posterior-ppo-v1',
    'continuous-posterior-ppo-replay': 'continuous-posterior-ppo-replay-v1',
    'diffusion-posterior-ppo': 'diffusion-posterior-ppo-v1',
    'diffusion-posterior-ppo-replay': 'diffusion-posterior-ppo-replay-v1',
}
CONTINUOUS_POSTERIOR_OBJECTIVES = ('continuous-posterior-ppo','continuous-posterior-ppo-replay')
DIFFUSION_POSTERIOR_OBJECTIVES = ('diffusion-posterior-ppo','diffusion-posterior-ppo-replay')
POSTERIOR_OBJECTIVES = (*CONTINUOUS_POSTERIOR_OBJECTIVES,*DIFFUSION_POSTERIOR_OBJECTIVES)
DIFFUSION_OBJECTIVES = ('diffusion-path-ratio','diffusion-weighted-elbo',*DIFFUSION_POSTERIOR_OBJECTIVES)
REPLAY_OBJECTIVES = ('continuous-posterior-ppo-replay','diffusion-posterior-ppo-replay')


@dataclass
class Config:
    mode: str = "train"
    problem: str = "qubo"
    n: int = 16
    epistasis: int = 2
    instance: str = "0"
    instance_source: str = "generated"
    instance_path: str | None = None
    instance_seed: int = 123
    optimizer: str = "rl-eda"
    objective: str = "rl-eda"
    adam_state: str = "reset"
    cross_training: str = "auto"
    latent_dim: int = 16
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
    lookahead_bestof: int = 2
    lookahead_ess_ratio: float = 0.5
    lookahead_max_probe_kl: float = 0.1
    lookahead_selector: str = "nonlinear"
    kl_reference: str = "generation"
    probability_floor: float = 0.0
    policy_arch: str = "continuous-ar"
    diffusion_steps: int = 16
    attention_heads: int = 4
    ffn_dim: int = 128
    trajectory_training: str = "auto"
    trajectory_refresh_every: int = 5
    utility_scale: float = 200.
    reward_temperature: float = 200.
    ppo_kl_coef: float = 1.0
    ppo_clip: float = .2
    ppo_entropy_coef: float = .01
    ppo_uniform_mix: float = .02
    posterior_refresh_every: int = 5
    posterior_mh_steps: int = 4
    posterior_pcn_beta: float = .3
    posterior_reveal_block: int = 8
    replay_pool_size: int = 512
    replay_capacity: int = 128
    replay_topk: int = 64
    replay_batch_size: int = 10
    replay_latent_candidates: int = 32
    replay_temperature: float = 200.
    replay_coef: float = .1
    replay_variant: str = 'baseline'
    replay_ot_eps: float = .25
    replay_ot_iters: int = 1000
    ppo_epochs: int = 4
    hidden: int = 64
    layers: int = 2
    embedding_dim: int = 16
    likelihood_chunk_size: int = 128
    budget: int = 1024
    batch_size: int | None = None
    residual_init_fe: int = -1
    residual_geometry_samples: int = 0
    residual_archive_size: int = 0
    residual_kl_samples: int = 1024
    residual_chunk_size: int = 32
    residual_damping: float = .01
    residual_kl_delta: float = .02
    residual_backtracks: int = 12
    residual_kappa: float = 2.
    residual_direction: str = 'split'
    lr: float = .001
    reward: str = "auto"
    grad_clip: float = 10.0
    seed: int = 0
    device: str = "auto"
    log_every: int = 1
    save_every: int = 10
    out: str | None = None
    cache: bool = False
    threads: int = 1

    def __post_init__(self):
        if self.batch_size is None:
            self.batch_size = 64 if self.uses_residual_additive else 32

    def validate(self):
        choices = {'mode':('train',), 'problem':('qubo','nk'),
            'instance_source':('generated','file','rl-eda'), 'optimizer':('rl-eda',),
            'adam_state':('reset',), 'policy_arch':('continuous-ar','masked-diffusion','residual-ar'),
            'objective':tuple(OBJECTIVE_IDS), 'reward':('auto','rank','raw'),
            'permutation_mode':('fixed','independent'), 'latent_conditioning':('linear','bilinear'),
            'residual_direction':('split','preconditioned'),
            'cross_training':('auto','none','prior','low-pop-likelihood','posterior'),
            'kl_reference':('generation','training'), 'latent_pairing':('random','hungarian','lookahead','sinkhorn-soft'),
            'latent_pairing_cost':('logprob','alignment'), 'lookahead_selector':('nonlinear','linear'),
            'trajectory_training':('auto','same','cross','posterior'),
            'replay_variant':('baseline','latent-off','balanced','preference-transfer',
                              'fresh-generation','replay-generation','both-generation','replay-only')}
        for name,options in choices.items():
            if getattr(self,name) not in options:
                raise ValueError(f'{name} must be one of {options}')
        if self.cache:
            raise ValueError('Training requires cache=False: evaluate each generated solution once')
        diffusion = self.policy_arch=='masked-diffusion'
        if (self.policy_arch=='residual-ar')!=self.uses_residual_additive:
            raise ValueError('residual-additive requires --policy-arch residual-ar and vice versa')
        if self.uses_residual_additive:
            if (self.resolved_reward!='raw' or self.resolved_cross_training!='none'
                    or self.permutation_mode!='fixed' or self.mi_coef or self.probability_floor
                    or self.latent_pairing!='random' or self.latent_pairing_cost!='logprob'):
                raise ValueError('Residual-additive requires raw reward, natural order and a plain binary AR policy')
            if (self.residual_init_fe < -1 or self.residual_geometry_samples<0 or self.residual_archive_size<0
                    or min(self.residual_kl_samples,self.residual_chunk_size)<1 or self.residual_backtracks<0):
                raise ValueError('Invalid residual-additive sample counts, chunk size or backtrack limit')
            for value in (self.residual_damping,self.residual_kl_delta):
                if not math.isfinite(value) or value<=0:
                    raise ValueError('Residual damping and KL delta must be finite and positive')
            if not math.isfinite(self.residual_kappa) or self.residual_kappa<0:
                raise ValueError('Residual kappa must be finite and nonnegative')
        if self.latent_interaction_rank<1:
            raise ValueError('latent-interaction-rank must be positive')
        if self.latent_conditioning=='bilinear' and self.objective not in CONTINUOUS_POSTERIOR_OBJECTIVES:
            raise ValueError('Bilinear latent conditioning requires a continuous posterior PPO objective')
        if diffusion!=(self.objective in DIFFUSION_OBJECTIVES):
            raise ValueError('Diffusion objectives require --policy-arch masked-diffusion and vice versa')
        if (self.resolved_cross_training=='posterior')!=(self.objective in CONTINUOUS_POSTERIOR_OBJECTIVES):
            raise ValueError('Posterior latent training requires a continuous posterior PPO objective and vice versa')
        if (self.resolved_trajectory_training=='posterior')!=(self.objective in DIFFUSION_POSTERIOR_OBJECTIVES):
            raise ValueError('Posterior trajectory training requires a diffusion posterior PPO objective and vice versa')
        if self.uses_posterior_ppo:
            if (self.resolved_reward!='raw' or self.permutation_mode!='fixed' or self.mi_coef!=0
                    or self.latent_pairing!='random' or self.latent_pairing_cost!='logprob'
                    or self.probability_floor!=0):
                raise ValueError('Posterior PPO requires raw reward and the uniform mixture; leave permutation, MI, pairing and hard floor at their defaults')
            if not 0<self.ppo_clip<1 or not 0<self.ppo_uniform_mix<1:
                raise ValueError('Posterior PPO clip and uniform mixture must be in (0,1)')
            if not math.isfinite(self.ppo_entropy_coef) or self.ppo_entropy_coef<0:
                raise ValueError('ppo-entropy-coef must be finite and nonnegative')
            if not math.isfinite(self.utility_scale) or self.utility_scale<=0:
                raise ValueError('utility-scale must be finite and positive')
            if min(self.posterior_refresh_every,self.posterior_mh_steps,self.posterior_reveal_block)<1:
                raise ValueError('Posterior refresh interval, MH steps and reveal block must be positive')
            if not 0<self.posterior_pcn_beta<=1:
                raise ValueError('posterior-pcn-beta must be in (0,1]')
        if self.objective!='continuous-posterior-ppo-replay' and self.replay_variant!='baseline':
            raise ValueError('Replay variants require --objective continuous-posterior-ppo-replay')
        if self.uses_replay:
            if not self.replay_pool_size>=self.replay_capacity>=self.replay_topk>=1:
                raise ValueError('Replay requires pool size >= capacity >= topk >= 1')
            if self.replay_batch_size<1 or self.replay_latent_candidates<1:
                raise ValueError('Replay batch size and latent candidates must be positive')
            if not math.isfinite(self.replay_temperature) or self.replay_temperature<=0:
                raise ValueError('Replay temperature must be finite and positive')
            if not math.isfinite(self.replay_coef) or self.replay_coef<0:
                raise ValueError('Replay coefficient must be finite and nonnegative')
            if self.replay_variant=='replay-only' and self.replay_coef==0:
                raise ValueError('replay-only requires a positive replay coefficient')
            if not math.isfinite(self.replay_ot_eps) or self.replay_ot_eps<=0 or self.replay_ot_iters<1:
                raise ValueError('Replay OT epsilon and iteration limit must be positive')
        if diffusion:
            if (self.resolved_cross_training!='none' or self.permutation_mode!='fixed' or self.mi_coef!=0
                    or self.latent_pairing!='random' or self.latent_pairing_cost!='logprob'
                    or self.probability_floor!=0):
                raise ValueError('Masked diffusion uses trajectory training; leave continuous context controls at their defaults')
            if self.resolved_reward!='raw':
                raise ValueError('Diffusion objectives require --reward raw (or auto)')
            if min(self.diffusion_steps,self.attention_heads,self.ffn_dim,self.trajectory_refresh_every)<1:
                raise ValueError('Diffusion dimensions, steps and refresh interval must be positive')
            if self.hidden%self.attention_heads:
                raise ValueError('hidden must be divisible by attention-heads')
            for name in ('utility_scale','reward_temperature'):
                if not math.isfinite(getattr(self,name)) or getattr(self,name)<=0:
                    raise ValueError(f'{name} must be finite and positive')
        elif self.objective=='joint-ratio':
            if self.resolved_reward!='raw':
                raise ValueError('joint-ratio requires --reward raw (or auto)')
            if self.permutation_mode!='fixed' or self.resolved_cross_training!='prior':
                raise ValueError('joint-ratio requires fixed order and independent prior training latents')
            if self.latent_pairing!='random' or self.latent_pairing_cost!='logprob' or self.mi_coef!=0:
                raise ValueError('joint-ratio uses direct Gaussian draws; leave pairing, pairing cost and MI at their defaults')
        elif not self.uses_posterior_ppo and not self.uses_residual_additive and self.resolved_reward!='rank':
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
        if self.policy_arch=='continuous-ar':
            for name in ('latent_dim','latent_candidates','latent_refresh_every','lookahead_candidates',
                         'lookahead_steps','ot_max_iters','soft_coupling_chunk_size'):
                if getattr(self,name)<1:
                    raise ValueError(f'{name} must be positive')
        if self.lookahead_bestof!=2:
            raise ValueError('lookahead-bestof must be 2 in v1')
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
        if self.problem=='nk' and not 0<=self.epistasis<self.n:
            raise ValueError('NK epistasis must satisfy 0 <= K < n')
        if not self.instance_path and (self.instance_source=='file' or (self.instance_source=='rl-eda' and self.problem!='qubo')):
            raise ValueError('instance-path is required for file sources and RL-EDA NK')
        if self.instance_source=='generated' and self.instance_path:
            raise ValueError('instance-path requires file or rl-eda source')
        return self

    @property
    def resolved_cross_training(self):
        if self.cross_training!='auto':
            return self.cross_training
        if self.objective in CONTINUOUS_POSTERIOR_OBJECTIVES:
            return 'posterior'
        return 'prior' if self.objective=='joint-ratio' else 'none'

    @property
    def uses_posterior_ppo(self):
        return self.objective in POSTERIOR_OBJECTIVES

    @property
    def uses_residual_additive(self):
        return self.objective=='residual-additive'

    @property
    def resolved_residual_init_fe(self):
        return 4*self.n if self.residual_init_fe==-1 else self.residual_init_fe

    @property
    def resolved_residual_geometry_samples(self):
        return self.residual_geometry_samples or 32*self.n

    @property
    def resolved_residual_archive_size(self):
        return self.residual_archive_size or 8*self.n

    @property
    def uses_replay(self):
        return self.objective in REPLAY_OBJECTIVES

    @property
    def latent_off(self):
        return self.uses_replay and self.replay_variant=='latent-off'

    @property
    def fresh_generation_latent(self):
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
        return 'rank' if self.objective=='rl-eda' else 'raw'

    def to_dict(self):
        return {**asdict(self),'cross_training':self.resolved_cross_training,'reward':self.resolved_reward,
                'trajectory_training':self.resolved_trajectory_training,
                'latent_dim':self.latent_dim if self.policy_arch=='continuous-ar' else None,
                'kl_reference':'training' if self.objective=='joint-ratio' or self.uses_posterior_ppo else self.kl_reference}


HELP = {'latent_dim': 'continuous-ar Gaussian latent dimension',
 'latent_conditioning': 'Continuous latent conditioning: linear or context-dependent bilinear',
 'latent_interaction_rank': 'Rank of the bilinear continuous latent adapter',
 'objective': ', '.join(OBJECTIVE_IDS),
 'diffusion_steps': 'Number of monotone reveal steps for masked diffusion',
 'attention_heads': 'Masked diffusion Transformer attention heads',
 'ffn_dim': 'Masked diffusion Transformer feedforward width',
 'trajectory_training': 'Diffusion schedule: same, cross (independent), posterior (MH), or auto by objective',
 'trajectory_refresh_every': 'Adam epochs between cross-trajectory schedule draws',
 'utility_scale': 'Fixed fitness scale for posterior PPO or diffusion-path-ratio',
 'ppo_clip': 'Per-position PPO ratio clip radius for posterior objectives',
 'ppo_entropy_coef': 'Categorical entropy bonus coefficient for posterior PPO',
 'ppo_uniform_mix': 'Uniform probability mass mixed into every conditional in posterior PPO',
 'posterior_refresh_every': 'Adam epochs between posterior MH refreshes',
 'posterior_mh_steps': 'MH steps per refresh for each evaluated endpoint',
 'posterior_pcn_beta': 'pCN proposal noise coefficient for continuous latent MH',
 'posterior_reveal_block': 'Number of reveal times resampled per diffusion MH proposal',
 'replay_pool_size': 'Maximum unique historical candidates for continuous PPO replay',
 'replay_capacity': 'Size of the replay view after selecting fitness and Hamming-diverse elites',
 'replay_topk': 'Mandatory highest-fitness entries in the replay view',
 'replay_batch_size': 'Historical endpoints drawn per round, with replacement',
 'replay_latent_candidates': 'Gaussian candidates for the frozen replay latent assignment',
 'replay_temperature': 'Softmax fitness temperature for sampling historical endpoints',
 'replay_coef': 'Coefficient of the auxiliary weighted likelihood loss; zero bypasses replay',
 'replay_variant': 'Continuous replay mode: baseline, latent-off, balanced, preference-transfer, fresh-generation, replay-generation, both-generation, or replay-only',
 'replay_ot_eps': 'Balanced replay Sinkhorn epsilon on full-solution NLL',
 'replay_ot_iters': 'Maximum Sinkhorn iterations for balanced replay',
 'reward_temperature': 'Raw fitness softmax temperature for diffusion-weighted-elbo',
 'mi_coef': 'Batch contrastive MI bonus added AFTER signed fitness rank; v1 requires none/fixed; 0 disables',
 'ot_eps': 'Soft Sinkhorn entropic temperature in the units of the selected cost',
 'ot_max_iters': 'Soft Sinkhorn iterations; residual tolerance 1e-6, failure raises an error',
 'soft_coupling_chunk_size': 'Soft bank columns per backward chunk; one optimizer step per epoch',
 'permutation_mode': 'fixed: natural order; independent: uniform generation order per solution and fresh uniform training order every Adam epoch (prior/random pilot only)',
 'instance_seed': 'Benchmark seed independent of training seed',
 'policy_arch': 'continuous-ar or masked-diffusion',
 'latent_pairing_cost': 'continuous bank cost: logprob (default, reverse NLL) or alignment (centered '
                        'raw-fitness reference; output-layer + latent-W gradients)',
 'lookahead_max_probe_kl': 'Trust gate: conditional live||virtual KL summed over bits, mean over behavior '
                           'panel rows',
 'ppo_epochs': 'Full-batch Adam updates per fresh population; use 50 for research comparisons',
 'batch_size': 'Fresh solutions per population',
 'instance': 'Generated instance label; RL-EDA QUBO IDs 1..10',
 'mode': 'Training only; DAG structural diagnostics have been removed',
 'device': 'auto, cpu, cuda, or cuda:index',
 'likelihood_chunk_size': 'Maximum solution/structure pairs per likelihood evaluation chunk',
 'embedding_dim': 'Target variable embedding width in the shared masked MLP',
 'lookahead_ess_ratio': 'Reject virtual candidates with ESS < max(2,ratio*actual_population)',
 'probability_floor': 'continuous-ar hard clamp p(bit=1) to [epsilon,1-epsilon] in '
                      'sampling/scoring/training; 0 disables; RL-EDA-style experiment: 0.001',
 'latent_candidates': 'continuous-ar training bank candidates (>= batch-size for bank modes)',
 'grad_clip': 'Gradient norm cap for each optimizer; 0 disables',
 'optimizer': 'Legacy CLI selector; both objectives use full-batch Adam',
 'budget': 'Attempted queries including duplicate samples and cache hits',
 'latent_refresh_every': 'continuous-ar training latent refresh interval in Adam epochs',
 'adam_state': 'reset once per population (only supported mode)',
 'problem': 'qubo, nk, or nk3',
 'hidden': 'Shared masked MLP hidden width',
 'latent_pairing': 'continuous-ar assignment: random, hungarian, sinkhorn-soft, or finite-step lookahead (alignment '
                   'proposals); optimized matchers require prior/filter',
 'save_every': 'Checkpoint interval in populations',
 'ppo_kl_coef': 'KL coefficient for ratio and PPO objectives',
 'epistasis': 'NK epistasis K; RL-EDA QUBO type t',
 'cross_training': 'auto: none for rl-eda, prior for joint-ratio; prior draws Gaussian training latents',
 'lookahead_steps': 'Virtual full-policy Adam horizon H; does not count as real generator updates',
 'lookahead_selector': 'nonlinear proxy or linear control; same proposals/virtual Adam updates/gates',
 'cache': 'Unsupported for continuous training; every generated solution counts as one evaluation',
 'layers': 'Shared masked MLP hidden-layer count',
 'lookahead_candidates': 'Maximum deduplicated baseline/random/swap proposals per refresh (lookahead only)',
 'out': 'Exact output path override; omit for algorithm_problem_start-time naming; existing directories are '
        'rejected',
 'lr': 'Generator Adam learning rate',
 'lookahead_bestof': 'In-sample SNIS expected best-of-K proxy; v1 requires K=2',
 'kl_reference': 'rl-eda KL reference: generation or training; joint-ratio and posterior PPO use training',
 'residual_init_fe': 'Uniform initialization FE; -1 uses 4*n',
 'residual_geometry_samples': 'Independent model samples for marginal Jacobian and Fisher; 0 uses 32*n',
 'residual_archive_size': 'Recent evaluated observations for additive ridge; 0 uses 8*n',
 'residual_kl_samples': 'Independent model samples for joint KL line search',
 'residual_chunk_size': 'Endpoints per residual geometry and score computation chunk',
 'residual_damping': 'Positive diagonal Fisher damping',
 'residual_kl_delta': 'Joint old-to-new KL trust-region radius',
 'residual_backtracks': 'Maximum step halvings after the quadratic KL proposal',
 'residual_kappa': 'Multiplier for the shrunk dependency direction',
 'residual_direction': 'split with adaptive dependency shrinkage, or preconditioned (kappa=alpha=1)',
 'threads': 'PyTorch CPU thread count',
 'log_every': 'Terminal and metrics.txt interval in populations; CSV always logs every population',
 'reward': 'auto selects signed rank for rl-eda and raw fitness for joint-ratio and diffusion',
 'instance_source': 'generated, file, or rl-eda',
 'instance_path': 'Local instance file/directory; rl-eda QUBO defaults to instances/QUBO',
 'seed': 'Initialization and sampling seed',
 'n': 'Number of variables'}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    config = Config()
    for field in fields(config):
        value = getattr(config, field.name)
        kwargs = {"default": value, "help": HELP[field.name]}
        if field.name=='batch_size':
            kwargs["default"] = None
        if isinstance(value, bool):
            kwargs["action"] = "store_true"
        else:
            kwargs["type"] = type(value) if value is not None else str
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
