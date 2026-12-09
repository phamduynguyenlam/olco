"""QACT training through the shared OLCO runner, with its own run names and columns."""
import hashlib

from environment.continuous_runner import train_continuous
from utils.run_naming import experiment_name, problem_label
from .config import METHOD, REFERENCE_ALGORITHM
from .strategy import QuadraticConditionalOLCO


QUADRATIC_FIELDS = ('quadratic_loss','quadratic_loss_weighted','quadratic_mixed_diff_rms',
    'quadratic_mixed_diff_abs_max','quadratic_mixed_diff_mean_abs',
    'quadratic_logq_mixed_diff_before_rms','quadratic_logq_mixed_diff_before_abs_max',
    'quadratic_logq_mixed_diff_before_mean_abs','quadratic_logq_mixed_diff_after_rms',
    'quadratic_logq_mixed_diff_after_abs_max','quadratic_logq_mixed_diff_after_mean_abs',
    'quadratic_bank_size','quadratic_bank_uniform_count','quadratic_cubes_per_step','quadratic_active_steps',
    'quadratic_reference_seconds','quadratic_training_seconds','quadratic_extra_likelihood_evaluations',
    'quadratic_extra_oracle_evaluations','sequential_nll_kl_after')


def qact_metadata(config):
    return dict(algorithm=METHOD,objective=METHOD,objective_id=f'{METHOD}-v1',
        reference_algorithm=REFERENCE_ALGORITHM,
        training_phases='ppo-then-nll+kl+quadratic-structure',
        nll_phase_kl=('behavior||live mean-variables on fixed post-PPO prefixes' if config.nll_kl_enabled
                      else 'none'),
        structural_prior='third-order-mixed-difference-of-joint-log-ratio',
        structural_reference='post-ppo-frozen',
        structural_vertex_order='000,100,010,001,110,101,011,111',
        structural_bank='per-round; bases uniform/post-PPO mixture; triples uniform without replacement',
        structural_schedule=(f'every {config.quadratic_every} NLL epoch(s); '
                             f'effective average coefficient {config.quadratic_coef/config.quadratic_every:g}')
        if config.structural_enabled else 'disabled',
        structural_oracle_evaluations=0)


def qact_run_directory_name(config, started_at=None):
    problem = problem_label(config.problem,config.n,config.epistasis,config.instance_source,
                            config.instance,config.seed)
    settings = {k:v for k,v in config.to_dict().items() if k not in
                ('out','device','log_every','save_every','threads','seed')}
    tag = hashlib.sha256(repr(settings).encode()).hexdigest()[:6]
    return experiment_name(f'{METHOD}-{config.sequential_teacher}-q{config.quadratic_coef:g}-{tag}',
                           problem,started_at)


def train(config, resume=None):
    return train_continuous(config.validate(),resume,strategy_factory=QuadraticConditionalOLCO,
                            extra_columns=QUADRATIC_FIELDS,extra_metadata=qact_metadata(config),
                            run_name=qact_run_directory_name)
