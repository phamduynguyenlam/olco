"""QACT configuration: sequential-ct-nll settings plus the structural regularizer."""
import argparse
from dataclasses import dataclass, fields
import math

from main_olco import Config, parser as olco_parser


REFERENCE_ALGORITHM = 'sequential-ct-nll'
METHOD = 'qact'


@dataclass
class QACTConfig(Config):
    # QACT always runs the sequential reference algorithm internally; the
    # reused OLCO modules branch on this value.
    algorithm: str = REFERENCE_ALGORITHM
    # Teacher oracle audits spend extra objective calls; off for FE-matched runs.
    teacher_audit: bool = False
    quadratic_coef: float = .01
    quadratic_bank_size: int = 16
    quadratic_cubes_per_step: int = 4
    quadratic_uniform_mix: float = .2
    quadratic_every: int = 1
    nll_epochs: int = 50
    sequential_kl_samples: int = 10

    def validate(self):
        super().validate()
        if self.algorithm!=REFERENCE_ALGORITHM:
            raise ValueError(f'QACT extends {REFERENCE_ALGORITHM}; --algorithm cannot be changed')
        if self.problem!='qubo':
            raise ValueError('QACT is restricted to binary QUBO problems')
        if self.latent_dim!=0 or self.cross_training!='none':
            raise ValueError('QACT disables latent conditioning; use --latent-dim 0')
        if self.n<3:
            raise ValueError('QACT third-order cubes require n >= 3')
        if (isinstance(self.quadratic_coef,bool) or not isinstance(self.quadratic_coef,(int,float))
                or not math.isfinite(self.quadratic_coef) or self.quadratic_coef<0):
            raise ValueError('quadratic-coef must be finite and nonnegative')
        for name in ('quadratic_bank_size','quadratic_cubes_per_step','quadratic_every','nll_epochs'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError(f'{name.replace("_","-")} must be a positive integer')
        if self.quadratic_cubes_per_step>self.quadratic_bank_size:
            raise ValueError('quadratic-cubes-per-step cannot exceed quadratic-bank-size')
        if (isinstance(self.quadratic_uniform_mix,bool) or not isinstance(self.quadratic_uniform_mix,(int,float))
                or not 0<=self.quadratic_uniform_mix<=1):
            raise ValueError('quadratic-uniform-mix must be a probability in [0, 1]')
        if type(self.sequential_kl_samples) is not int or self.sequential_kl_samples<0:
            raise ValueError('sequential-kl-samples must be a nonnegative integer')
        return self

    @property
    def structural_enabled(self):
        return self.quadratic_coef>0

    @property
    def nll_kl_enabled(self):
        return self.sequential_kl_samples>0 and self.ppo_kl_coef>0


QACT_FIELDS = tuple(field.name for field in fields(QACTConfig) if field.name not in
                    {field.name for field in fields(Config)})


def parser():
    """Reuse every OLCO flag; add QACT flags and its defaults."""
    cli = olco_parser()
    cli.description = 'Quadratic-Aware Conditional Transfer (QACT) for binary QUBO.'
    cli.set_defaults(algorithm=REFERENCE_ALGORITHM,teacher_audit=False)
    for action in cli._actions:
        if action.dest=='algorithm':
            action.help = argparse.SUPPRESS
    helps = dict(
        quadratic_coef='lambda_Q for the third-order joint-log-ratio penalty; 0 disables it entirely',
        quadratic_bank_size='cubes per round-level structural bank',
        quadratic_cubes_per_step='cubes sampled from the bank per structural update',
        quadratic_uniform_mix='Bernoulli probability that a cube base is uniform rather than post-PPO',
        quadratic_every='apply the structural term every k NLL epochs (1 = every epoch)',
        nll_epochs='Adam steps in the NLL phase',
        sequential_kl_samples='post-PPO reference prefixes for the NLL-phase KL; 0 disables it')
    for field in fields(QACTConfig):
        if field.name in QACT_FIELDS:
            cli.add_argument('--'+field.name.replace('_','-'),type=type(field.default),
                             default=field.default,help=helps[field.name])
    return cli
