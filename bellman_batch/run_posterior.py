"""python -m bellman_batch.run_posterior --help"""
import argparse
from dataclasses import dataclass, asdict
import math
from .posterior_trainer import train


@dataclass
class PosteriorConfig:
    problem: str = 'qubo'
    n: int = 16
    epistasis: int = 5
    instance: str = '1'
    instance_source: str = 'generated'
    instance_path: str | None = None
    instance_seed: int = 123
    budget: int = 1000
    batch_size: int = 10
    gamma: float = .9
    teacher_samples: int = 2
    teacher_every: int = 20
    hidden: int = 20
    embedding: int = 32
    lr: float = .001
    uniform_prob: float = .1
    proposal_limit: int = 100
    posterior_atol: float = .01
    posterior_rtol: float = 2e-5
    seed: int = 0
    device: str = 'auto'
    threads: int = 1
    log_every: int = 1
    save_every: int = 10
    out: str | None = None

    def validate(self):
        if self.problem != 'qubo':
            raise ValueError('Posterior mode supports binary QUBO only')
        for name in ('n', 'budget', 'batch_size', 'teacher_samples', 'teacher_every', 'hidden',
                     'embedding', 'proposal_limit', 'threads', 'log_every', 'save_every'):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.n < 4 or self.budget < 10:
            raise ValueError('Need domain size and budget >=10 for distinct initialization (n>=4)')
        for name in ('gamma', 'uniform_prob'):
            if not math.isfinite(getattr(self, name)) or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in [0,1]')
        for name in ('lr', 'posterior_atol', 'posterior_rtol'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if self.instance_source not in ('generated', 'file', 'rl-eda'):
            raise ValueError('Unknown instance source')

    def to_dict(self):
        return asdict(self)


def main():
    parser = argparse.ArgumentParser(description='Geometric-horizon QUBO posterior Bellman distribution learning')
    for name, field in PosteriorConfig.__dataclass_fields__.items():
        parser.add_argument('--'+name.replace('_', '-'), default=field.default,
                            type=type(field.default) if field.default is not None else str)
    config = PosteriorConfig(**vars(parser.parse_args()))
    try:
        config.validate()
    except ValueError as error:
        parser.error(str(error))
    train(config)


if __name__ == '__main__':
    main()
