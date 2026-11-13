"""Standalone CLI/config; no DAG or main_olco configuration dependencies."""
import argparse
from dataclasses import asdict, dataclass
import math


@dataclass
class Config:
    problem: str = "qubo"
    n: int = 128
    epistasis: int = 5
    instance: str = "1"
    instance_source: str = "generated"
    instance_path: str | None = None
    instance_seed: int = 123
    budget: int = 10000
    batch_size: int = 10
    top_k: int = 16
    actor_hidden: int = 20
    actor_layers: int = 2
    actor_epochs: int = 10
    actor_lr: float = .001
    ppo_clip: float = .2
    ppo_kl_coef: float = 1.
    rank_coef: float = .5
    critic_lr: float = .001
    critic_steps: int = 4
    buffer_size: int = 64
    critic_min_buffer: int = 4
    critic_batch_size: int = 16
    target_tau: float = .01
    grad_clip: float = 10.
    cache: bool = False
    seed: int = 0
    device: str = "auto"
    threads: int = 1
    log_every: int = 1
    save_every: int = 10
    out: str | None = None

    def validate(self):
        if self.problem not in ("qubo", "nk"):
            raise ValueError("Only binary qubo/nk are supported")
        for name in ("n", "budget", "batch_size", "top_k", "actor_hidden", "actor_layers", "actor_epochs",
                     "critic_steps", "buffer_size", "critic_min_buffer", "critic_batch_size",
                     "threads", "log_every", "save_every"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.budget < 10:
            raise ValueError("budget must cover the 10-query initialization")
        if self.critic_min_buffer > self.buffer_size:
            raise ValueError("critic_min_buffer exceeds buffer_size")
        for name in ("actor_lr", "critic_lr"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("ppo_kl_coef", "rank_coef", "grad_clip"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(self.ppo_clip) or not 0 < self.ppo_clip < 1:
            raise ValueError("ppo_clip must be in (0,1)")
        if not math.isfinite(self.target_tau) or not 0 < self.target_tau <= 1:
            raise ValueError("target_tau must be in (0,1]")
        if self.instance_source not in ("generated", "file", "rl-eda"):
            raise ValueError("Unknown instance_source")
        if self.problem == "nk" and not 0 <= self.epistasis < self.n:
            raise ValueError("NK requires 0 <= epistasis < n")

    def to_dict(self):
        return asdict(self)


def parser():
    result = argparse.ArgumentParser(description="Batch Bellman rank actor-critic (binary online optimization)")
    for name, field in Config.__dataclass_fields__.items():
        option = "--" + name.replace("_", "-")
        if isinstance(field.default, bool):
            result.add_argument(option, action=argparse.BooleanOptionalAction, default=field.default)
        else:
            result.add_argument(option, type=type(field.default) if field.default is not None else str,
                                default=field.default)
    return result
