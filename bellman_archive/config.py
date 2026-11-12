"""Configuration isolated from the OLCO command line."""
from dataclasses import asdict, dataclass
import math


@dataclass
class Config:
    problem: str = "qubo"
    n: int = 16
    epistasis: int = 2
    instance: str = "0"
    instance_source: str = "generated"
    instance_path: str | None = None
    instance_seed: int = 123
    budget: int = 1000
    batch_size: int = 10
    hidden: int = 32
    updates: int = 1
    teacher_samples: int = 10
    lr: float = 0.001
    scale: float = 1.0
    tau: float = 1.0
    gamma: float = 0.5
    seed: int = 0
    device: str = "auto"
    threads: int = 1
    log_every: int = 1
    save_every: int = 10
    out: str | None = None

    def validate(self):
        if self.problem not in ("qubo", "nk"):
            raise ValueError("Only binary qubo/nk are supported; nk3 is not binary")
        for name in ("n", "budget", "batch_size", "hidden", "updates", "teacher_samples", "threads", "log_every", "save_every"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.updates != 1:
            raise ValueError("Batch-source Bellman requires exactly one gradient step per round; --updates must be 1")
        for name in ("lr", "scale", "tau"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("gamma",):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0,1]")
        if not math.isfinite(self.scale * self.tau) or self.scale * self.tau <= 0:
            raise ValueError("scale*tau must be finite and positive")
        if self.instance_source not in ("generated", "file", "rl-eda"):
            raise ValueError("Unknown instance_source")
        if self.problem == "nk" and not 0 <= self.epistasis < self.n:
            raise ValueError("NK requires 0 <= epistasis < n")

    def to_dict(self):
        return asdict(self)
