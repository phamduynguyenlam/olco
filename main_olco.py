"""Online random-permutation sparse-DAG policy with a bounded dense residual."""
import argparse
from dataclasses import asdict, dataclass, fields
import math


@dataclass
class Config:
    mode: str = "train"
    checkpoint: str | None = None
    problem: str = "qubo"
    n: int = 16
    epistasis: int = 2
    instance: str = "0"
    instance_source: str = "generated"
    instance_path: str | None = None
    instance_seed: int = 123
    optimizer: str = "ppo"
    policy_mode: str = "hybrid"
    graph_mode: str = "fixed"
    graph_edge_prob: float = .05
    graph_lr: float = .001
    graph_sparsity_coef: float = 0.0
    graph_entropy_coef: float = 0.0
    order_mode: str = "random"
    beta_mode: str = "learned"
    beta_init: float = .1
    beta_fixed: float = .1
    beta_penalty: float = 0.0
    residual_bound: float = 2.0
    ppo_clip: float = .2
    ppo_epochs: int = 4
    ppo_minibatch_size: int = 32
    ppo_reduction: str = "mean"
    hidden: int = 64
    layers: int = 2
    embedding_dim: int = 16
    likelihood_chunk_size: int = 128
    budget: int = 1024
    batch_size: int = 32
    lr: float = .001
    baseline: str = "ema"
    utility: str = "raw"
    grad_clip: float = 10.0
    seed: int = 0
    device: str = "auto"
    diag_every: int = 0
    diag_samples: int = 16
    diag_structures: int = 8
    log_every: int = 1
    save_every: int = 10
    out: str | None = None
    cache: bool = False
    threads: int = 1

    def validate(self):
        choices = {"mode": ("train", "diagnose-structure"), "problem": ("qubo", "nk", "nk3"),
            "instance_source": ("generated", "file", "rl-eda"), "optimizer": ("ppo", "reinforce"),
            "policy_mode": ("hybrid", "sparse-only", "dense-only"), "graph_mode": ("fixed", "learned"),
            "order_mode": ("random", "fixed"), "beta_mode": ("learned", "fixed", "zero"),
            "ppo_reduction": ("mean", "sum"), "baseline": ("ema", "none"), "utility": ("raw", "normalized", "rank")}
        for key, options in choices.items():
            if getattr(self, key) not in options:
                raise ValueError(f"{key} must be one of {options}")
        for name in ("n", "hidden", "layers", "embedding_dim", "likelihood_chunk_size", "budget", "batch_size",
                     "ppo_epochs", "ppo_minibatch_size", "diag_samples", "diag_structures", "log_every", "save_every", "threads"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("lr", "graph_lr", "residual_bound"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("grad_clip", "beta_penalty", "graph_sparsity_coef", "graph_entropy_coef"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 <= self.graph_edge_prob <= 1 or (self.graph_mode == "learned" and not 0 < self.graph_edge_prob < 1):
            raise ValueError("graph-edge-prob must lie in [0,1], strictly inside for learned graphs")
        if not 0 < self.beta_init < 1 or not 0 <= self.beta_fixed <= 1 or not 0 < self.ppo_clip < 1:
            raise ValueError("beta-init and ppo-clip must lie in (0,1); beta-fixed in [0,1]")
        if self.diag_every < 0 or not 0 <= self.seed < 2**32:
            raise ValueError("diag-every must be nonnegative and seed must lie in [0,2**32)")
        if self.mode == "diagnose-structure":
            if not self.checkpoint:
                raise ValueError("diagnose-structure requires --checkpoint")
            return self
        if self.checkpoint:
            raise ValueError("Training always starts fresh; --checkpoint is for diagnose-structure")
        if self.problem != "qubo" and not 0 <= self.epistasis < self.n:
            raise ValueError("NK epistasis must satisfy 0 <= K < n")
        if not self.instance_path and (self.instance_source == "file" or (self.instance_source == "rl-eda" and self.problem != "qubo")):
            raise ValueError("instance-path is required for file sources and RL-EDA NK/NK3; QUBO defaults to instances/QUBO")
        if self.instance_source == "generated" and self.instance_path:
            raise ValueError("instance-path requires --instance-source file or rl-eda")
        if self.policy_mode == "dense-only" and self.graph_mode == "learned":
            raise ValueError("dense-only ignores graphs; use graph-mode fixed for this ablation")
        return self

    def to_dict(self):
        return asdict(self)


HELP = {
    "mode": "train or frozen checkpoint diagnose-structure", "checkpoint": "Trusted DAG-residual checkpoint; training never resumes/pretrains",
    "problem": "qubo, nk, or nk3", "n": "Number of variables", "epistasis": "NK epistasis K; RL-EDA QUBO type t",
    "instance": "Generated instance label; RL-EDA QUBO IDs 1..10", "instance_source": "generated, file, or rl-eda",
    "instance_path": "Local instance file/directory; rl-eda QUBO defaults to instances/QUBO",
    "instance_seed": "Benchmark seed independent of training seed", "optimizer": "ppo (per-variable surrogate) or reinforce (joint PG)",
    "policy_mode": "hybrid, sparse-only, or dense-only", "graph_mode": "fixed or learned Bernoulli DAG prior",
    "graph_edge_prob": "Initial/fixed probability for each eligible directed edge", "graph_lr": "Separate graph Adam learning rate",
    "graph_sparsity_coef": "Penalty on exact expected graph edge count", "graph_entropy_coef": "Bonus on expected conditional graph entropy",
    "order_mode": "random per-candidate permutation, or fixed natural-order ablation", "beta_mode": "learned, fixed, or zero (hybrid only)",
    "beta_init": "Initial per-variable sigmoid gate in learned mode", "beta_fixed": "Per-variable constant gate for fixed-beta ablation",
    "beta_penalty": "Penalty coefficient on sum of effective beta gates", "residual_bound": "Dense logits bounded by c*tanh(.)",
    "ppo_clip": "Per-decision ratio clipping epsilon", "ppo_epochs": "Generator epochs per fresh population (PPO only)",
    "ppo_minibatch_size": "Generator minibatch size; keeps old rollout structures/contexts", "ppo_reduction": "mean over decisions or sum then population mean",
    "hidden": "Branch MLP hidden width", "layers": "Branch MLP hidden layer count", "embedding_dim": "Variable embedding width in each branch",
    "likelihood_chunk_size": "Maximum solution/structure pairs per likelihood evaluation chunk",
    "budget": "Attempted queries including duplicate samples and cache hits", "batch_size": "Fresh solutions per population",
    "lr": "Generator Adam learning rate", "baseline": "ema of PREVIOUS populations, or none", "utility": "raw, normalized, or rank (last two are alternative surrogates)",
    "grad_clip": "Gradient norm cap for each optimizer; 0 disables", "seed": "Initialization and sampling seed",
    "device": "auto, cpu, cuda, or cuda:index", "diag_every": "Extra structural diagnostics every N populations; 0 disables",
    "diag_samples": "Samples per fixed structure in standalone diagnostics", "diag_structures": "Number of alternative structures in diagnostics",
    "log_every": "Terminal interval in populations; CSV always logs every population", "save_every": "Checkpoint interval in populations",
    "out": "New output directory; existing directories are rejected", "cache": "Cache objectives but retain attempted-query stopping budget",
    "threads": "PyTorch CPU thread count",
}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    config = Config()
    for field in fields(config):
        value = getattr(config, field.name)
        kwargs = {"default": value, "help": HELP[field.name]}
        if isinstance(value, bool):
            kwargs["action"] = "store_true"
        else:
            kwargs["type"] = type(value) if value is not None else str
        p.add_argument("--" + field.name.replace("_", "-"), **kwargs)
    return p


def main():
    cli = parser()
    config = Config(**vars(cli.parse_args()))
    try:
        config.validate()
        if config.mode == "train":
            from environment.runner import train
            train(config)
        else:
            from utils.diagnostics import diagnose_checkpoint
            diagnose_checkpoint(config)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
