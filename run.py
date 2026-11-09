"""CLI configuration and validation, performed before model allocation."""
import argparse
from dataclasses import asdict, dataclass
import math


@dataclass
class Config:
    mode: str = "train"
    checkpoint: str | None = None
    diag_batch_size: int = 32
    diag_batches: int = 200
    reference_batches: int = 2000
    diag_seed: int = 0
    diag_baseline: float | None = None
    save_gradients: bool = False
    problem: str = "qubo"
    n: int = 16
    epistasis: int = 2
    instance: str = "0"
    instance_source: str = "generated"
    instance_path: str | None = None
    instance_seed: int = 123
    latent: str = "none"
    num_latents: int = 4
    latent_dim: int = 8
    estimator: str = "joint"
    mc_latents: int = 8
    importance_clip: float | None = None
    updates_per_batch: int = 1
    hidden: int = 64
    layers: int = 2
    embedding_dim: int = 16
    dropout: float = 0.0
    budget: int = 1024
    batch_size: int = 64
    lr: float = 0.001
    baseline: str = "ema"
    utility: str = "raw"
    grad_clip: float = 10.0
    seed: int = 0
    device: str = "auto"
    diag_every: int = 0
    diag_samples: int = 16
    log_every: int = 1
    save_every: int = 10
    out: str | None = None
    cache: bool = False
    threads: int = 1

    def validate(self):
        if self.mode not in ("train", "diagnose-gradient"):
            raise ValueError("mode must be train or diagnose-gradient")
        if self.mode == "train" and self.checkpoint:
            raise ValueError("--checkpoint is supported only in --mode diagnose-gradient; training starts fresh")
        if self.mode == "diagnose-gradient":
            for name in ("diag_batch_size", "threads", "log_every"):
                if getattr(self, name) < 1:
                    raise ValueError(f"{name} must be positive")
            if self.diag_batches < 2 or self.reference_batches < 2:
                raise ValueError("diag-batches and reference-batches must each be at least 2")
            if not 0 <= self.diag_seed < 2**32:
                raise ValueError("diag-seed must lie in [0, 2**32)")
            if self.diag_baseline is not None and not math.isfinite(self.diag_baseline):
                raise ValueError("diag-baseline must be finite")
            if self.utility != "raw":
                raise ValueError("diagnose-gradient requires --utility raw; batch utilities change the fixed objective")
            if self.baseline not in ("ema", "none"):
                raise ValueError("baseline must be ema or none")
            if self.checkpoint:
                # The saved architecture, problem and prior override fresh-policy options.
                return self
            if self.latent in ("continuous", "random-permutation"):
                raise ValueError("diagnose-gradient requires enumerable finite latents for Exact Marginal PG")
        choices = {"problem": ("qubo", "nk", "nk3"),
                   "latent": ("none", "categorical", "fixed-permutation", "random-permutation", "continuous"),
                   "estimator": ("joint", "exact", "mc", "cross-is"),
                   "baseline": ("ema", "none"), "utility": ("raw", "normalized", "rank"),
                   "instance_source": ("generated", "file", "rl-eda")}
        for key, values in choices.items():
            if getattr(self, key) not in values:
                raise ValueError(f"{key} must be one of {values}")
        for key in ("n", "num_latents", "latent_dim", "mc_latents", "hidden", "layers", "embedding_dim",
                    "budget", "batch_size", "updates_per_batch", "diag_samples", "log_every", "save_every", "threads"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        if self.diag_every < 0 or not 0 <= self.dropout < 1:
            raise ValueError("diag_every must be nonnegative; dropout must lie in [0,1)")
        if self.dropout != 0:
            raise ValueError("dropout must be 0: stochastic dropout breaks sample/likelihood consistency")
        if self.lr <= 0 or not math.isfinite(self.lr) or self.grad_clip < 0 or not math.isfinite(self.grad_clip):
            raise ValueError("lr must be positive and grad_clip nonnegative (both finite)")
        if self.problem != "qubo" and not 0 <= self.epistasis < self.n:
            raise ValueError("NK epistasis must satisfy 0 <= K < n")
        if self.estimator == "exact" and self.latent in ("continuous", "random-permutation"):
            raise ValueError("exact requires an enumerable latent distribution")
        if self.updates_per_batch > 1 and self.estimator != "cross-is":
            raise ValueError("updates_per_batch > 1 requires cross-is with frozen marginal behavior correction")
        if self.importance_clip is not None and (self.estimator != "cross-is" or self.importance_clip <= 0 or not math.isfinite(self.importance_clip)):
            raise ValueError("importance_clip must be positive and is only valid for cross-is")
        if self.latent == "fixed-permutation" and self.num_latents > math.factorial(self.n):
            raise ValueError("num_latents exceeds n! distinct permutations")
        if not self.instance_path and (self.instance_source == "file" or (self.instance_source == "rl-eda" and self.problem != "qubo")):
            raise ValueError("instance-path is required for file sources and RL-EDA NK/NK3; QUBO defaults to instances/QUBO")
        if self.instance_source == "generated" and self.instance_path:
            raise ValueError("instance-path requires --instance-source file or rl-eda")
        return self

    def to_dict(self):
        return asdict(self)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    defaults = Config()
    groups = {
        "Mode": "mode checkpoint",
        "Problem": "problem n epistasis instance instance_source instance_path instance_seed",
        "Latent": "latent num_latents latent_dim",
        "Estimator": "estimator mc_latents importance_clip updates_per_batch",
        "Policy": "hidden layers embedding_dim dropout",
        "Training": "budget batch_size lr baseline utility grad_clip seed device cache threads",
        "Diagnostics": "diag_every diag_samples log_every save_every out",
        "Frozen gradient comparison": "diag_batch_size diag_batches reference_batches diag_seed diag_baseline save_gradients",
    }
    help_text = {
        "mode": "train or diagnose-gradient (paired gradients at one frozen policy)",
        "checkpoint": "Trusted local checkpoint for diagnose-gradient; saved policy/prior/problem take precedence",
        "diag_batch_size": "Population size B for each paired diagnostic and MC reference batch",
        "diag_batches": "Independent paired Joint/Exact gradient batches (at least 2)",
        "reference_batches": "Additional independent exact-marginal MC reference batches on large spaces (at least 2)",
        "diag_seed": "Seed for diagnostic sampling, independent of policy initialization/training seed",
        "diag_baseline": "Fixed scalar baseline; default is checkpoint baseline or zero for a fresh policy",
        "save_gradients": "Also save paired raw gradient matrices and reference vector to gradient_vectors.npz",
        "problem": "qubo, nk, or nk3", "n": "Number of decision variables",
        "latent": "none, categorical, fixed-permutation, random-permutation, continuous",
        "num_latents": "Fixed support size K for categorical/fixed-permutation latents",
        "latent_dim": "Gaussian latent dimension d",
        "hidden": "Width of each shared autoregressive MLP hidden layer",
        "layers": "Number of MLP hidden layers", "embedding_dim": "Learned conditioning feature width",
        "batch_size": "Solutions queried in each fresh population",
        "lr": "Adam learning rate", "seed": "Network initialization and training sampling seed",
        "instance_seed": "Benchmark generation base seed, independent of training seed",
        "estimator": "joint, exact, mc (finite-L biased), cross-is (exact finite proposal marginal)",
        "baseline": "ema (previous batches only) or none", "utility": "raw, normalized, or rank (latter two change objective)",
        "instance_source": "generated, file, or rl-eda", "instance_path": "Instance file/directory; rl-eda QUBO defaults to bundled instances/QUBO",
        "instance": "Instance identifier; RL-EDA QUBO uses 1..10; generated accepts any label",
        "epistasis": "NK interactions K; RL-EDA QUBO instance type t",
        "mc_latents": "Independent proposal latent count L", "importance_clip": "Upper full-solution weight cap (biased)",
        "updates_per_batch": "Optimizer steps; >1 requires cross-is",
        "dropout": "Must be zero for consistent conditional likelihoods",
        "cache": "Cache rewards; budget still counts attempted queries",
        "diag_every": "Diagnostic interval in batches, 0 disables", "diag_samples": "Independent gradient replicates; exact oracle only if D^n <= 4096",
        "log_every": "Terminal interval in batches (CSV always records every batch)",
        "save_every": "Checkpoint interval in batches", "out": "New output directory; existing paths are rejected",
        "device": "auto, cpu, cuda, or cuda:index", "grad_clip": "Gradient norm cap, 0 disables",
        "threads": "PyTorch CPU thread count", "budget": "Attempted query budget (including cache hits)",
    }
    for title, fields in groups.items():
        group = p.add_argument_group(title)
        for name in fields.split():
            value = getattr(defaults, name)
            kw = {"default": value, "help": help_text.get(name, name.replace("_", " "))}
            if isinstance(value, bool):
                kw["action"] = "store_true"
            else:
                kw["type"] = float if name in ("importance_clip", "diag_baseline") else (type(value) if value is not None else str)
            group.add_argument("--" + name.replace("_", "-"), **kw)
    return p


def main():
    cli = parser()
    config = Config(**vars(cli.parse_args()))
    try:
        config.validate()
        if config.mode == "diagnose-gradient":
            from diagnostics import diagnose_gradient
            diagnose_gradient(config)
        else:
            from trainer import train
            train(config)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
