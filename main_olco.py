"""PV-DAG v2: per-variable dense backbone and gated sparse DAG correction."""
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
    adam_state: str = "reset"
    cross_training: str = "auto"
    latent_dim: int = 16
    latent_candidates: int = 40
    latent_refresh_every: int = 5
    latent_pairing: str = "random"
    latent_pairing_cost: str = "logprob"
    lookahead_candidates: int = 8
    lookahead_steps: int = 1
    lookahead_bestof: int = 2
    lookahead_ess_ratio: float = 0.5
    lookahead_max_probe_kl: float = 0.1
    lookahead_selector: str = "nonlinear"
    kl_reference: str = "generation"
    probability_floor: float = 0.0
    posterior_perm_moves: int = 4
    posterior_dag_moves: int = 2
    posterior_dag_block_size: int = 64
    posterior_global_moves: int = 1
    policy_arch: str = "pervar-dag"
    policy_mode: str = "hybrid"
    dense_hidden: int = 20
    sparse_hidden: int = 8
    pervar_layers: int = 2
    gamma_mode: str = "learned"
    gamma_init: float = .5
    gamma_fixed: float = .5
    gamma_penalty: float = 0.0
    sparse_bound: float = 2.0
    legacy_encoding: str = "matched-v1"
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
    ppo_kl_coef: float = 1.0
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
    reward: str = "raw"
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
            "kl_reference": ("generation", "training"),
            "latent_pairing": ("random", "hungarian", "lookahead"),
            "latent_pairing_cost": ("logprob", "alignment"),
            "lookahead_selector": ("nonlinear", "linear"),
            "instance_source": ("generated", "file", "rl-eda"), "optimizer": ("ppo", "reinforce", "rl-eda"),
            "adam_state": ("reset", "persistent"),
            "cross_training": ("auto", "none", "posterior", "prior", "low-pop-likelihood"),
            "policy_arch": ("shared-v1", "pervar-legacy", "pervar-dag", "continuous-ar"),
            "gamma_mode": ("learned", "fixed", "zero"), "legacy_encoding": ("matched-v1", "masked"),
            "policy_mode": ("hybrid", "sparse-only", "dense-only"), "graph_mode": ("fixed", "learned"),
            "order_mode": ("random", "fixed"), "beta_mode": ("learned", "fixed", "zero"),
            "ppo_reduction": ("mean", "sum"), "baseline": ("ema", "none"), "reward": ("raw", "rank"), "utility": ("raw", "normalized", "rank")}
        for key, options in choices.items():
            if getattr(self, key) not in options:
                raise ValueError(f"{key} must be one of {options}")
        if self.reward == "rank" and self.utility != "raw":
            raise ValueError("--reward rank requires --utility raw; rank weights already replace the reward utility")
        if self.resolved_cross_training == "posterior" and self.optimizer != "ppo":
            raise ValueError("Posterior cross-training requires --optimizer ppo; use --cross-training none for REINFORCE")
        if self.policy_arch == 'continuous-ar':
            if self.latent_pairing in ('hungarian','lookahead') and self.resolved_cross_training == 'none':
                raise ValueError('Optimized latent pairing requires prior or low-pop-likelihood; none retains generation pairs')
            if self.optimizer != 'rl-eda' or self.resolved_cross_training not in ('none','prior','low-pop-likelihood'):
                raise ValueError('continuous-ar requires optimizer rl-eda and cross-training none/prior/low-pop-likelihood')
            if self.problem == 'nk3' or self.adam_state != 'reset' or self.cache or self.diag_every or self.mode != 'train' or self.graph_mode != 'fixed':
                raise ValueError('continuous-ar pilot requires binary train mode, reset Adam, no cache/graph learning/structural diagnostics')
            if self.ppo_reduction != 'mean' or self.graph_sparsity_coef or self.graph_entropy_coef or self.gamma_penalty or self.beta_penalty:
                raise ValueError('continuous-ar uses mean bit surrogate and no graph/gate penalties')
            if self.resolved_cross_training != 'none' and self.latent_candidates < min(self.batch_size,self.budget):
                raise ValueError('latent-candidates must be >= the largest actual population for bank modes')
        elif self.optimizer == 'rl-eda' or self.resolved_cross_training == 'low-pop-likelihood':
            raise ValueError('rl-eda optimizer and low-pop-likelihood require continuous-ar')
        if self.policy_arch != 'continuous-ar' and self.latent_pairing != 'random':
            raise ValueError('Optimized latent pairing applies only to continuous-ar')
        if self.latent_pairing=='lookahead' and self.latent_pairing_cost!='alignment':
            raise ValueError('Lookahead v1 requires --latent-pairing-cost alignment for baseline proposals')
        if self.lookahead_candidates<1 or self.lookahead_steps<1 or self.lookahead_bestof!=2:
            raise ValueError('Lookahead requires positive candidates/steps and bestof=2 in v1')
        if not math.isfinite(self.lookahead_ess_ratio) or not 0<self.lookahead_ess_ratio<=1:
            raise ValueError('lookahead-ess-ratio must be in (0,1]')
        if not math.isfinite(self.lookahead_max_probe_kl) or self.lookahead_max_probe_kl<0:
            raise ValueError('lookahead-max-probe-kl must be finite and nonnegative')
        if self.latent_pairing_cost != 'logprob' and (self.policy_arch != 'continuous-ar' or self.resolved_cross_training == 'none'):
            raise ValueError('Alignment pairing cost requires continuous-ar with prior or low-pop-likelihood')
        if self.policy_arch != 'continuous-ar' and self.kl_reference != 'generation':
            raise ValueError('--kl-reference training applies only to continuous-ar; DAG PPO semantics are unchanged')
        if not math.isfinite(self.probability_floor) or not 0 <= self.probability_floor < .5:
            raise ValueError('probability-floor must be finite and in [0,0.5)')
        if self.policy_arch != 'continuous-ar' and self.probability_floor:
            raise ValueError('--probability-floor applies only to continuous-ar')
        if self.resolved_cross_training == "prior" and self.policy_arch != 'continuous-ar':
            if self.optimizer != "ppo":
                raise ValueError("Prior cross-training requires --optimizer ppo")
            if self.order_mode != "random":
                raise ValueError("Prior cross-training requires --order-mode random for uniform training permutations")
        for name in ("posterior_perm_moves", "posterior_dag_moves", "posterior_global_moves"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("n", "hidden", "layers", "embedding_dim", "likelihood_chunk_size", "budget", "batch_size",
                     "latent_dim", "latent_candidates", "latent_refresh_every",
                     "dense_hidden", "sparse_hidden", "pervar_layers", "ppo_epochs", "ppo_minibatch_size", "posterior_dag_block_size", "diag_samples", "diag_structures", "log_every", "save_every", "threads"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("lr", "graph_lr", "residual_bound", "sparse_bound"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("grad_clip", "beta_penalty", "gamma_penalty", "graph_sparsity_coef", "graph_entropy_coef", "ppo_kl_coef"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 <= self.graph_edge_prob <= 1 or (self.graph_mode == "learned" and not 0 < self.graph_edge_prob < 1):
            raise ValueError("graph-edge-prob must lie in [0,1], strictly inside for learned graphs")
        if not 0 < self.beta_init < 1 or not 0 <= self.beta_fixed <= 1 or not 0 < self.ppo_clip < 1:
            raise ValueError("beta-init and ppo-clip must lie in (0,1); beta-fixed in [0,1]")
        if not 0 < self.gamma_init < 1 or not 0 <= self.gamma_fixed <= 1:
            raise ValueError("gamma-init must lie in (0,1); gamma-fixed in [0,1]")
        if self.policy_arch == "pervar-dag" and self.beta_penalty:
            raise ValueError("pervar-dag uses --gamma-penalty; --beta-penalty is for legacy combiners")
        if self.policy_arch != "pervar-dag" and self.gamma_penalty:
            raise ValueError("--gamma-penalty applies only to pervar-dag")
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

    @property
    def resolved_cross_training(self):
        if self.cross_training == "auto":
            return "posterior" if self.policy_arch == "pervar-dag" and self.optimizer == "ppo" else "none"
        return self.cross_training

    def to_dict(self):
        return {**asdict(self), "cross_training": self.resolved_cross_training}


HELP = {
    "lookahead_candidates": "Maximum deduplicated baseline/random/swap proposals per refresh (lookahead only)",
    "lookahead_steps": "Virtual full-policy Adam horizon H; does not count as real generator updates",
    "lookahead_bestof": "In-sample SNIS expected best-of-K proxy; v1 requires K=2",
    "lookahead_ess_ratio": "Reject virtual candidates with ESS < max(2,ratio*actual_population)",
    "lookahead_max_probe_kl": "Trust gate: conditional live||virtual KL summed over bits, mean over behavior panel rows",
    "lookahead_selector": "nonlinear proxy or linear control; same proposals/virtual Adam updates/gates",
    "latent_pairing_cost": "continuous bank cost: logprob (default, reverse NLL) or alignment (centered raw-fitness reference; output-layer + latent-W gradients)",
    "latent_pairing": "continuous-ar assignment: random, hungarian, or finite-step lookahead (alignment proposals); optimized matchers require prior/filter",
    "probability_floor": "continuous-ar hard clamp p(bit=1) to [epsilon,1-epsilon] in sampling/scoring/training; 0 disables; RL-EDA-style experiment: 0.001",
    "kl_reference": "continuous-ar KL reference: frozen generation latent (default) or frozen policy at the current training latent; ratio denominator always generation",
    "latent_dim": "continuous-ar Gaussian latent dimension",
    "latent_candidates": "continuous-ar training bank candidates (>= batch-size for bank modes)",
    "latent_refresh_every": "continuous-ar training latent refresh interval in Adam epochs",
    "cross_training": "auto: posterior for pervar-dag PPO, otherwise none; continuous-ar: none/prior/low-pop-likelihood",
    "posterior_perm_moves": "Adjacent permutation-swap MH proposals per solution per PPO epoch",
    "posterior_dag_moves": "Prior-refresh DAG block MH proposals per solution per PPO epoch",
    "posterior_dag_block_size": "Eligible edges refreshed in each DAG block (capped at n*(n-1)/2)",
    "posterior_global_moves": "Joint structural-prior MH proposals per solution per PPO epoch",
    "reward": "raw (existing utility/baseline pipeline) or RL-EDA rank weights in [-1,1] without EMA",
    "adam_state": "Generator Adam state: reset per population (default), or persistent across populations",
    "policy_arch": "pervar-dag (default), pervar-legacy, shared-v1, or binary continuous-ar pilot",
    "dense_hidden": "PV-DAG dense hidden width (legacy uses --hidden)",
    "sparse_hidden": "PV-DAG sparse hidden width (legacy uses --hidden)",
    "pervar_layers": "PV-DAG hidden-layer count (legacy uses --layers)",
    "gamma_mode": "PV-DAG per-variable gate: learned, fixed, or zero",
    "gamma_init": "Initial PV-DAG sigmoid gate in learned mode",
    "gamma_fixed": "Constant PV-DAG gate in fixed mode",
    "gamma_penalty": "Penalty on PV-DAG gamma gates; defaults to zero",
    "sparse_bound": "PV-DAG hybrid sparse correction bound; dense logits remain unbounded",
    "legacy_encoding": "pervar-legacy inputs: matched-v1 or masked; masked changes the encoding ablation",

    "mode": "train or frozen checkpoint diagnose-structure", "checkpoint": "Trusted versioned OLCO checkpoint; training never resumes/pretrains",
    "problem": "qubo, nk, or nk3", "n": "Number of variables", "epistasis": "NK epistasis K; RL-EDA QUBO type t",
    "instance": "Generated instance label; RL-EDA QUBO IDs 1..10", "instance_source": "generated, file, or rl-eda",
    "instance_path": "Local instance file/directory; rl-eda QUBO defaults to instances/QUBO",
    "instance_seed": "Benchmark seed independent of training seed", "optimizer": "ppo, reinforce, or rl-eda (continuous-ar: unclipped per-bit ratio + generation KL)",
    "policy_mode": "hybrid, sparse-only, or dense-only", "graph_mode": "fixed or learned Bernoulli DAG prior",
    "graph_edge_prob": "Initial/fixed probability for each eligible directed edge", "graph_lr": "Separate graph Adam learning rate",
    "graph_sparsity_coef": "Penalty on exact expected graph edge count", "graph_entropy_coef": "Bonus on expected conditional graph entropy",
    "order_mode": "random per-candidate permutation, or fixed natural-order ablation", "beta_mode": "Legacy-combiner beta gate: learned, fixed, or zero (hybrid only)",
    "beta_init": "Initial per-variable sigmoid gate in learned mode", "beta_fixed": "Per-variable constant gate for fixed-beta ablation",
    "beta_penalty": "Penalty coefficient on sum of effective beta gates", "residual_bound": "Dense logits bounded by c*tanh(.)",
    "ppo_clip": "Per-decision PPO clipping epsilon (unused by rl-eda)", "ppo_epochs": "Generator epochs per fresh population for PPO or continuous rl-eda",
    "ppo_kl_coef": "Exact old||new categorical KL penalty averaged over rollout decisions; 0 disables (default 1.0)",
    "ppo_minibatch_size": "Generator minibatch size; keeps old rollout structures/contexts", "ppo_reduction": "mean over decisions or sum then population mean",
    "hidden": "Legacy-combiner branch MLP hidden width", "layers": "Legacy-combiner MLP hidden layer count", "embedding_dim": "Legacy target embedding width in each branch",
    "likelihood_chunk_size": "Maximum solution/structure pairs per likelihood evaluation chunk",
    "budget": "Attempted queries including duplicate samples and cache hits", "batch_size": "Fresh solutions per population",
    "lr": "Generator Adam learning rate", "baseline": "ema of PREVIOUS populations, or none", "utility": "raw, normalized, or rank (last two are alternative surrogates)",
    "grad_clip": "Gradient norm cap for each optimizer; 0 disables", "seed": "Initialization and sampling seed",
    "device": "auto, cpu, cuda, or cuda:index", "diag_every": "Extra structural diagnostics every N populations; 0 disables",
    "diag_samples": "Samples per fixed structure in standalone diagnostics", "diag_structures": "Number of alternative structures in diagnostics",
    "log_every": "Terminal and metrics.txt interval in populations; CSV always logs every population", "save_every": "Checkpoint interval in populations",
    "out": "Exact output path override; omit for algorithm_problem_start-time naming; existing directories are rejected", "cache": "Cache objectives but retain attempted-query stopping budget",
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
