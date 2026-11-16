"""Online PPO/REINFORCE generator training and one separate graph update per population."""
import torch
from utils.olco_utils import ARCHITECTURES, policy_metadata
from utils.run_naming import run_start_time
from utils.console_logging import config_log_values, train_log_values, done_log_values
from utils.posterior_relabeling import POSTERIOR_FIELDS
from utils.training_structures import TRAIN_STRUCTURE_FIELDS
from environment import make_benchmark
from eda_strategies.FactoryStrategyEA import FactoryStrategyEA
from utils.diagnostics import structural_diagnostics, STRUCTURAL_FIELDS
from utils.logging_utils import (CSVLogger, EvaluationCounter, line, output_directory, save_checkpoint,
                   write_json, seed_all, rng_state, resolve_device, perf_counter)

ARCHITECTURE = ARCHITECTURES["pervar-dag"]
METRICS = ["policy_arch", "mean_gamma", "min_gamma", "max_gamma", "gamma_values", "gamma_grad_norm",
           "dense_logit_std", "sparse_logit_std", "sparse_correction_std", "correction_to_dense_ratio", "delta_graph", "step", "best", "mean_reward", "policy_loss", "graph_loss", "grad_norm",
           "sparse_grad_norm", "dense_grad_norm", "beta_grad_norm", "graph_grad_norm", "ppo_kl", "ppo_clip_fraction", "ppo_exact_kl", "ppo_kl_penalty",
           "mean_beta", "min_beta", "max_beta", "beta_values", "mean_num_edges", "mean_indegree", "expected_num_edges",
           "graph_entropy", "population_hamming", "policy_entropy", "generator_updates", "graph_updates", "elapsed", *POSTERIOR_FIELDS, *TRAIN_STRUCTURE_FIELDS]


def train(config):
    config.validate()
    if config.policy_arch == 'continuous-ar':
        from .continuous_runner import train_continuous
        return train_continuous(config)
    if config.mode != "train":
        raise ValueError("train() requires mode=train")
    started_at = run_start_time()
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    seed_all(config.seed)
    benchmark = make_benchmark(config)
    strategy = FactoryStrategyEA().createStrategyEA("OLCO", config, benchmark.alphabet_size, device)
    distribution, policy = strategy.distribution, strategy.policy
    graph_optimizer, processor = strategy.graph_optimizer, strategy.processor
    counter = EvaluationCounter(benchmark, config.budget, config.cache)
    out = output_directory(config, started_at)
    metadata = {**policy_metadata(policy, config), "graph_parameters": sum(p.numel() for p in distribution.parameters()),
                "cross_training": config.resolved_cross_training,
                "ppo_ratio_reference": "generation" if config.resolved_cross_training == "prior" else "training",
                "ppo_kl_reference": "generation" if config.resolved_cross_training == "prior" else "training",
                "posterior_target": "p_old(sigma,G)*q_old(X|sigma,G)" if config.resolved_cross_training == "posterior" else None,
                "posterior_coverage_convention": "final epoch training structures vs generation; joint requires BOTH permutation and DAG changed",
                "cross_training_posterior_consistent": config.resolved_cross_training != "prior",
                "training_structure_distribution": ("frozen structural prior, independently resampled each epoch" if config.resolved_cross_training == "prior"
                                                     else "frozen posterior MH" if config.resolved_cross_training == "posterior" else "generation structures"),
                "train_structure_metrics_convention": "final epoch vs generation; normalized Kendall inversions/binom(n,2), zero for n=1; directed DAG Hamming count; joint requires BOTH changed",
                "started_at": started_at.isoformat(), "time_zone": "Asia/Saigon"}
    architecture = metadata["architecture_id"]
    run_config = {**config.to_dict(), "architecture": architecture, **metadata, "out": str(out),
        "effective_baseline": processor.baseline,
        "resolved_device": str(device), "instance_id": benchmark.instance_id, "instance_metadata": benchmark.instance_metadata,
        "structural_prior": distribution.metadata, "parameters": policy.parameter_counts(),
        "graph_parameters": sum(p.numel() for p in distribution.parameters()),
        "budget_convention": "attempted queries including cache hits",
        "objective_notes": "raw REINFORCE is joint expected-fitness PG; per-decision PPO and batch utilities are surrogates"}
    write_json(out/"config.json", run_config, text_copy=True)
    logger = CSVLogger(out/"metrics.csv", [*counter.state(), *METRICS])
    terminal_log = out/"metrics.txt"
    diagnostic_logger = CSVLogger(out/"diagnostics.csv", STRUCTURAL_FIELDS) if config.diag_every else None
    best, best_solution, step, generator_updates, graph_updates = -float("inf"), None, 0, 0, 0
    start = perf_counter()
    line("CONFIG", config_log_values(run_config, out), path=terminal_log)

    def checkpoint():
        save_checkpoint(out/"checkpoint.pt", {"architecture": architecture, **metadata, "config": config.to_dict(),
            "policy": policy.state_dict(), "graph_prior": distribution.state_dict(),
            "generator_optimizer": strategy.optimizer.state_dict(), "graph_optimizer": graph_optimizer.state_dict() if graph_optimizer else None,
            "benchmark": benchmark, "instance_id": benchmark.instance_id, "instance_metadata": benchmark.instance_metadata,
            "counter": counter, "baseline": processor.value, "step": step, "generator_updates": generator_updates,
            "graph_updates": graph_updates, "best": best, "best_solution": best_solution, **rng_state()})
    try:
        while counter.remaining:
            step += 1
            X = strategy.sample_solutions(min(config.batch_size, counter.remaining))
            values = counter.evaluate(X)
            index = values.argmax().item()
            if values[index].item() > best:
                best, best_solution = values[index].item(), X[index].cpu().tolist()
            update = strategy.updateDistribution(X, values)
            generator_updates, graph_updates = strategy.generator_updates, strategy.graph_updates
            row = {**counter.state(), "step": step, "best": best, "mean_reward": values.mean().item(),
                   **update, "elapsed": perf_counter()-start}
            logger.write(row)
            if diagnostic_logger and step % config.diag_every == 0:
                diagnostic_logger.write({"fe": counter.queries, "step": step, "elapsed": perf_counter()-start,
                    **structural_diagnostics(policy, distribution, X, config.diag_structures)})
            if step % config.log_every == 0 or not counter.remaining:
                line("TRAIN", train_log_values(row, policy.gate_name), path=terminal_log)
            if step % config.save_every == 0:
                checkpoint()
        checkpoint()
        summary = {**row,
            "beta": policy.gate_values.detach().cpu().tolist() if policy.gate_name == "beta" else None,
            "gamma": policy.gate_values.detach().cpu().tolist() if policy.gate_name == "gamma" and config.policy_mode == "hybrid" else None, "best_solution": best_solution,
            "native_objective_score": best, "instance_id": benchmark.instance_id, "architecture": architecture, **metadata,
            "out": str(out), "elapsed": perf_counter()-start}
        write_json(out/"summary.json", summary, text_copy=True)
        line("DONE", done_log_values(summary), path=terminal_log)
        return summary
    finally:
        logger.close()
        if diagnostic_logger:
            diagnostic_logger.close()
