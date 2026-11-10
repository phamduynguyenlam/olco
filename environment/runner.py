"""Online PPO/REINFORCE generator training and one separate graph update per population."""
import torch
from environment import make_benchmark
from eda_strategies.FactoryStrategyEA import FactoryStrategyEA
from utils.diagnostics import structural_diagnostics, STRUCTURAL_FIELDS
from utils.logging_utils import (CSVLogger, EvaluationCounter, line, output_directory, save_checkpoint,
                   write_json, seed_all, rng_state, resolve_device, perf_counter)

ARCHITECTURE = "dag-residual-v1"
METRICS = ["step", "best", "mean_reward", "policy_loss", "graph_loss", "grad_norm",
           "sparse_grad_norm", "dense_grad_norm", "beta_grad_norm", "graph_grad_norm", "ppo_kl", "ppo_clip_fraction",
           "mean_beta", "min_beta", "max_beta", "beta_values", "mean_num_edges", "mean_indegree", "expected_num_edges",
           "graph_entropy", "population_hamming", "policy_entropy", "generator_updates", "graph_updates", "elapsed"]


def train(config):
    config.validate()
    if config.mode != "train":
        raise ValueError("train() requires mode=train")
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    seed_all(config.seed)
    benchmark = make_benchmark(config)
    strategy = FactoryStrategyEA().createStrategyEA("OLCO", config, benchmark.alphabet_size, device)
    distribution, policy = strategy.distribution, strategy.policy
    optimizer, graph_optimizer, processor = strategy.optimizer, strategy.graph_optimizer, strategy.processor
    counter = EvaluationCounter(benchmark, config.budget, config.cache)
    out = output_directory(config)
    write_json(out/"config.json", {**config.to_dict(), "architecture": ARCHITECTURE,
        "resolved_device": str(device), "instance_id": benchmark.instance_id, "instance_metadata": benchmark.instance_metadata,
        "structural_prior": distribution.metadata, "parameters": policy.parameter_counts(),
        "graph_parameters": sum(p.numel() for p in distribution.parameters()),
        "budget_convention": "attempted queries including cache hits",
        "objective_notes": "raw REINFORCE is joint expected-fitness PG; per-decision PPO and batch utilities are surrogates"}, text_copy=True)
    logger = CSVLogger(out/"metrics.csv", [*counter.state(), *METRICS], text_copy=True)
    diagnostic_logger = CSVLogger(out/"diagnostics.csv", STRUCTURAL_FIELDS) if config.diag_every else None
    best, best_solution, step, generator_updates, graph_updates = -float("inf"), None, 0, 0, 0
    start = perf_counter()
    line("CONFIG", {"problem": config.problem, "instance": benchmark.instance_id, "optimizer": config.optimizer,
        "policy": config.policy_mode, "graph": config.graph_mode, "beta": config.beta_mode if config.policy_mode == "hybrid" else "unused",
        "budget": config.budget, "device": str(device), "parameters": policy.parameter_count(), "out": str(out)})

    def checkpoint():
        save_checkpoint(out/"checkpoint.pt", {"architecture": ARCHITECTURE, "config": config.to_dict(),
            "policy": policy.state_dict(), "graph_prior": distribution.state_dict(),
            "generator_optimizer": optimizer.state_dict(), "graph_optimizer": graph_optimizer.state_dict() if graph_optimizer else None,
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
                line("TRAIN", {key: row[key] for key in ["fe", "objective_evaluations", "best", "mean_reward", "policy_loss",
                     "graph_loss", "grad_norm", "mean_beta", "mean_num_edges", "population_hamming", "ppo_kl", "duplicate_rate", "elapsed"]})
            if step % config.save_every == 0:
                checkpoint()
        checkpoint()
        summary = {**row, "beta": policy.beta.detach().cpu().tolist(), "best_solution": best_solution,
            "native_objective_score": best, "instance_id": benchmark.instance_id, "architecture": ARCHITECTURE,
            "out": str(out), "elapsed": perf_counter()-start}
        write_json(out/"summary.json", summary, text_copy=True)
        line("DONE", {key: summary[key] for key in ["fe", "best", "mean_reward", "grad_norm", "elapsed", "out"]})
        return summary
    finally:
        logger.close()
        if diagnostic_logger:
            diagnostic_logger.close()
