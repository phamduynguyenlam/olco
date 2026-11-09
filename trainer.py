"""Online PPO/REINFORCE generator training and one separate graph update per population."""
import copy
import json
import torch
from benchmarks import make_benchmark
from latents import make_structural_distribution
from policy import make_policy
from estimators import RolloutBatch, ReinforceEstimator, PPOEstimator, graph_policy_loss
from rewards import RewardProcessor
from diagnostics import population_metrics, structural_diagnostics, STRUCTURAL_FIELDS
from utils import (CSVLogger, EvaluationCounter, line, output_directory, save_checkpoint,
                   write_json, seed_all, rng_state, resolve_device, perf_counter, load_checkpoint_data)

ARCHITECTURE = "dag-residual-v1"
METRICS = ["step", "best", "mean_reward", "policy_loss", "graph_loss", "grad_norm",
           "sparse_grad_norm", "dense_grad_norm", "beta_grad_norm", "graph_grad_norm", "ppo_kl", "ppo_clip_fraction",
           "mean_beta", "min_beta", "max_beta", "beta_values", "mean_num_edges", "mean_indegree", "expected_num_edges",
           "graph_entropy", "population_hamming", "policy_entropy", "generator_updates", "graph_updates", "elapsed"]


def gradient_norm(parameters):
    gradients = [p.grad.detach().norm().square() for p in parameters if p.grad is not None]
    return torch.stack(gradients).sum().sqrt().item() if gradients else 0.0


def train(config):
    config.validate()
    if config.mode != "train":
        raise ValueError("train() requires mode=train")
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    seed_all(config.seed)
    benchmark = make_benchmark(config)
    distribution = make_structural_distribution(config, device)
    policy = make_policy(config, benchmark.alphabet_size, device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.lr)
    graph_optimizer = torch.optim.Adam(distribution.parameters(), lr=config.graph_lr) if config.graph_mode == "learned" else None
    estimator = PPOEstimator() if config.optimizer == "ppo" else ReinforceEstimator()
    processor = RewardProcessor(config.utility, config.baseline)
    counter = EvaluationCounter(benchmark, config.budget, config.cache)
    out = output_directory(config)
    write_json(out/"config.json", {**config.to_dict(), "architecture": ARCHITECTURE,
        "resolved_device": str(device), "instance_id": benchmark.instance_id, "instance_metadata": benchmark.instance_metadata,
        "structural_prior": distribution.metadata, "parameters": policy.parameter_counts(),
        "graph_parameters": sum(p.numel() for p in distribution.parameters()),
        "budget_convention": "attempted queries including cache hits",
        "objective_notes": "raw REINFORCE is joint expected-fitness PG; per-decision PPO and batch utilities are surrogates"})
    logger = CSVLogger(out/"metrics.csv", [*counter.state(), *METRICS])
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
            structures = distribution.sample(min(config.batch_size, counter.remaining), device)
            # Snapshot BEFORE generating rollouts; all PPO epochs retain these contexts.
            behavior = copy.deepcopy(policy).eval().requires_grad_(False)
            X = behavior.sample(structures)
            with torch.no_grad():
                old_actions = behavior.action_log_probs(X, structures).detach().clone()
            values = counter.evaluate(X)
            index = values.argmax().item()
            if values[index].item() > best:
                best, best_solution = values[index].item(), X[index].cpu().tolist()
            advantages = processor.advantages(values)
            batch = RolloutBatch(X, structures, advantages, old_actions)
            graph_loss = graph_policy_loss(distribution, structures, advantages, config)
            graph_norm = 0.0
            if graph_optimizer is not None:
                graph_optimizer.zero_grad(set_to_none=True)
                graph_loss.backward()
                graph_norm = gradient_norm(distribution.parameters())
                torch.nn.utils.clip_grad_norm_(distribution.parameters(), config.grad_clip or float("inf"), error_if_nonfinite=True)
                graph_optimizer.step()
                graph_updates += 1
            norms = {"sparse": 0.0, "dense": 0.0, "beta": 0.0}
            total_norm, updates = 0.0, 0
            epochs = config.ppo_epochs if config.optimizer == "ppo" else 1
            for _ in range(epochs):
                chunks = torch.randperm(len(X), device=device).split(config.ppo_minibatch_size) if config.optimizer == "ppo" else [torch.arange(len(X), device=device)]
                for indices in chunks:
                    result = estimator.estimate(policy, batch.select(indices), config)
                    optimizer.zero_grad(set_to_none=True)
                    result.loss.backward()
                    for name, parameters in policy.parameter_groups().items():
                        norms[name] += gradient_norm(parameters)
                    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), config.grad_clip or float("inf"), error_if_nonfinite=True)
                    total_norm += norm.item()
                    optimizer.step()
                    generator_updates += 1
                    updates += 1
            del behavior
            with torch.no_grad():
                final = estimator.estimate(policy, batch, config)
                metrics = population_metrics(policy, distribution, X, structures)
            row = {**counter.state(), "step": step, "best": best, "mean_reward": values.mean().item(),
                "policy_loss": final.loss.item(), "graph_loss": graph_loss.item(), "grad_norm": total_norm/updates,
                **{name+"_grad_norm": value/updates for name, value in norms.items()}, "graph_grad_norm": graph_norm,
                **final.diagnostics, **metrics, "beta_values": json.dumps(policy.beta.detach().cpu().tolist()),
                "generator_updates": generator_updates, "graph_updates": graph_updates, "elapsed": perf_counter()-start}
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
        write_json(out/"summary.json", summary)
        line("DONE", {key: summary[key] for key in ["fe", "best", "mean_reward", "grad_norm", "elapsed", "out"]})
        return summary
    finally:
        logger.close()
        if diagnostic_logger:
            diagnostic_logger.close()


def load_checkpoint(path, device="cpu"):
    """Reconstruct a DAG-residual checkpoint. Legacy artifacts remain on disk."""
    from run import Config
    try:
        payload = load_checkpoint_data(path, device)
    except (AttributeError, ImportError) as error:
        raise ValueError("Legacy latent-policy checkpoint is incompatible with DAGResidualPolicy; use the previous code revision") from error
    if payload.get("architecture") != ARCHITECTURE:
        raise ValueError("Unsupported/legacy checkpoint architecture; expected dag-residual-v1")
    config = Config(**payload["config"])
    config.validate()
    policy = make_policy(config, payload["benchmark"].alphabet_size, device)
    distribution = make_structural_distribution(config, device)
    policy.load_state_dict(payload["policy"], strict=True)
    distribution.load_state_dict(payload["graph_prior"], strict=True)
    payload["structural_distribution"], payload["resolved_config"] = distribution, config
    return policy, payload
