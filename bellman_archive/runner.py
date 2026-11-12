"""Online, per-instance Bellman mixture fitting and versioned checkpoints."""
import math
from pathlib import Path
from time import perf_counter
import torch
from environment import make_benchmark
from utils.logging_utils import (CSVLogger, EvaluationCounter, line, resolve_device,
                                 rng_state, save_checkpoint, seed_all, write_json)
from utils.run_naming import experiment_name, problem_label, run_start_time
from .policy import ArchivePolicy
from .objective import mixture_loss, source_weights


CHECKPOINT_VERSION = 2
FIELDS = ["fe", "queries", "objective_evaluations", "unique_solutions", "duplicates", "duplicate_rate",
          "step", "best", "mean_reward", "loss", "source_loss", "teacher_loss", "gamma", "teacher_samples",
          "weight_entropy", "weight_ess", "generator_updates", "elapsed"]


def train(config, benchmark=None):
    config.validate()
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    seed_all(config.seed)
    benchmark = make_benchmark(config) if benchmark is None else benchmark
    if benchmark.alphabet_size != 2 or benchmark.dimension != config.n:
        raise ValueError("Benchmark must match the configured binary dimension")
    started = run_start_time()
    name = experiment_name("bellman-archive", problem_label(config.problem, config.n, config.epistasis,
                                                           config.instance_source, config.instance, config.seed), started)
    out = Path(config.out) if config.out else Path("runs") / name
    out.mkdir(parents=True, exist_ok=False)
    model = ArchivePolicy(config.n, config.hidden, config.scale).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    counter = EvaluationCounter(benchmark, config.budget, cache=True)
    archive, transitions = [], []
    steps = math.ceil(config.budget / config.batch_size)
    updates, t, best, best_solution = 0, 0, None, None
    metadata = {**config.to_dict(), "algorithm": "bellman-archive", "started_at": started.isoformat(),
                "time_zone": "Asia/Saigon", "out": str(out), "resolved_device": str(device),
                "instance_id": benchmark.instance_id, "instance_metadata": benchmark.instance_metadata,
                "checkpoint_version": CHECKPOINT_VERSION, "cache": True,
                "distribution": "autoregressive p on full binary space; archived solutions allowed",
                "initial_archive": "empty; scale fixed by --scale",
                "time_conditioning": "batch index t / ceil(budget/batch_size)",
                "source_estimator": "empirical batch softmax(f/(scale*tau)); no importance correction",
                "backup": "empirical batch source, not exact full-space Gibbs backup"}
    write_json(out / "config.json", metadata, text_copy=True)
    logfile = out / "metrics.txt"
    line("CONFIG", {"algorithm": "bellman-archive", "problem": config.problem,
                    "instance": benchmark.instance_id, "budget": config.budget, "scale": config.scale,
                    "tau": config.tau, "gamma": config.gamma, "teacher_samples": config.teacher_samples,
                    "device": str(device), "out": str(out)}, path=logfile)
    logger = CSVLogger(out / "metrics.csv", FIELDS)
    start = perf_counter()

    def checkpoint():
        save_checkpoint(out / "checkpoint.pt", {
            "format": "bellman-archive", "version": CHECKPOINT_VERSION, "config": metadata,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "archive": archive,
            "counter": {**counter.state(), "budget": counter.budget, "cache_enabled": True,
                        "seen": counter.seen, "cache": counter.cache},
            "t": t, "best": best, "best_solution": best_solution,
            "generator_updates": updates, "transitions": transitions, **rng_state()})

    try:
        while counter.remaining:
            parent = tuple(archive)
            # Freeze targets by generating everything before the single optimizer
            # step. No deepcopy or archive exclusion is needed.
            with torch.no_grad():
                actions = model.distribution(parent, t / steps).sample(min(config.batch_size, counter.remaining))
            values = counter.evaluate(actions)
            if not torch.isfinite(values).all():
                raise ValueError("Oracle returned a nonfinite score")
            successor = list(parent)
            known = {x for x, _ in parent}
            for x, y in zip(actions.cpu().tolist(), values.cpu().tolist()):
                key = tuple(x)
                if key not in known:
                    successor.append((key, y))
                    known.add(key)
                if best is None or y > best:
                    best, best_solution = y, x
            gamma = config.gamma if counter.remaining else 0.0
            weights = source_weights(values, config.scale, config.tau)
            teacher = None
            if gamma:
                with torch.no_grad():
                    teacher = model.distribution(successor, (t + 1) / steps).sample(config.teacher_samples)
            # Record the frozen empirical target before advancing the real archive.
            transitions.append({"t": t, "parent_size": len(parent), "actions": actions.detach().cpu(),
                                "values": values.detach().cpu(), "weights": weights.cpu(),
                                "teacher": teacher.cpu() if teacher is not None else None, "gamma": gamma})
            archive = successor
            distribution = model.distribution(parent, t / steps)
            total, reward_term, bootstrap_term = mixture_loss(distribution, actions, weights, teacher, gamma)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Nonfinite Bellman mixture gradient")
            optimizer.step()
            updates += 1
            loss, source, teacher_loss = total.item(), reward_term.item(), bootstrap_term.item()
            t += 1
            row = {**counter.state(), "step": t, "best": best, "mean_reward": values.mean().item(),
                   "loss": loss, "source_loss": source, "teacher_loss": teacher_loss, "gamma": gamma,
                   "teacher_samples": len(teacher) if teacher is not None else 0,
                   "weight_entropy": -(weights * weights.clamp_min(1e-300).log()).sum().item(),
                   "weight_ess": 1 / weights.square().sum().item(),
                   "generator_updates": updates, "elapsed": perf_counter() - start}
            logger.write(row)
            if t % config.log_every == 0 or not counter.remaining:
                line("TRAIN", row, path=logfile)
            if t % config.save_every == 0:
                checkpoint()
        checkpoint()
        summary = {**row, "elapsed": perf_counter() - start, "best_solution": best_solution,
                   "out": str(out), "budget_exhausted": counter.remaining == 0,
                   "domain_exhausted": len(archive) == 2 ** config.n}
        write_json(out / "summary.json", summary, text_copy=True)
        line("DONE", {"fe": counter.queries, "objective_evaluations": counter.evaluations,
                      "best": best, "generator_updates": updates, "elapsed": summary["elapsed"],
                      "domain_exhausted": summary["domain_exhausted"], "out": str(out)}, path=logfile)
        return summary
    finally:
        logger.close()
