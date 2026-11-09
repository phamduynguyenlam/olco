"""Per-instance online optimization; each invocation starts a fresh policy."""
import copy
import math
import torch
from benchmarks import make_benchmark
from latents import make_latent
from policy import ConditionalAutoregressivePolicy
from estimators import Batch, make_estimator, exact_marginal
from rewards import RewardProcessor
from utils import (CSVLogger, EvaluationCounter, line, output_directory, save_checkpoint,
                   write_json, seed_all, rng_state, resolve_device, perf_counter, load_checkpoint_data)
from diagnostics import DIAGNOSTIC_FIELDS, gradient_diagnostics


def train(config):
    config.validate()
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    seed_all(config.seed)
    benchmark = make_benchmark(config)
    latent = make_latent(config)
    policy = ConditionalAutoregressivePolicy(benchmark.dimension, benchmark.alphabet_size, latent,
                                            config.hidden, config.layers, config.embedding_dim, config.dropout).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.lr)
    estimator = make_estimator(config.estimator)
    rewards = RewardProcessor(config.utility, config.baseline)
    counter = EvaluationCounter(benchmark, config.budget, config.cache)
    out = output_directory(config)
    write_json(out / "config.json", {**config.to_dict(), "resolved_device": str(device),
               "instance_id": benchmark.instance_id, "instance_metadata": benchmark.instance_metadata,
               "parameters": policy.parameter_count(), "latent_metadata": latent.metadata,
               "budget_convention": "attempted queries including cache hits",
               "estimator_notes": {"mc": "finite-L biased approximation using independent prior proposals",
                                   "cross-is": "exact frozen behavior marginal; nonenumerable priors use a finite proposal bank and independent target MC; clipping is biased"}.get(config.estimator, "on-policy")})
    fields = list(counter.state()) + ["step", "best", "mean_reward", "loss", "grad_norm", "elapsed"]
    logger = CSVLogger(out / "metrics.csv", fields)
    diag_logger = CSVLogger(out / "diagnostics.csv", DIAGNOSTIC_FIELDS) if config.diag_every else None
    best, best_solution, step = -float("inf"), None, 0
    start = perf_counter()
    line("CONFIG", {"problem": config.problem, "instance": benchmark.instance_id, "latent": config.latent,
                    "estimator": config.estimator, "budget": config.budget, "seed": config.seed,
                    "device": str(device), "parameters": policy.parameter_count(), "out": str(out)})

    def checkpoint():
        save_checkpoint(out / "checkpoint.pt", {"config": config.to_dict(), "policy": policy.state_dict(),
                        "optimizer": optimizer.state_dict(), "latent": latent, "benchmark": benchmark,
                        "counter": counter, "baseline": rewards.value, "step": step,
                        "best": best, "best_solution": best_solution, **rng_state()})
    try:
        while counter.remaining:
            step += 1
            size = min(config.batch_size, counter.remaining)
            behavior_candidates = None
            if config.estimator == "cross-is" and not latent.enumerable:
                # Condition on this bank: the proposal is a known finite mixture.
                # Target prior stays unchanged; target MC is drawn independently.
                behavior_candidates = latent.sample(config.mc_latents, device)
                U = behavior_candidates[torch.randint(len(behavior_candidates), (size,), device=device)]
            else:
                U = latent.sample(size, device)
            X = policy.sample(U)
            values = counter.evaluate(X)
            index = values.argmax().item()
            if values[index].item() > best:
                best, best_solution = values[index].item(), X[index].cpu().tolist()
            behavior_log_prob = None
            if config.estimator == "cross-is":
                behavior = copy.deepcopy(policy).requires_grad_(False)
                with torch.no_grad():
                    if behavior_candidates is None:
                        behavior_log_prob = exact_marginal(behavior, X, latent)[0].detach()
                    else:
                        behavior_log_prob = (behavior.log_prob_matrix(X, behavior_candidates).logsumexp(1)
                                             - math.log(len(behavior_candidates))).detach()
                del behavior
            previous_baseline = rewards.value
            batch = Batch(X, U, rewards.advantages(values), behavior_log_prob)
            diagnostic_row = None
            if diag_logger and step % config.diag_every == 0:
                diagnostic_row = gradient_diagnostics(policy, benchmark, latent, config, previous_baseline)
                diagnostic_row.update(fe=counter.queries, step=step, elapsed=perf_counter() - start)
                diag_logger.write(diagnostic_row)
            for _ in range(config.updates_per_batch):
                result = estimator.estimate(policy, batch, latent, config)
                optimizer.zero_grad(set_to_none=True)
                result.loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), config.grad_clip or float("inf"), error_if_nonfinite=True)
                optimizer.step()
            row = {**counter.state(), "step": step, "best": best, "mean_reward": values.mean().item(),
                   "loss": result.loss.item(), "grad_norm": norm.item(), "elapsed": perf_counter() - start}
            logger.write(row)
            if step % config.log_every == 0 or not counter.remaining:
                extras = {key: diagnostic_row[key] for key in ("grad_var", "latent_ess", "importance_ess")
                          if diagnostic_row and diagnostic_row.get(key) is not None}
                extras.update({key: result.diagnostics[key] for key in ("latent_ess", "importance_ess") if key in result.diagnostics})
                line("TRAIN", {**row, **extras})
            if step % config.save_every == 0:
                checkpoint()
        checkpoint()
        row["elapsed"] = perf_counter() - start
        summary = {**row, "best_solution": best_solution, "native_objective_score": best,
                   "instance_id": benchmark.instance_id, "out": str(out)}
        write_json(out / "summary.json", summary)
        line("DONE", row)
        return summary
    finally:
        logger.close()
        if diag_logger:
            diag_logger.close()


def load_checkpoint(path, device="cpu"):
    """Load a trusted local checkpoint and reconstruct the trained policy."""
    from run import Config
    payload = load_checkpoint_data(path, device)
    config = Config(**payload["config"])
    benchmark, latent = payload["benchmark"], payload["latent"]
    policy = ConditionalAutoregressivePolicy(benchmark.dimension, benchmark.alphabet_size, latent,
                                            config.hidden, config.layers, config.embedding_dim).to(device)
    policy.load_state_dict(payload["policy"])
    return policy, payload
