"""Online batch Bellman rank actor-critic using only shared benchmark/IO infrastructure."""
from collections import deque
import copy
from pathlib import Path
import random
from time import perf_counter
import torch
from environment import make_benchmark
from utils.logging_utils import (CSVLogger, EvaluationCounter, line, resolve_device, rng_state,
                                 save_checkpoint, seed_all, write_json)
from utils.run_naming import experiment_name, problem_label, run_start_time
from .policy import Actor
from .critic import Critic, make_target, update_target
from .state import ArchiveState
from .losses import actor_loss, batch_ranks, critic_loss, td_target


FORMAT = "bellman-rank-ac"
VERSION = 1
FIELDS = ["fe", "queries", "objective_evaluations", "unique_solutions", "duplicates", "duplicate_rate",
          "step", "phase", "best", "mean_reward", "batch_improvement", "cumulative_improvement",
          "batch_advantage", "td_target", "value_before", "rank_coef", "critic_loss", "policy_loss",
          "ppo_exact_kl", "ppo_clip_fraction", "actor_updates", "critic_updates", "buffer_entries", "elapsed"]


def train(config, benchmark=None):
    config.validate()
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    seed_all(config.seed)
    benchmark = make_benchmark(config) if benchmark is None else benchmark
    if benchmark.dimension != config.n or benchmark.alphabet_size != 2:
        raise ValueError("Benchmark must match configured binary dimension")
    actor = Actor(config.n, config.actor_hidden, config.actor_layers).to(device)
    critic = Critic(config.n).to(device)
    target = make_target(critic)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=config.actor_lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=config.critic_lr)
    counter = EvaluationCounter(benchmark, config.budget, cache=config.cache)
    archive = ArchiveState(config.n, config.top_k)
    buffer = deque(maxlen=config.buffer_size)
    start_time = run_start_time()
    label = problem_label(config.problem, config.n, config.epistasis, config.instance_source,
                          config.instance, config.seed)
    out = Path(config.out) if config.out else Path("runs") / experiment_name(FORMAT, label, start_time)
    out.mkdir(parents=True, exist_ok=False)
    metadata = {**config.to_dict(), "algorithm": FORMAT, "checkpoint_version": VERSION,
                "started_at": start_time.isoformat(), "time_zone": "Asia/Saigon", "out": str(out),
                "resolved_device": str(device), "instance_id": benchmark.instance_id,
                "instance_metadata": benchmark.instance_metadata, "initial_batch_size": 10,
                "normalization": "b0=initial max; s0=max(initial population std,1), fixed",
                "budget_convention": "attempted queries, including duplicates and cache hits",
                "actor_objective": "conditional per-bit PPO surrogate, not exact batch importance sampling",
                "actor_parameters": sum(p.numel() for p in actor.parameters()),
                "critic_parameters": sum(p.numel() for p in critic.parameters())}
    logfile = out / "metrics.txt"
    line("CONFIG", {"algorithm": FORMAT, "problem": config.problem, "instance": benchmark.instance_id,
                    "budget": config.budget, "batch_size": config.batch_size, "actor_epochs": config.actor_epochs,
                    "rank_coef": config.rank_coef, "cache": config.cache, "device": str(device), "out": str(out)}, path=logfile)
    logger = CSVLogger(out / "metrics.csv", FIELDS)
    start = perf_counter()
    step = actor_updates = critic_updates = 0
    cumulative = 0.
    last_batch = None
    horizon = config.budget - 10

    def checkpoint():
        save_checkpoint(out / "checkpoint.pt", {"format": FORMAT, "version": VERSION,
            "config": metadata, "actor": actor.state_dict(), "critic": critic.state_dict(),
            "target_critic": target.state_dict(), "actor_optimizer": actor_optimizer.state_dict(),
            "critic_optimizer": critic_optimizer.state_dict(), "archive": archive.state_dict(),
            "counter": {**counter.state(), "budget": counter.budget, "cache_enabled": counter.cache_enabled,
                        "seen": counter.seen, "cache": counter.cache},
            "buffer": list(buffer), "step": step, "horizon": horizon, "cumulative_improvement": cumulative,
            "best": archive.best, "best_solution": archive.best_solution, "actor_updates": actor_updates,
            "critic_updates": critic_updates, "last_batch": last_batch, **rng_state()})

    try:
        # Ten IID uniform draws count toward FE, including initialization duplicates.
        initial = torch.randint(2, (10, config.n), device=device)
        initial_fitness = counter.evaluate(initial)
        archive.initialize(initial, initial_fitness)
        metadata.update(b0=archive.b0, s0=archive.s0, horizon=horizon)
        write_json(out / "config.json", metadata, text_copy=True)
        row = {**counter.state(), "step": 0, "phase": "init", "best": archive.best,
               "mean_reward": initial_fitness.mean().item(), "batch_improvement": 0., "cumulative_improvement": 0.,
               "batch_advantage": 0., "td_target": 0., "value_before": 0., "rank_coef": config.rank_coef,
               "critic_loss": 0., "policy_loss": 0., "ppo_exact_kl": 0., "ppo_clip_fraction": 0.,
               "actor_updates": 0, "critic_updates": 0, "buffer_entries": 0, "elapsed": perf_counter()-start}
        logger.write(row)
        # step=0 is a log-every boundary, so initialization is visible.
        line("TRAIN", row, path=logfile)
        while counter.remaining:
            S = archive.tensor(counter.remaining, horizon, device)
            before = archive.best
            m = min(config.batch_size, counter.remaining)
            orders = torch.rand(m, config.n, device=device).argsort(1)
            behavior = copy.deepcopy(actor).eval().requires_grad_(False)
            with torch.no_grad():
                X = behavior.sample(S, orders, m)
                old_logs = behavior.action_logits(X, S, orders).log_softmax(-1).detach().clone()
            fitness = counter.evaluate(X)  # The only online oracle entry point.
            archive.add(X, fitness)
            next_S = archive.tensor(counter.remaining, horizon, device)
            reward = (archive.best - before) / archive.s0
            cumulative += reward
            with torch.no_grad():
                z = td_target(S.new_tensor(reward), next_S, target)
                value_before = critic(S)
                advantage = (z - value_before).detach()
                ranks = batch_ranks(fitness).detach()
                weights = (advantage + config.rank_coef * ranks).detach()
            buffer.append({"state": S.detach().cpu().clone(), "next_state": next_S.detach().cpu().clone(),
                           "reward": reward})
            last_batch = {"state": S.detach().cpu(), "next_state": next_S.detach().cpu(),
                          "actions": X.detach().cpu(), "fitness": fitness.detach().cpu(), "orders": orders.cpu(),
                          "old_logs": old_logs.cpu(), "td_target": z.cpu(), "advantage": advantage.cpu(),
                          "ranks": ranks.cpu(), "weights": weights.cpu()}
            critic_value_loss = 0.
            if len(buffer) >= config.critic_min_buffer:
                for _ in range(config.critic_steps):
                    sample = random.sample(list(buffer), min(config.critic_batch_size, len(buffer)))
                    states = torch.stack([r["state"] for r in sample]).to(device)
                    successors = torch.stack([r["next_state"] for r in sample]).to(device)
                    rewards = states.new_tensor([r["reward"] for r in sample])
                    targets = td_target(rewards, successors, target)
                    loss_v = critic_loss(critic, states, targets)
                    critic_optimizer.zero_grad(set_to_none=True)
                    loss_v.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), config.grad_clip or float("inf"), error_if_nonfinite=True)
                    critic_optimizer.step()
                    critic_updates += 1
                    critic_value_loss += loss_v.item() / config.critic_steps
            for _ in range(config.actor_epochs):
                loss_pi, _ = actor_loss(actor, X, S, orders, old_logs, weights, config.ppo_clip, config.ppo_kl_coef)
                actor_optimizer.zero_grad(set_to_none=True)
                loss_pi.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), config.grad_clip or float("inf"), error_if_nonfinite=True)
                actor_optimizer.step()
                actor_updates += 1
            with torch.no_grad():
                final_pi, diagnostics = actor_loss(actor, X, S, orders, old_logs, weights, config.ppo_clip, config.ppo_kl_coef)
            update_target(target, critic, config.target_tau)
            step += 1
            row = {**counter.state(), "step": step, "phase": "train", "best": archive.best,
                   "mean_reward": fitness.mean().item(), "batch_improvement": reward,
                   "cumulative_improvement": cumulative, "batch_advantage": advantage.item(),
                   "td_target": z.item(), "value_before": value_before.item(), "rank_coef": config.rank_coef,
                   "critic_loss": critic_value_loss, "policy_loss": final_pi.item(), **diagnostics,
                   "actor_updates": actor_updates, "critic_updates": critic_updates,
                   "buffer_entries": len(buffer), "elapsed": perf_counter()-start}
            logger.write(row)
            if step % config.log_every == 0 or not counter.remaining:
                line("TRAIN", row, path=logfile)
            if step % config.save_every == 0:
                checkpoint()
        checkpoint()
        summary = {**row, "elapsed": perf_counter()-start, "b0": archive.b0, "s0": archive.s0,
                   "best_solution": list(archive.best_solution), "budget_exhausted": counter.remaining == 0,
                   "normalized_total_improvement": (archive.best-archive.b0)/archive.s0, "out": str(out)}
        write_json(out / "summary.json", summary, text_copy=True)
        line("DONE", {"fe": counter.queries, "objective_evaluations": counter.evaluations, "best": archive.best,
                      "cumulative_improvement": cumulative, "actor_updates": actor_updates,
                      "critic_updates": critic_updates, "elapsed": summary["elapsed"], "out": str(out)}, path=logfile)
        return summary
    finally:
        logger.close()
