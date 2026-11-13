"""Two-branch real/virtual online loop; posterior inference sees only observations."""
import copy
import random
from pathlib import Path
from time import perf_counter
import torch
from environment import make_benchmark
from utils.logging_utils import (CSVLogger, EvaluationCounter, line, resolve_device, rng_state,
                                 save_checkpoint, seed_all, write_json)
from utils.run_naming import experiment_name, problem_label, run_start_time
from .posterior import GaussianQUBO
from .posterior_model import PosteriorModel, incumbent
from .posterior_sampling import uniform_unseen, real_batch, virtual_transition
from .posterior_loss import distribution_loss


FIELDS = ['fe', 'queries', 'objective_evaluations', 'unique_solutions', 'duplicates', 'duplicate_rate',
          'step', 'phase', 'best', 'mean_reward', 'proposal_filtered', 'proposal_attempts', 'fallback_samples',
          'virtual_batches', 'posterior_rank', 'loss', 'anchor_nll', 'teacher_nll', 'gamma',
          'optimizer_steps', 'teacher_copies', 'trajectory_restarts', 'elapsed']


def train(config, benchmark=None):
    config.validate()
    seed_all(config.seed)
    torch.set_num_threads(config.threads)
    device = resolve_device(config.device)
    benchmark = make_benchmark(config) if benchmark is None else benchmark
    if benchmark.dimension != config.n or benchmark.alphabet_size != 2:
        raise ValueError('Expected matching binary QUBO benchmark')
    # Inference receives no oracle object, coefficients, Q matrix, or instance metadata.
    posterior = GaussianQUBO(config.n, config.posterior_atol, config.posterior_rtol)
    student = PosteriorModel(config.n, config.hidden, config.embedding).to(device)
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(student.parameters(), lr=config.lr)
    counter = EvaluationCounter(benchmark, config.budget, cache=True)
    archive = {}
    trajectory = None
    trajectory_eta = None
    start_time = run_start_time()
    label = problem_label(config.problem, config.n, config.epistasis, config.instance_source, config.instance, config.seed)
    out = Path(config.out) if config.out else Path('runs') / experiment_name('bellman-posterior', label, start_time)
    out.mkdir(parents=True, exist_ok=False)
    metadata = {**config.to_dict(), 'algorithm': 'bellman-posterior', 'checkpoint_version': 1,
                'started_at': start_time.isoformat(), 'time_zone': 'Asia/Saigon', 'out': str(out),
                'instance_id': benchmark.instance_id, 'instance_metadata': benchmark.instance_metadata,
                'tie_break': 'maximum fitness, lexicographically smallest bitstring',
                'continuation': 'uniform unseen batch without replacement', 'real_policy': 'filtered student proposal with uniform branch and bounded attempts',
                'boundary': 'full domain only; real FE exhaustion is not a Bellman boundary',
                'encoder': 'whole distinct archive mean/max neural embedding (approximation)',
                'posterior_prior': 'eta ~ N(0,I); sqrt(n) constant, sqrt(2) pairwise spins'}
    write_json(out/'config.json', metadata, text_copy=True)
    logfile = out/'metrics.txt'
    line('CONFIG', {'algorithm': 'bellman-posterior', 'n': config.n, 'budget': config.budget,
                   'gamma': config.gamma, 'teacher_samples': config.teacher_samples,
                   'real_branch': 'oracle', 'virtual_branch': 'posterior_model', 'device': str(device), 'out': str(out)}, path=logfile)
    logger = CSVLogger(out/'metrics.csv', FIELDS)
    start = perf_counter()
    step = virtual_batches = copies = restarts = 0

    def checkpoint():
        save_checkpoint(out/'checkpoint.pt', {'format': 'bellman-posterior', 'version': 1, 'config': metadata,
            'student': student.state_dict(), 'teacher': teacher.state_dict(), 'optimizer': optimizer.state_dict(),
            'archive': archive, 'posterior': posterior.state_dict(), 'trajectory': trajectory,
            'trajectory_eta': trajectory_eta, 'step': step, 'virtual_batches': virtual_batches,
            'teacher_copies': copies, 'trajectory_restarts': restarts,
            'counter': {**counter.state(), 'cache': counter.cache, 'seen': counter.seen, 'budget': config.budget}, **rng_state()})

    def record(values, phase, filtered=0, attempts=0, fallback=0, losses=(0., 0., 0.)):
        best = incumbent(archive)
        row = {**counter.state(), 'step': step, 'phase': phase, 'best': archive[best],
               'mean_reward': values.mean().item(), 'proposal_filtered': filtered, 'proposal_attempts': attempts,
               'fallback_samples': fallback, 'virtual_batches': virtual_batches, 'posterior_rank': len(posterior.U),
               'loss': losses[0], 'anchor_nll': losses[1], 'teacher_nll': losses[2], 'gamma': config.gamma,
               'optimizer_steps': step, 'teacher_copies': copies, 'trajectory_restarts': restarts,
               'elapsed': perf_counter()-start}
        logger.write(row)
        if step % config.log_every == 0 or not counter.remaining or len(archive) == 2**config.n:
            line('TRAIN', row, path=logfile)
        return row

    try:
        points = uniform_unseen(config.n, archive, 10)
        X = torch.tensor(points, device=device)
        values = counter.evaluate(X)
        posterior.observe(points, values)
        archive.update(zip(points, values.cpu().tolist()))
        row = record(values, 'init')
        while counter.remaining and len(archive) < 2**config.n:
            # Independent real-root transition plus one ongoing virtual trajectory.
            root_next = virtual_transition(archive, posterior, posterior.sample(), config.batch_size)
            virtual_batches += 1
            if trajectory is None or len(trajectory) == 2**config.n or random.random() < 1-config.gamma:
                trajectory, trajectory_eta = dict(archive), posterior.sample()
                restarts += 1
            trajectory_next = virtual_transition(trajectory, posterior, trajectory_eta, config.batch_size)
            virtual_batches += 1
            losses = []
            # Materialize ALL teacher targets before the single student update.
            targets = []
            with torch.no_grad():
                for source, successor in ((archive, root_next), (trajectory, trajectory_next)):
                    draws = teacher.sample(successor, config.gamma, config.teacher_samples) if config.gamma else None
                    targets.append((source, draws))
            for source, draws in targets:
                losses.append(distribution_loss(student, source, draws, config.gamma))
            total = torch.stack([x[0] for x in losses]).mean()
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
            step += 1
            trajectory = trajectory_next
            if step % config.teacher_every == 0:
                teacher.load_state_dict(student.state_dict())
                copies += 1
            points, filtered, attempts, fallback = real_batch(student, archive, config.gamma,
                min(config.batch_size, counter.remaining), config.uniform_prob, config.proposal_limit)
            X = torch.tensor(points, device=device)
            values = counter.evaluate(X)  # Only true query batches enter the counter.
            posterior.observe(points, values)
            archive.update(zip(points, values.cpu().tolist()))
            stats = tuple(torch.stack([x[i].detach() for x in losses]).mean().item() for i in range(3))
            row = record(values, 'real+virtual', filtered, attempts, fallback, stats)
            if step % config.save_every == 0:
                checkpoint()
        checkpoint()
        best = incumbent(archive)
        summary = {**row, 'best_solution': list(best), 'reason': 'domain_exhausted' if len(archive)==2**config.n else 'budget_exhausted',
                   'out': str(out), 'elapsed': perf_counter()-start}
        write_json(out/'summary.json', summary, text_copy=True)
        line('DONE', {'fe': counter.queries, 'best': archive[best], 'reason': summary['reason'],
                      'virtual_batches': virtual_batches, 'elapsed': summary['elapsed'], 'out': str(out)}, path=logfile)
        return summary
    finally:
        logger.close()
