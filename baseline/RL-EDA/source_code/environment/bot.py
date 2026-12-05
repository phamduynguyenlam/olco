"""RL-EDA adapter for the shared Best-of-Traps objective."""
from pathlib import Path
import sys

import numpy as np
import torch

# Keep the upstream runner's local environment and utils first on sys.path.
sys.path.append(str(Path(__file__).resolve().parents[4]))
from benchmark_functions.bot import BestOfTraps, OptimumCoverage, instance_filename, validate_shape
from benchmark_functions.catalog import PROBLEMS_DIR


def add_bot_options(parser):
    parser.add_argument('--bot-k', type=int, default=5, help='BoT trap block size')
    parser.add_argument('--bot-modes', type=int, default=4, help='BoT number of trap components')
    parser.add_argument('--instance', type=int, default=0, help='First instance index (QUBO defaults to 1)')
    parser.add_argument('--instance-path', help='Override the shared benchmark directory or supply a BoT JSON/NAS SQLite file')


def load_bot_instances(parser, args):
    if args.knownIG:
        parser.error('BoT does not support --knownIG')
    if args.nb_instances_test < 1 or args.nb_restarts < 1 or args.instance < 0:
        parser.error('BoT requires positive instance/restart counts and a nonnegative instance index')
    if args.lambda_ < 1 or args.budget < 1 or args.budget % args.lambda_:
        parser.error('RL-EDA BoT requires a positive budget divisible by lambda_ (fixed population size)')
    path = Path(args.instance_path) if args.instance_path else PROBLEMS_DIR / 'BoT'
    shape = (args.dim, args.bot_k, args.bot_modes)
    try:
        validate_shape(*shape)
        if not path.is_dir() and args.nb_instances_test != 1:
            raise ValueError('Pass an instance directory for multiple BoT instances')
        instances = []
        for index in range(args.instance, args.instance + args.nb_instances_test):
            file = path / instance_filename(*shape, index) if path.is_dir() else path
            benchmark = BestOfTraps.load(file,n=args.dim,k=args.bot_k,modes=args.bot_modes)
            if benchmark.instance_id != str(index):
                raise ValueError(f'BoT file instance_id differs from requested instance {index}')
            instances.append(benchmark)
        return instances
    except (OSError, ValueError) as error:
        parser.error(str(error))


def evaluate_bot(solutions, benchmarks):
    """One shared oracle per [B,n] slice, in instance-major restart order."""
    if solutions.ndim != 3 or len(solutions) != len(benchmarks):
        raise ValueError('Expected one [B,n] solution batch per BoT run')
    return torch.stack([benchmark.evaluate(batch) for batch, benchmark in zip(solutions, benchmarks, strict=True)])


def run_bot(strategy, instances, restarts, budget, logger, legacy_file):
    benchmarks = [benchmark for benchmark in instances for _ in range(restarts)]
    trackers = [OptimumCoverage(benchmark) for benchmark in benchmarks]
    seen = [set() for _ in benchmarks]
    strategy.reset_learned_parameters(len(benchmarks))
    size = strategy.lambda_
    best = None
    for step in range(1, budget // size + 1):
        solutions = strategy.sample_solutions()
        bits = solutions.squeeze(-1)
        fitness = evaluate_bot(bits, benchmarks)
        current = fitness.amax(dim=1)
        best = current if best is None else torch.maximum(best, current)
        diagnostics = []
        for index, (batch, reward, score, tracker) in enumerate(zip(bits, fitness, best.tolist(), trackers, strict=True)):
            rows = {tuple(row) for row in batch.tolist()}
            seen[index].update(rows)
            coverage = tracker.observe(batch, reward, (step - 1) * size, score)
            diagnostics.append({'unique_solutions': len(seen[index]),
                                'population_unique_fraction': len(rows) / size, **coverage})
        strategy.updateDistribution(solutions, fitness)
        logger.record(step, size, best, fitness, strategy, per_run_diagnostics=diagnostics)
        fe = step * size
        if fe % 100 == 0 or fe == budget:
            scores = best.cpu().numpy()
            percentiles = np.percentile(scores, [2, 5, 10, 25, 50, 75, 90, 95, 98])
            row = (fe, scores.mean(), percentiles[4], scores.std(), *percentiles)
            with open(legacy_file, 'a', encoding='utf-8') as stream:
                stream.write(','.join(map(str, row)) + '\n')
