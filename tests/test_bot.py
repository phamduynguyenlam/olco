import hashlib
import importlib.util
from itertools import product
import json
from pathlib import Path

import pytest
import torch

from benchmark_functions.bot import BestOfTraps, OptimumCoverage
from environment.loaders import make_benchmark
from environment.runner import train
from main_olco import Config
from scripts.rl_eda_logging import BaselineLogger
from utils.run_naming import run_directory_name


def baseline_adapter():
    path = Path(__file__).resolve().parents[1] / 'baseline/RL-EDA/source_code/environment/bot.py'
    spec = importlib.util.spec_from_file_location('baseline_bot', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference(x, benchmark):
    totals = []
    for order, target in zip(benchmark.permutations.tolist(), benchmark.optima.tolist(), strict=True):
        total = 0
        for start in range(0, len(x), benchmark.k):
            matches = sum(x[j] == target[j] for j in order[start:start + benchmark.k])
            total += benchmark.k if matches == benchmark.k else benchmark.k - 1 - matches
        totals.append(total)
    return max(totals)


@pytest.mark.parametrize('modes', [1, 2])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_exhaustive_raw_fitness_and_optima(modes, device):
    benchmark = BestOfTraps.generated(8, 4, modes, '0', 123)
    X = torch.tensor(list(product((0, 1), repeat=8)), device=device)
    raw = benchmark.evaluate(X)
    expected = torch.tensor([reference(row, benchmark) for row in X.tolist()], device=device, dtype=torch.float32)
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)
    assert set(map(tuple, X[raw == 8].tolist())) == set(map(tuple, benchmark.optima.tolist()))


def test_paired_instance_files_seed_independence_and_baseline_slices(tmp_path):
    config = dict(problem='bot', n=8, bot_k=4, instance='0', instance_seed=123)
    small, large = (make_benchmark(Config(**config, bot_modes=modes, seed=seed))
                    for modes, seed in [(1, 0), (8, 42)])
    matching = make_benchmark(Config(**config, bot_modes=1, seed=42))
    torch.testing.assert_close(small.permutations, large.permutations[:1])
    torch.testing.assert_close(small.optima, large.optima[:1])
    assert small.to_bytes() == matching.to_bytes()
    path = tmp_path / 'bot.json'
    small.write(path)
    small.write(path)
    with pytest.raises(FileExistsError):
        large.write(path)
    loaded = make_benchmark(Config(**config, bot_modes=1, instance_path=str(path)))
    torch.testing.assert_close(small.permutations, loaded.permutations)
    torch.testing.assert_close(small.optima, loaded.optima)
    assert loaded.instance_metadata['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    X = torch.randint(2, (4, 5, 8))
    benchmarks = [small, loaded, large, large]
    actual = baseline_adapter().evaluate_bot(X, benchmarks)
    for index, benchmark in enumerate(benchmarks):
        torch.testing.assert_close(actual[index], benchmark.evaluate(X[index]))
    file_config = Config(**config, bot_modes=1, instance_path=str(path))
    assert '_bot8-k4-m1-i0-s0_' in run_directory_name(file_config)


@pytest.mark.parametrize('case', ['permutation','alphabet','duplicate','shape','dimension','block','modes'])
def test_invalid_instances(case, tmp_path):
    path = tmp_path / 'bad.json'
    data = json.loads(BestOfTraps.generated(8, 4, 2, 0, 123).to_bytes())
    if case == 'permutation':
        data['permutations'][0] = [0] * 8
    elif case == 'alphabet':
        data['optima'][0][0] = 2
    elif case == 'duplicate':
        data['optima'][1] = data['optima'][0]
    elif case == 'shape':
        data['optima'][0].pop()
    elif case == 'dimension':
        data['n'] = 7
    elif case == 'block':
        data['k'] = 2
    else:
        data['modes'] = 0
    path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError):
        BestOfTraps.load(path, n=8, k=4, modes=2)


def test_olco_duplicate_fe_partial_batch_and_exact_coverage(tmp_path, monkeypatch):
    from eda_strategies.PriorPPO import PriorPPO

    config = Config(problem='bot', n=8, bot_k=4, bot_modes=2, instance='0', budget=5,
                    batch_size=4, ppo_epochs=1, device='cpu', hidden=4,
                    policy_arch='ar', objective='prior-ppo', latent_dim=0, out=str(tmp_path / 'olco'))
    benchmark = make_benchmark(config)
    off_target = next(row for row in product((0, 1), repeat=8) if list(row) not in benchmark.optima.tolist())
    scripted = torch.stack([torch.tensor(off_target), benchmark.optima[0], benchmark.optima[0],
                            torch.tensor(off_target), benchmark.optima[1]])
    method = PriorPPO.sample_solutions
    batches = iter((scripted[:4], scripted[4:]))

    def sample(self, count):
        X = next(batches)
        assert len(X) == count
        original = self.policy.sample
        self.policy.sample = lambda size: X
        try:
            return method(self, count)
        finally:
            self.policy.sample = original

    monkeypatch.setattr(PriorPPO, 'sample_solutions', sample)
    result = train(config)
    assert result['fe'] == result['objective_evaluations'] == 5
    assert result['generator_updates'] == result['duplicates'] == 2
    assert result['best'] == result['raw_optimum'] == 8
    assert result['best_normalized'] == result['optimal_mode_coverage'] == 1
    assert result['first_optimum_fe'] == 2 and result['all_optima_fe'] == 5
    tracker = OptimumCoverage(benchmark)
    unseen = tracker.observe(scripted[:1], benchmark.evaluate(scripted[:1]), 0, 0)
    assert unseen['optimal_modes_seen'] == 0 and unseen['first_optimum_fe'] is None


def test_baseline_budget_coverage_and_restart_order(tmp_path):
    adapter = baseline_adapter()
    instances = [BestOfTraps.generated(8, 4, 2, i, 123) for i in range(2)]
    targets = [instance.optima for instance in instances for _ in range(2)]

    class Strategy:
        lambda_ = 2

        def reset_learned_parameters(self, size):
            assert size == 4
            self.updates = 0

        def sample_solutions(self):
            first = torch.stack([target[0].repeat(2, 1) for target in targets])
            return (first if not self.updates else torch.stack(targets)).unsqueeze(-1)

        def updateDistribution(self, solutions, fitness):
            self.updates += 1
            assert fitness.shape == (4, 2) and torch.all(fitness == 8)

    config = dict(type_problem='BOT', dim=8, n=8, type_instance=4, instance=0, bot_k=4,
                  bot_modes=2, raw_optimum=8, instance_sha256=['hash0','hash1'],
                  instance_metadata=[b.instance_metadata for b in instances], seed=0,
                  nb_instances_test=2, nb_restarts=2, lambda_=2, nb_train=1, budget=4, device='cpu')
    path = tmp_path / 'baseline.txt'
    logger = BaselineLogger(path, config)
    adapter.run_bot(Strategy(), instances, 2, 4, logger, path)
    result = logger.finish()
    assert result['fe'] == result['objective_evaluations'] == 4
    assert result['total_objective_evaluations'] == 16
    assert result['optimal_modes_seen'] == 2 and result['unique_solutions'] == 2
    assert result['first_optimum_fe'] == 1 and result['all_optima_fe'] == 4
    assert [(row['instance'], row['restart']) for row in result['per_run']] == [(0,0),(0,1),(1,0),(1,1)]
    assert float(path.read_text().split(',')[1]) == 8
