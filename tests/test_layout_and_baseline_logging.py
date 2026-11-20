import csv
import json
from types import SimpleNamespace

import pytest
import torch

from eda_strategies.Abstract_EDA import Abstract_EDA
from eda_strategies.FactoryStrategyEA import FactoryStrategyEA
from main_olco import Config
from scripts.rl_eda_logging import BaselineLogger


def test_strategy_requires_the_sampled_population():
    config = Config(n=4, hidden=5, layers=1, embedding_dim=3)
    strategy = FactoryStrategyEA().createStrategyEA("OLCO", config, 2, "cpu")
    assert isinstance(strategy, Abstract_EDA)
    with pytest.raises(ValueError, match="freshly sampled population"):
        strategy.updateDistribution(torch.zeros(2, 4), torch.zeros(2))
    population = strategy.sample_solutions(2)
    with pytest.raises(ValueError, match="freshly sampled population"):
        strategy.updateDistribution(population.clone(), torch.ones(2))
    result = strategy.updateDistribution(population, torch.ones(2))
    assert result["generator_updates"] == config.ppo_epochs
    assert "graph_updates" not in result
    with pytest.raises(ValueError, match="freshly sampled population"):
        strategy.updateDistribution(population, torch.ones(2))


def test_baseline_log_counts_and_rng_isolation(tmp_path, capsys):
    config = dict(type_problem="QUBO", dim=4, type_instance=5, seed=2,
                  nb_instances_test=2, nb_restarts=2, lambda_=10, nb_train=50,
                  budget=20, device="cpu", log_every=2)
    state = torch.get_rng_state().clone()
    logger = BaselineLogger(tmp_path / "result.txt", config)
    strategy = SimpleNamespace(last_update_metrics={"policy_loss": 0.25, "kl": 0.01})
    for step in (1, 2):
        logger.record(step, 10, torch.tensor([1., 2., 3., 4.])*step,
                      torch.zeros(4, 10), strategy)
    summary = logger.finish()
    assert torch.equal(state, torch.get_rng_state())
    assert summary["fe"] == 20 and summary["total_objective_evaluations"] == 80
    assert summary["generator_updates"] == 100
    assert [(r["instance"], r["restart"]) for r in summary["per_run"]] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert [r["best"] for r in summary["per_run"]] == [2., 4., 6., 8.]
    with (logger.out / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["fe"] for r in rows] == ["10", "20"]
    with (logger.out / "per_run_metrics.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 8
    assert json.loads((logger.out / "summary.json").read_text())["best"] == 5.
    output = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in output] == ["CONFIG", "TRAIN", "DONE"]
    assert "TRAIN fe=20" in (logger.out / "training.log").read_text()
    assert all((logger.out / name).exists() for name in ("config.txt", "metrics.txt", "summary.txt"))
