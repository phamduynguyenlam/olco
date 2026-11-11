"""RL-EDA rank weights, raw compatibility, and end-to-end reward selection."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from environment.runner import train
from main_olco import Config, parser
from utils.checkpoints import load_checkpoint
from utils.rewards import RewardProcessor


@pytest.mark.parametrize("values", [[7.], [3., 1., 2.], [4., 4., 1., 4.], list(range(9, -1, -1))])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_rank_matches_rl_eda(values, device):
    scores = torch.tensor(values, dtype=torch.float32, device=device, requires_grad=True)
    processor = RewardProcessor(reward="rank", baseline="ema")
    processor.value = 123.0
    actual = processor.advantages(scores)
    # Baseline code sorts candidates and applies np.linspace(-1,1,B).
    _, order = torch.sort(scores.detach().unsqueeze(0), dim=1)
    reference = torch.empty_like(scores)
    reference[order[0]] = torch.tensor(np.linspace(-1, 1, len(scores)), dtype=scores.dtype, device=device)
    torch.testing.assert_close(actual, reference)
    assert not actual.requires_grad
    assert processor.baseline == "none" and processor.value == 123.0
    # Rank depends on ordering, independently of objective units/offset.
    torch.testing.assert_close(actual, processor.advantages(scores * 10 + 500))


def test_raw_keeps_previous_ema_pipeline():
    explicit = RewardProcessor(reward="raw")
    legacy = RewardProcessor()
    for scores in [torch.tensor([10., 20.]), torch.tensor([-5., 30.])]:
        expected = scores - explicit.value
        torch.testing.assert_close(explicit.advantages(scores), expected)
        torch.testing.assert_close(legacy.advantages(scores), expected)
        assert explicit.value == legacy.value


def test_reward_cli_and_validation():
    assert parser().parse_args([]).reward == "raw"
    assert parser().parse_args(["--reward", "rank"]).reward == "rank"
    with pytest.raises(ValueError, match="reward"):
        Config(reward="invalid").validate()
    with pytest.raises(ValueError, match="utility raw"):
        Config(reward="rank", utility="normalized").validate()


@pytest.mark.parametrize("optimizer", ["ppo", "reinforce"])
@pytest.mark.parametrize("problem", ["qubo", "nk3"])
def test_rank_training_logs_checkpoints_and_raw_scores(tmp_path, optimizer, problem, capsys):
    out = tmp_path / "rank"
    result = train(Config(n=4, epistasis=1, reward="rank", optimizer=optimizer,
                          budget=7, batch_size=4, ppo_epochs=2, device="cpu", out=str(out)))
    terminal = capsys.readouterr().out
    assert "reward=rank baseline=none" in terminal
    assert (out / "metrics.txt").read_text(encoding="utf-8") == terminal
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["reward"] == "rank" and config["effective_baseline"] == "none"
    _, payload = load_checkpoint(out / "checkpoint.pt")
    assert payload["resolved_config"].reward == "rank"
    assert payload["baseline"] == 0.0
    assert result["fe"] == result["objective_evaluations"] == 7
    assert result["generator_updates"] == (4 if optimizer == "ppo" else 2)
    # Reporting continues to evaluate the original objective, not rank weights.
    score = payload["benchmark"].evaluate(torch.tensor([result["best_solution"]])).item()
    assert result["best"] == pytest.approx(score)
    with (out / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2


def test_rank_sweep_command_three_instances(tmp_path):
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "plan"
    command = [sys.executable, str(root / "scripts/sweep_phase1.py"), "--problems", "qubo",
               "--n", "128", "--epistasis", "5", "--instance-source", "rl-eda",
               "--instances", "1", "2", "3", "--seeds", "0", "--ablations", "pervar-dag-hybrid",
               "--reward", "rank", "--baseline", "none", "--adam-state", "reset", "--ppo-epochs", "50",
               "--ppo-kl-coef", "0.1", "--budget", "10000", "--batch-size", "10",
               "--ppo-minibatch-size", "10", "--device", "cuda:0", "--out", str(out), "--dry-run"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    lines = result.stdout.strip().splitlines()
    assert len(lines) == 3
    assert all("--reward rank" in line and "--adam-state reset" in line for line in lines)
    assert not out.exists()
