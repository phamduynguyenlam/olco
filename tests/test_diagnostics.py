"""Paired comparisons must measure one frozen policy, never two trained runs."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from diagnostics import diagnose_gradient, summarize_paired_gradients
from run import Config, parser
from trainer import train, load_checkpoint
from utils import seed_all


@pytest.mark.parametrize("latent", ["categorical", "fixed-permutation"])
def test_frozen_paired_batches_and_exhaustive_reference(tmp_path, monkeypatch, latent):
    import diagnostics
    original = diagnostics.paired_policy_gradients
    observed = []
    frozen = None

    def inspect_pair(policy, batch, distribution, config):
        nonlocal frozen
        parameters = torch.cat([p.detach().flatten() for p in policy.parameters()])
        if frozen is None:
            frozen = parameters.clone()
        torch.testing.assert_close(parameters, frozen, rtol=0, atol=0)
        assert not policy.training
        assert all(p.grad is None for p in policy.parameters())
        observed.append((batch.X.clone(), batch.U.clone(), batch.advantages.clone()))
        return original(policy, batch, distribution, config)

    monkeypatch.setattr(diagnostics, "paired_policy_gradients", inspect_pair)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("Optimizer step during diagnostics"))
    config = Config(mode="diagnose-gradient", n=4, latent=latent, num_latents=3, hidden=5, layers=1,
                    diag_batches=12, diag_batch_size=5, diag_baseline=1.25, diag_seed=7,
                    device="cpu", save_gradients=True, out=str(tmp_path / "paired"))
    result = diagnose_gradient(config)
    assert len(observed) == 12
    assert result["policy_parameters_unchanged"]
    assert result["optimization_fe"] == 0
    assert result["paired_objective_evaluations"] == 60
    assert result["reference_objective_evaluations"] == 16
    assert result["diagnostic_objective_evaluations"] == 76
    assert result["reference"]["method"] == "exhaustive"
    data = np.load(tmp_path / "paired" / "gradient_vectors.npz")
    joint, exact = torch.from_numpy(data["joint"]), torch.from_numpy(data["exact_marginal"])
    torch.testing.assert_close(torch.tensor(result["joint"]["mean_gradient"], dtype=torch.float64), joint.mean(0))
    assert result["joint"]["covariance_trace"] == pytest.approx(joint.var(0).sum().item())
    assert result["exact_marginal"]["covariance_trace"] == pytest.approx(exact.var(0).sum().item())
    for name, gradients in [("joint", joint), ("exact_marginal", exact)]:
        mse = (gradients - torch.from_numpy(data["reference"])).square().sum(1).mean().item()
        assert result[name]["gradient_mse_to_reference"] == pytest.approx(mse)
    frame = pd.read_csv(tmp_path / "paired" / "gradient_diagnostics.csv")
    assert len(frame) == 12 and (frame.baseline == 1.25).all()
    assert frame.paired_diagnostic_objective_evaluations.iloc[-1] == 60
    assert not (tmp_path / "paired" / "checkpoint.pt").exists()
    assert json.loads((tmp_path / "paired" / "gradient_diagnostics.json").read_text())["optimization_fe"] == 0


def test_checkpoint_policy_prior_problem_and_optimizer_preserved(tmp_path, monkeypatch):
    trained = tmp_path / "trained"
    train(Config(n=4, latent="fixed-permutation", num_latents=3, hidden=5, layers=1,
                 problem="nk3", epistasis=1, budget=9, batch_size=4, device="cpu", out=str(trained)))
    checkpoint = trained / "checkpoint.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    policy, before = load_checkpoint(checkpoint)
    monkeypatch.setattr(torch.optim.Adam, "__init__", lambda *a, **k: pytest.fail("Optimizer constructed during diagnostics"))
    config = Config(mode="diagnose-gradient", checkpoint=str(checkpoint),
                    n=64, latent="continuous", hidden=64, diag_batches=5, diag_batch_size=4,
                    device="cpu", save_gradients=True, out=str(tmp_path / "diagnostic"))
    result = diagnose_gradient(config)
    assert result["policy_config"]["n"] == 4
    assert result["latent_metadata"]["type"] == "fixed-permutation"
    assert result["instance_id"] == before["benchmark"].instance_id
    assert result["fixed_baseline"] == before["baseline"]
    assert result["checkpoint_optimization_fe"] == 9
    assert result["checkpoint_sha256"] == digest
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    _, after = load_checkpoint(checkpoint)
    torch.testing.assert_close(before["optimizer"], after["optimizer"])
    torch.testing.assert_close(before["policy"], after["policy"])
    # Recreate the FIRST diagnostic batch from the saved policy and diagnostic RNG.
    # Both stored estimators must use these identical actions and advantages.
    seed_all(config.diag_seed)
    U = policy.latent_distribution.sample(config.diag_batch_size, "cpu")
    X = policy.sample(U)
    advantages = before["benchmark"].evaluate(X) - before["baseline"]
    from estimators import Batch
    from diagnostics import paired_policy_gradients
    joint, exact = paired_policy_gradients(policy, Batch(X, U, advantages), policy.latent_distribution, config)
    raw = np.load(tmp_path / "diagnostic" / "gradient_vectors.npz")
    np.testing.assert_allclose(raw["joint"][0], joint.numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(raw["exact_marginal"][0], exact.numpy(), rtol=0, atol=0)


def test_independent_mc_reference_and_reproducible_paired_samples(tmp_path):
    config = Config(mode="diagnose-gradient", n=13, latent="categorical", num_latents=2,
                    hidden=3, layers=1, diag_batches=4, diag_batch_size=3,
                    reference_batches=8, diag_seed=8, save_gradients=True, device="cpu", out=str(tmp_path / "a"))
    a = diagnose_gradient(config)
    config.reference_batches, config.out = 12, str(tmp_path / "b")
    b = diagnose_gradient(config)
    assert a["reference"]["method"] == "independent_monte_carlo_exact_marginal"
    assert a["reference"]["seed"] != config.diag_seed
    assert a["reference"]["mean_gradient_standard_error_norm"] > 0
    assert a["diagnostic_objective_evaluations"] == (4 + 8) * 3
    assert b["diagnostic_objective_evaluations"] == (4 + 12) * 3
    left = np.load(tmp_path / "a" / "gradient_vectors.npz")
    right = np.load(tmp_path / "b" / "gradient_vectors.npz")
    np.testing.assert_array_equal(left["joint"], right["joint"])
    np.testing.assert_array_equal(left["exact_marginal"], right["exact_marginal"])


def test_paired_uncertainty_and_degenerate_cases():
    joint = torch.tensor([[0., 1.], [2., 0.], [3., 2.], [-1., 3.]], dtype=torch.float64)
    marginal = joint / 2
    result = summarize_paired_gradients(joint, marginal, bootstrap_samples=200)
    assert result["variance_reduction_ratio"] == pytest.approx(4.)
    assert result["variance_reduction_ratio_ci95"] == pytest.approx([4., 4.])
    delta = joint - marginal
    assert result["mean_gradient_difference_standard_error_norm"] == pytest.approx(math.sqrt(delta.var(0).sum().item() / 4))
    assert result["joint"]["covariance_trace_standard_error"] > 0
    assert result["mean_gradient_cosine_similarity"] == pytest.approx(1.)
    identical = summarize_paired_gradients(joint, joint, bootstrap_samples=100)
    assert identical["mean_gradient_difference_norm_ci95"] == [0., 0.]
    zero = summarize_paired_gradients(torch.zeros(2, 3), torch.zeros(2, 3), bootstrap_samples=100)
    assert zero["variance_reduction_ratio"] is None
    assert zero["mean_gradient_cosine_similarity"] is None


@pytest.mark.parametrize("changes", [dict(latent="continuous"), dict(latent="random-permutation"),
    dict(utility="normalized"), dict(utility="rank"), dict(diag_batches=1), dict(diag_batch_size=0),
    dict(reference_batches=1), dict(diag_baseline=float("nan"))])
def test_invalid_diagnostic_configs(changes):
    with pytest.raises(ValueError):
        Config(mode="diagnose-gradient", **changes).validate()


def test_nonfinite_checkpoint_is_rejected(tmp_path):
    train(Config(n=4, latent="continuous", hidden=3, layers=1, budget=2, batch_size=2,
                 device="cpu", out=str(tmp_path / "trained")))
    with pytest.raises(ValueError, match="enumerable"):
        diagnose_gradient(Config(mode="diagnose-gradient", checkpoint=str(tmp_path / "trained" / "checkpoint.pt"),
                                 device="cpu", out=str(tmp_path / "invalid")))
    assert not (tmp_path / "invalid").exists()


def test_cli_mode(tmp_path):
    assert parser().parse_args(["--mode", "diagnose-gradient"]).diag_batches == 200
    result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "run.py"),
        "--mode", "diagnose-gradient", "--n", "4", "--latent", "categorical", "--num-latents", "2",
        "--hidden", "3", "--layers", "1", "--diag-batches", "3", "--diag-batch-size", "2",
        "--device", "cpu", "--out", str(tmp_path / "cli")], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DIAG_DONE" in result.stdout and "optimization_fe=0" in result.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_frozen_diagnostics_cuda(tmp_path):
    result = diagnose_gradient(Config(mode="diagnose-gradient", n=4, latent="fixed-permutation", num_latents=3,
        hidden=4, layers=1, diag_batches=4, diag_batch_size=3, device="cuda", out=str(tmp_path / "cuda")))
    assert result["policy_parameters_unchanged"] and result["diagnostic_objective_evaluations"] == 28
