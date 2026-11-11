"""Exact old||new conditional KL, frozen rollout targets, and loss scaling."""
from dataclasses import replace

import pytest
import torch

from main_olco import Config, parser
from utils.estimators import PPOEstimator, RolloutBatch, clipped_ppo_objective
from utils.olco_utils import make_policy
from utils.structure_utils import make_structural_distribution


@pytest.mark.parametrize("arch", ["shared-v1", "pervar-legacy", "pervar-dag"])
@pytest.mark.parametrize("alphabet", [2, 3])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_exact_kl_loss_and_gradient(arch, alphabet, reduction):
    torch.manual_seed(42)
    config = Config(n=4, policy_arch=arch, hidden=5, layers=1, embedding_dim=2,
                    dense_hidden=5, sparse_hidden=3, ppo_reduction=reduction)
    policy = make_policy(config, alphabet, "cpu").double()
    structures = make_structural_distribution(config, "cpu").sample(6)
    X = policy.sample(structures)
    old_all = policy.action_logits(X, structures).log_softmax(-1).detach().requires_grad_(True)
    targets = X.gather(1, structures.permutation).long().unsqueeze(-1)
    old_selected = old_all.detach().gather(-1, targets).squeeze(-1).requires_grad_(True)
    advantages = torch.linspace(-2, 3, 6, dtype=torch.float64, requires_grad=True)
    batch = RolloutBatch(X, structures, advantages, old_selected, old_all)
    initial = PPOEstimator().estimate(policy, batch, config)
    assert initial.diagnostics["ppo_exact_kl"] == 0
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.add_(torch.randn_like(parameter) * .25)
    # Nontrivial order/subset tests minibatch alignment of every frozen context.
    batch = batch.select(torch.tensor([4, 0, 3]))
    current = policy.action_logits(batch.X, batch.structures).log_softmax(-1)
    old = batch.old_distribution_log_probs.detach()
    reference = torch.distributions.kl_divergence(
        torch.distributions.Categorical(logits=old),
        torch.distributions.Categorical(logits=current)).mean()
    reverse = torch.distributions.kl_divergence(
        torch.distributions.Categorical(logits=current),
        torch.distributions.Categorical(logits=old)).mean()
    assert abs((reference - reverse).item()) > 1e-8
    selected = current.gather(-1, batch.X.gather(1, batch.structures.permutation).long().unsqueeze(-1)).squeeze(-1)
    surrogate, _ = clipped_ppo_objective(selected, batch.old_action_log_probs, batch.advantages, config.ppo_clip)
    ppo = -(surrogate.mean() if reduction == "mean" else surrogate.sum(1).mean())
    result = PPOEstimator().estimate(policy, batch, config)
    torch.testing.assert_close(result.loss, ppo + reference)
    assert result.diagnostics["ppo_kl_penalty"] == pytest.approx(reference.item())
    parameters = tuple(policy.parameters())
    actual = torch.autograd.grad(result.loss, parameters, retain_graph=True, allow_unused=True)
    expected = torch.autograd.grad(ppo + reference, parameters, retain_graph=True, allow_unused=True)
    for a, b in zip(actual, expected):
        if a is not None:
            torch.testing.assert_close(a, b)
    result.loss.backward()
    assert old_all.grad is None and old_selected.grad is None and advantages.grad is None
    disabled = PPOEstimator().estimate(policy, batch, replace(config, ppo_kl_coef=0))
    torch.testing.assert_close(disabled.loss, ppo)
    batch.old_distribution_log_probs = None
    with pytest.raises(ValueError, match="full old categorical"):
        PPOEstimator().estimate(policy, batch, config)
    torch.testing.assert_close(PPOEstimator().estimate(policy, batch, replace(config, ppo_kl_coef=0)).loss, ppo)


@pytest.mark.parametrize("value", [-.1, float("nan"), float("inf")])
def test_invalid_kl_coefficient(value):
    with pytest.raises(ValueError, match="ppo_kl_coef"):
        Config(ppo_kl_coef=value).validate()


def test_kl_cli_default_and_override():
    assert parser().parse_args([]).ppo_kl_coef == 1.0
    assert parser().parse_args(["--ppo-kl-coef", "0.1"]).ppo_kl_coef == .1
    assert parser().parse_args(["--ppo-kl-coef", "0"]).ppo_kl_coef == 0


def test_regularized_training_logs_and_evaluation_budget(tmp_path, capsys):
    import csv
    import json
    from environment.runner import train
    from utils.checkpoints import load_checkpoint

    out = tmp_path / "regularized"
    summary = train(Config(n=8, budget=10, batch_size=4, ppo_epochs=3,
                           ppo_minibatch_size=3, device="cpu", out=str(out)))
    terminal = capsys.readouterr().out
    assert summary["fe"] == summary["objective_evaluations"] == 10
    assert summary["generator_updates"] == 15
    assert (out / "metrics.txt").read_text(encoding="utf-8") == terminal
    rows = list(csv.DictReader((out / "metrics.csv").open(encoding="utf-8", newline="")))
    assert [int(row["fe"]) for row in rows] == [4, 8, 10]
    for row in rows:
        assert float(row["ppo_kl_penalty"]) == pytest.approx(float(row["ppo_exact_kl"]))
    assert "ppo_exact_kl=" in terminal and "ppo_kl_penalty=" in terminal
    assert json.loads((out / "config.json").read_text(encoding="utf-8"))["ppo_kl_coef"] == 1.0
    _, payload = load_checkpoint(out / "checkpoint.pt")
    assert payload["resolved_config"].ppo_kl_coef == 1.0
