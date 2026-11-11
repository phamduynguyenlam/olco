"""Population optimizer lifecycle and checkpoint state ownership."""
import pytest
import torch

from eda_strategies.OLCO import OLCO
from environment.runner import train
from main_olco import Config, parser
from utils.checkpoints import load_checkpoint


@pytest.mark.parametrize("optimizer", ["ppo", "reinforce"])
@pytest.mark.parametrize("mode", ["reset", "persistent"])
def test_adam_population_lifecycle(optimizer, mode, monkeypatch):
    config = Config(n=4, optimizer=optimizer, adam_state=mode, ppo_epochs=3,
                    ppo_minibatch_size=3, graph_mode="learned", device="cpu")
    strategy = OLCO(config, 2, "cpu")
    policy = strategy.policy
    parameters = tuple(policy.parameters())
    graph_optimizer = strategy.graph_optimizer
    original_step = torch.optim.Adam.step
    first_steps = []
    expected_weights = None
    population_step = 0

    def observe_step(adam, *args, **kwargs):
        nonlocal population_step
        if adam is strategy.optimizer:
            if population_step == 0:
                # Optimizer reset must not reset or replace model parameters.
                assert strategy.policy is policy
                assert all(a is b for a, b in zip(parameters, strategy.policy.parameters()))
                for p, expected in zip(parameters, expected_weights):
                    torch.testing.assert_close(p.detach(), expected, rtol=0, atol=0)
                first_steps.append(max((int(s["step"]) for s in adam.state.values()), default=0))
            population_step += 1
        return original_step(adam, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", observe_step)
    counts = []
    for size in (4, 2):
        X = strategy.sample_solutions(size)
        expected_weights = [p.detach().clone() for p in parameters]
        previous = strategy.optimizer
        population_step = 0
        strategy.updateDistribution(X, torch.arange(size, dtype=torch.float32) + 1)
        updates = (6 if size == 4 else 3) if optimizer == "ppo" else 1
        counts.append(updates)
        assert population_step == updates
        assert (strategy.optimizer is previous) == (mode == "persistent")
        assert strategy.graph_optimizer is graph_optimizer
        assert {int(s["step"]) for s in graph_optimizer.state.values()} == {len(counts)}
        expected_steps = updates if mode == "reset" else sum(counts)
        assert {int(s["step"]) for s in strategy.optimizer.state.values()} == {expected_steps}
    assert first_steps == ([0, 0] if mode == "reset" else [0, counts[0]])
    assert strategy.generator_updates == sum(counts)


@pytest.mark.parametrize("mode,steps", [("reset", 3), ("persistent", 9)])
def test_checkpoint_uses_current_population_optimizer(tmp_path, mode, steps):
    out = tmp_path / "run"
    summary = train(Config(n=4, budget=6, batch_size=4, ppo_epochs=3,
                           ppo_minibatch_size=3, adam_state=mode, device="cpu", out=str(out)))
    assert summary["generator_updates"] == 9
    assert summary["fe"] == summary["objective_evaluations"] == 6
    _, payload = load_checkpoint(out / "checkpoint.pt")
    assert payload["resolved_config"].adam_state == mode
    assert {int(s["step"]) for s in payload["generator_optimizer"]["state"].values()} == {steps}


def test_adam_cli():
    assert parser().parse_args([]).adam_state == "reset"
    assert parser().parse_args(["--adam-state", "persistent"]).adam_state == "persistent"
    with pytest.raises(ValueError, match="adam_state"):
        Config(adam_state="invalid").validate()
