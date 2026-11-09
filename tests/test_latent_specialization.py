import pytest
import torch

from benchmarks import QUBO
from latents import ContinuousLatent
from policy import ConditionalAutoregressivePolicy
from run import Config
from scripts.diagnose_latent import diagnose, diversity


def test_normalized_hamming_all_pairs():
    separated = torch.tensor([[[0, 0], [0, 0]], [[1, 1], [1, 1]]])
    within, between = diversity(separated, 2)
    torch.testing.assert_close(within, torch.zeros(2, dtype=torch.float64))
    assert between == 1
    matching_groups = torch.tensor([[[0], [0], [1], [1]], [[0], [0], [1], [1]]])
    within, between = diversity(matching_groups, 2)
    torch.testing.assert_close(within, torch.full((2,), 2/3, dtype=torch.float64))
    assert between == .5


def test_independent_conditionals_have_zero_bank_information(tmp_path, monkeypatch):
    config = Config(n=4, latent="continuous", latent_dim=2, hidden=3, layers=1)
    latent = ContinuousLatent(2)
    policy = ConditionalAutoregressivePolicy(4, 2, latent, hidden=3, layers=1)
    with torch.no_grad():
        for p in policy.parameters():
            p.zero_()
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"config": config.to_dict(), "latent": latent, "benchmark": QUBO.generated(4),
                "policy": policy.state_dict()}, checkpoint)
    monkeypatch.setattr(QUBO, "evaluate", lambda *args: pytest.fail("Specialization must not query objective"))
    result = diagnose(checkpoint, num_latents=4, samples_per_latent=20, bootstrap_samples=20,
                      device="cpu", out=tmp_path / "result")
    assert result["estimated_mi_nats"] == pytest.approx(0, abs=1e-6)
    assert abs(result["between_minus_within"]) < .08
    assert result["objective_evaluations"] == result["optimizer_updates"] == 0
    assert result["sampled_solutions"] == 80
    assert (tmp_path / "result" / "latent_samples.npz").is_file()
