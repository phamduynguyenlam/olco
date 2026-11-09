import math
import pytest
import torch
from latents import NoLatent, CategoricalLatent, FixedPermutationLatent
from latents import ContinuousLatent, RandomPermutationLatent


@pytest.mark.parametrize('latent', [NoLatent(), CategoricalLatent(3), FixedPermutationLatent(4, 8, seed=9)])
def test_finite_priors(latent):
    U = latent.enumerate()
    torch.testing.assert_close(latent.log_prob(U).exp().sum(), torch.tensor(1.0))
    assert torch.isfinite(latent.log_prob(latent.sample(100, 'cpu'))).all()


def test_distinct_permutations():
    latent = FixedPermutationLatent(4, 24)
    assert len(set(map(tuple, latent.enumerate().tolist()))) == math.factorial(4)
    with pytest.raises(ValueError):
        FixedPermutationLatent(2, 3)


def test_nonfinite_spaces():
    latent = RandomPermutationLatent(6)
    U = latent.sample(200, 'cpu')
    assert (U.sort(1).values == torch.arange(6)).all()
    torch.testing.assert_close(latent.log_prob(U), torch.full((200,), -math.lgamma(7)))
    with pytest.raises(ValueError):
        latent.enumerate()
    latent = ContinuousLatent(3)
    U = latent.sample(20000, 'cpu')
    assert U.mean().abs() < .02
    assert (U.var(0) - 1).abs().max() < .04
    torch.testing.assert_close(latent.log_prob(U), torch.distributions.Normal(0., 1.).log_prob(U).sum(-1))
    with pytest.raises(ValueError):
        latent.enumerate()
