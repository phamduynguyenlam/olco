import itertools
import torch
from bellman_archive.policy import ArchivePolicy


def domain(n):
    return torch.tensor(list(itertools.product((0, 1), repeat=n)))


def test_full_space_normalization_sampling_and_gradient():
    torch.manual_seed(5)
    torch.set_num_threads(1)
    model = ArchivePolicy(3, 8)
    with torch.no_grad():
        model.head.weight.normal_(0, 0.4)
        model.head.bias.fill_(0.7)
    archive = [((0, 0, 0), 1.), ((1, 0, 1), -2.)]
    distribution = model.distribution(archive, 0.2)
    X = domain(3)
    logs = distribution.log_prob(X)
    expected = model.p_log_prob(X, distribution.context).exp()
    torch.testing.assert_close(logs.exp(), expected)
    torch.testing.assert_close(expected.sum(), torch.tensor(1., dtype=torch.double))
    assert torch.isfinite(logs).all()  # Archive points are no longer excluded.
    gradient = torch.autograd.grad(logs[0], model.head.bias)[0]
    assert gradient.abs().item() > .01
    samples = distribution.sample(24000)
    ids = (samples * torch.tensor([4, 2, 1])).sum(1)
    observed = torch.bincount(ids, minlength=8).double() / len(samples)
    assert (observed - expected.detach()).abs().max() < .015
    assert ((samples == torch.tensor([0, 0, 0])).all(1)).any()


def test_encoder_invariance_time_and_empty_archive():
    model = ArchivePolicy(3, 8)
    archive = [((0, 1, 0), 5.), ((1, 1, 0), -3.)]
    torch.testing.assert_close(model.encode(archive, .2), model.encode(archive[::-1], .2))
    assert not torch.allclose(model.encode(archive, .2), model.encode(archive, .8))
    q = model.distribution()
    torch.testing.assert_close(q.log_prob(domain(3)).exp(), torch.full((8,), 1/8, dtype=torch.double))


def test_full_archive_is_still_a_legal_context():
    model = ArchivePolicy(3, 4)
    archive = [(tuple(x), float(sum(x))) for x in domain(3).tolist()]
    distribution = model.distribution(archive, 1.)
    assert torch.isfinite(distribution.log_prob(domain(3))).all()
    assert distribution.sample(9).shape == (9, 3)
