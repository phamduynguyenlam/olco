import math
import pytest
import torch
from utils.structure_utils import StructuralLatentDistribution, Structures, eligible_edges, enumerate_structures


@pytest.mark.parametrize('mode', ['fixed', 'learned'])
@pytest.mark.parametrize('order', ['random', 'fixed'])
def test_valid_graphs_prior_mass_and_expected_counts(mode, order):
    prior = StructuralLatentDistribution(3, mode, .35, order).double()
    bank = prior.sample(4000)
    bank.validate()
    assert not (bank.adjacency & ~eligible_edges(bank.permutation)).any()
    assert not bank.adjacency.diagonal(dim1=1, dim2=2).any()
    ordered = bank.adjacency.gather(1, bank.permutation[:, :, None].expand(-1, -1, 3)).gather(2, bank.permutation[:, None, :].expand(-1, 3, -1))
    assert not torch.tril(ordered).any()
    if order == 'random':
        assert len(torch.unique(bank.permutation, dim=0)) == math.factorial(3)
    structures = enumerate_structures(prior)
    torch.testing.assert_close(prior.log_prob(structures).exp().sum(), torch.tensor(1., dtype=torch.float64))
    assert abs(bank.adjacency.sum((1, 2)).float().mean().item() - prior.expected_num_edges().item()) < .1
    assert prior.entropy().item() == pytest.approx(3 * (-.35*math.log(.35)-.65*math.log(.65)))
    # Direct Bernoulli product over exactly the permutation-eligible edges.
    sample = bank[:7]
    valid = eligible_edges(sample.permutation)
    expected = torch.where(sample.adjacency, math.log(.35), math.log(.65))
    expected = torch.where(valid, expected, 0).sum((1, 2)).double()
    torch.testing.assert_close(prior.graph_prior.log_prob(sample.adjacency, sample.permutation), expected)


@pytest.mark.parametrize('p', [0., 1.])
def test_fixed_endpoint_probabilities(p):
    prior = StructuralLatentDistribution(4, 'fixed', p)
    sample = prior.sample(8)
    expected = eligible_edges(sample.permutation) if p == 1 else torch.zeros_like(sample.adjacency)
    assert torch.equal(sample.adjacency, expected)
    assert torch.isfinite(prior.log_prob(sample)).all()
    assert prior.entropy() == 0
    assert not list(prior.parameters())


def test_invalid_structures_and_invalid_graph_mass():
    prior = StructuralLatentDistribution(4)
    u = prior.sample(3)
    bad = Structures(u.permutation.clone(), u.adjacency.clone())
    bad.adjacency[:, 0, 0] = True
    with pytest.raises(ValueError, match='self-loop'):
        bad.validate()
    assert torch.isneginf(prior.graph_prior.log_prob(bad.adjacency, bad.permutation)).all()
    bad = Structures(torch.zeros(3, 4, dtype=torch.long), u.adjacency)
    with pytest.raises(ValueError, match='permutation'):
        bad.validate()
    with pytest.raises(ValueError, match='limit'):
        enumerate_structures(StructuralLatentDistribution(8))


def test_graph_state_roundtrip_and_gradient():
    prior = StructuralLatentDistribution(4, 'learned', .2)
    sample = prior.sample(10)
    (-prior.log_prob(sample).mean()+prior.expected_num_edges()-.1*prior.entropy()).backward()
    assert torch.isfinite(prior.graph_prior.edge_logits.grad).all()
    assert prior.graph_prior.edge_logits.grad.abs().sum() > 0
    other = StructuralLatentDistribution(4, 'learned', .4)
    other.load_state_dict(prior.state_dict())
    torch.testing.assert_close(other.log_prob(sample), prior.log_prob(sample))
