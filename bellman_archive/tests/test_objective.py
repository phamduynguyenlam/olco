import pytest
import torch
from bellman_archive.policy import ArchivePolicy
from bellman_archive.objective import mixture_loss, source_weights


def test_batch_source_formula_multiplicity_and_detach():
    values = torch.tensor([3., 3., -1.], dtype=torch.double, requires_grad=True)
    w = source_weights(values, 2., .5)
    torch.testing.assert_close(w, values.detach().softmax(0))
    assert not w.requires_grad
    assert w[0] == w[1] and w[:2].sum() > w[2]
    torch.testing.assert_close(w, source_weights(values.detach() + 1000, 2., .5))
    assert w[2] > 0  # No positive-part clipping of negative scores.
    torch.testing.assert_close(source_weights(torch.tensor([10.]), 1., 1.), torch.ones(1, dtype=torch.double))


def test_source_is_empirical_not_full_space_gibbs():
    # A nonuniform empirical batch: 9 occurrences of action 0, 1 of action 1.
    values = torch.tensor([0.] * 9 + [1.], dtype=torch.double)
    weights = source_weights(values, 1., 1.)
    action_masses = torch.stack([weights[:9].sum(), weights[9]])
    expected = (torch.tensor([.9, .1], dtype=torch.double) * torch.tensor([0., 1.]).double().exp())
    expected /= expected.sum()
    torch.testing.assert_close(action_masses, expected)
    assert not torch.allclose(action_masses, torch.tensor([0., 1.]).double().softmax(0))


def test_parent_loss_teacher_mean_and_frozen_targets():
    model = ArchivePolicy(2, 4)
    parent = model.distribution([((0, 0), 1.)])
    actions = torch.tensor([[0, 0], [0, 1], [0, 1]])
    weights = source_weights(torch.tensor([1., 2., 2.]), 1., 1.)
    original_weights = weights.clone()
    # k=5 differs from m=3; teacher can overlap evaluated points.
    teacher = torch.tensor([[0, 0], [1, 1], [1, 1], [1, 1], [0, 1]])
    loss, source, teacher_loss = mixture_loss(parent, actions, weights, teacher, .6)
    torch.testing.assert_close(source, -(weights * parent.log_prob(actions)).sum())
    torch.testing.assert_close(teacher_loss, -parent.log_prob(teacher).sum() / 5)
    torch.testing.assert_close(loss, .4 * source + .6 * teacher_loss)
    optimizer = torch.optim.Adam(model.parameters(), lr=.1)
    loss.backward()
    optimizer.step()
    torch.testing.assert_close(weights, original_weights)
    assert not teacher.requires_grad
    reward_only, _, zero = mixture_loss(model.distribution(), actions, weights, gamma=0)
    torch.testing.assert_close(reward_only, -(weights * model.distribution().log_prob(actions)).sum())
    assert zero == 0
    with pytest.raises(ValueError, match='requires frozen teacher'):
        mixture_loss(parent, actions, weights, gamma=.5)
