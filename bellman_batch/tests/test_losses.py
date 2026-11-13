import pytest
import torch
from bellman_batch.policy import Actor
from bellman_batch.critic import Critic, make_target, update_target
from bellman_batch.losses import batch_ranks, actor_loss, critic_loss, td_target


@pytest.mark.parametrize('scores,expected', [([3, 1, 2], [1, -1, 0]),
    ([2, 2, 1, 4], [0, 0, -1, 1]), ([7, 7, 7], [0, 0, 0]), ([5], [0])])
def test_average_tie_and_singleton_ranks(scores, expected):
    torch.testing.assert_close(batch_ranks(torch.tensor(scores).float()), torch.tensor(expected).float())


def test_terminal_td_detach_and_ema():
    critic = Critic(2)
    target = make_target(critic)
    S = torch.tensor([[0., 0., .5, .5, 0., 1.], [1., 1., .5, .5, 2., 0.]])
    assert critic(S)[1] == 0
    assert target(S)[1] == 0
    z = td_target(torch.tensor([2., 4.]), S, target)
    assert z[1] == 4 and not z.requires_grad
    loss = critic_loss(critic, S, z.requires_grad_())
    loss.backward()
    assert z.grad is None and all(p.grad is None for p in target.parameters())
    before = [p.clone() for p in target.parameters()]
    with torch.no_grad():
        for p in critic.parameters():
            p.add_(1.)
    update_target(target, critic, .2)
    for p, old in zip(target.parameters(), before):
        torch.testing.assert_close(p, old+.2)


def test_actor_loss_formula_frozen_weights_and_exact_kl():
    torch.manual_seed(4)
    actor = Actor(2, 4, 1)
    X = torch.tensor([[0, 1], [1, 0]])
    orders = torch.tensor([[0, 1], [1, 0]])
    S = torch.zeros(6)
    old = actor.action_logits(X, S, orders).log_softmax(-1).detach()
    with torch.no_grad():
        actor.layers[-1].bias.add_(1.)
    weights = torch.tensor([1., -2.], requires_grad=True)
    current = actor.action_logits(X, S, orders).log_softmax(-1)
    selected = X.gather(1, orders).unsqueeze(-1)
    ratios = (current.gather(-1, selected)-old.gather(-1, selected)).squeeze(-1).exp()
    clipped = torch.minimum(ratios*weights.detach()[:, None],
                            ratios.clamp(.8, 1.2)*weights.detach()[:, None])
    kl = (old.exp()*(old-current)).sum(-1).mean()
    loss, metrics = actor_loss(actor, X, S, orders, old, weights)
    torch.testing.assert_close(loss, -clipped.mean()+kl)
    assert metrics['ppo_exact_kl'] == pytest.approx(kl.item())
    loss.backward()
    assert weights.grad is None and metrics['ppo_clip_fraction'] > 0
