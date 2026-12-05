"""Same-generation PPO oracle and the independent RL-EDA preference primitive."""
import pytest
import torch
from torch.nn import functional as F

from utils.loss import per_bit_surrogate_loss, preference_transfer_loss


@pytest.mark.parametrize('clipping',[False,True])
def test_same_generation_surrogate_value_and_gradient(clipping):
    def categorical(probability):
        p = torch.tensor(probability,dtype=torch.double)
        return torch.stack((1-p,p),dim=-1).log().requires_grad_()

    live = categorical([[.6,.3],[.7,.4]])
    old = categorical([[.2,.5],[.7,.8]])
    actions = torch.tensor([[1,0],[0,1]])
    advantage = torch.tensor([1.,-1.],dtype=torch.double,requires_grad=True)
    loss,info = per_bit_surrogate_loss(live,old,actions,advantage,kl_coef=.7,
                                     entropy_coef=.01,clipping=clipping,clip_epsilon=.2)
    ratio = (live.exp()/old.detach().exp()).gather(-1,actions.unsqueeze(-1)).squeeze(-1)
    signed = advantage.detach()[:,None]
    weighted = ratio*signed
    if clipping:
        weighted = torch.minimum(weighted,ratio.clamp(.8,1.2)*signed)
    kl = (old.detach().exp()*(old.detach()-live)).sum(-1).mean()
    expected = -weighted.mean()+.7*kl+.01*(live.exp()*live).sum(-1).mean()
    torch.testing.assert_close(loss,expected)
    torch.testing.assert_close(info['ratio_mean'],ratio.mean())
    torch.testing.assert_close(info['ratio_max'],ratio.max())
    torch.testing.assert_close(info['kl'],kl)
    actual_grad = torch.autograd.grad(loss,(live,old,advantage),allow_unused=True)
    assert actual_grad[1:]==(None,None)
    torch.testing.assert_close(actual_grad[0],torch.autograd.grad(expected,live)[0])


def test_preference_joint_normalization_and_detach():
    live = torch.tensor([-4.,-6.],requires_grad=True)
    loser = torch.tensor([-7.,-4.],requires_grad=True)
    old = torch.tensor([-6.,-7.],requires_grad=True)
    old_loser = torch.tensor([-7.,-6.],requires_grad=True)
    loss,info = preference_transfer_loss(live,loser,old,old_loser,dimension=16)
    margin = torch.tensor([2.,-1.])
    torch.testing.assert_close(info['preference_margin'],margin.mean())
    torch.testing.assert_close(loss,-F.logsigmoid(margin).mean()/16)
    loss.backward()
    assert old.grad is None and old_loser.grad is None
    torch.testing.assert_close(live.grad,-(-margin).sigmoid()/32)
    empty = live[:0]
    assert preference_transfer_loss(empty,empty,empty,empty,dimension=16)[0]==0
