import pytest
import torch
from scripts.rl_eda_cost import reference_gradient, alignment_cost


def threshold(p):
    return -torch.nn.functional.threshold(-torch.nn.functional.threshold(p, .001, .001), -.999, -.999)


def test_output_alignment_matches_autograd_with_ratio_kl_signed_ranks_and_clamps():
    torch.manual_seed(2)
    R, B, N, H = 2, 3, 4, 2
    X = torch.randint(2, (R,B,N)).double()
    h_gen, h_train = torch.randn(R,B,N,H).double(), torch.randn(R,B,N,H).double()
    W = torch.randn(R,N,H,dtype=torch.double,requires_grad=True)
    bias = torch.randn(R,N,dtype=torch.double,requires_grad=True)
    logits_gen = (h_gen*W[:,None]).sum(-1)+bias[:,None]
    raw = logits_gen.sigmoid()
    p0 = threshold(raw)
    observed = torch.where(X==1, p0, 1-p0)
    fitness = torch.tensor([[2.,-3.,4.],[-1.,5.,2.]],dtype=torch.double)
    centered = fitness-fitness.mean(1,keepdim=True)
    objective = (centered*observed.log().sum(-1)).sum()/B
    ref_auto = torch.autograd.grad(objective,(W,bias))
    derivative = raw*(1-raw)*((raw>.001)&(raw<.999))
    ref = reference_gradient(h_gen,p0,derivative,X,fitness)
    for a,b in zip(ref,ref_auto):torch.testing.assert_close(a,b)
    p0, old_actions = p0.detach(), observed.detach()
    w = W.detach().clone().requires_grad_()
    b = bias.detach().clone()
    b[:,0] = 15.  # clipping must zero this coordinate's gradient
    b.requires_grad_()
    logits = (h_train*w[:,None]).sum(-1)+b[:,None]
    raw = logits.sigmoid()
    q = threshold(raw)
    derivative = raw*(1-raw)*((raw>.001)&(raw<.999))
    ranks = torch.linspace(-1,1,B,dtype=torch.double)
    costs = alignment_cost(h_train,q,derivative,X,p0,old_actions,ranks,1.3,ref)
    kl = p0*(p0/q).log()+(1-p0)*((1-p0)/(1-q)).log()
    score = (ranks[None,:,None]*torch.where(X==1,q,1-q)/old_actions-1.3*kl).mean(-1)
    for run in range(R):
        for i in range(B):
            grad = torch.autograd.grad(score[run,i],(w,b),retain_graph=True)
            expected = -sum((r*g).sum() for r,g in zip(ref,grad))
            torch.testing.assert_close(costs[run,i],expected)
