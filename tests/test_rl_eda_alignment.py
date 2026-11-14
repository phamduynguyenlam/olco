import pytest
import torch
from scripts.rl_eda_cost import reference_gradient, alignment_cost
from scripts.rl_eda_cost import upper_tail_scores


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


def test_upper_tail_uses_only_past_populations_per_run_and_floors_temperature():
    current = torch.tensor([[100., 101., 102.], [1100., 1101., 1102.]])
    past = [torch.tensor([[0., 1., 2.], [1000., 1001., 1002.]]),
            torch.tensor([[3., 4., 5.], [1003., 1004., 1005.]])]
    scores, info = upper_tail_scores(current, past, .8, 1.)
    assert info['tail_threshold'] == pytest.approx([4.,1004.])
    assert info['tail_temperature'] == pytest.approx([1.,1.])
    changed, other = upper_tail_scores(current*-10, past, .8, 1.)
    assert other['tail_threshold'] == info['tail_threshold']
    assert other['tail_temperature'] == info['tail_temperature']
    torch.testing.assert_close(scores[0],scores[1])
    equal, _ = upper_tail_scores(torch.ones(2,3), past)
    zero_ref = reference_gradient(torch.ones(2,3,4,2), torch.full((2,3,4),.5),
                                  torch.full((2,3,4),.25), torch.zeros(2,3,4), equal, stable_center=True)
    assert not zero_ref[0].any() and not zero_ref[1].any()
    warmup, warm = upper_tail_scores(current, [])
    assert warm['tail_warmup'] and warm['tail_threshold'] is None
    assert not (warmup-warmup.mean(1,keepdim=True)).any()


def test_tail_reference_equals_score_function_gradient():
    torch.manual_seed(7)
    X = torch.randint(2,(2,3,4)).double()
    hidden = torch.randn(2,3,4,2,dtype=torch.double)
    W = torch.randn(2,4,2,dtype=torch.double,requires_grad=True)
    bias = torch.randn(2,4,dtype=torch.double,requires_grad=True)
    q = ((hidden*W[:,None]).sum(-1)+bias[:,None]).sigmoid()
    scores, _ = upper_tail_scores(torch.tensor([[2.,5.,8.],[20.,50.,80.]]),
                                  [torch.tensor([[0.,2.,4.],[10.,20.,40.]])])
    centered = (scores-scores.mean(1,keepdim=True)).double()
    obj = (centered*torch.where(X==1,q,1-q).log().sum(-1)).sum()/3
    grad = torch.autograd.grad(obj,(W,bias))
    expected = reference_gradient(hidden,q,q*(1-q),X,scores,stable_center=True)
    for a,b in zip(grad,expected):torch.testing.assert_close(a,b)
