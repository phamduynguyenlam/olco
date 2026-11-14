import pytest
import torch
from scripts.rl_eda_cost import reference_gradient, alignment_cost
from scripts.rl_eda_cost import upper_tail_scores, expected_improvement_scores, best_of_two_scores


def threshold(p):
    return -torch.nn.functional.threshold(-torch.nn.functional.threshold(p, .001, .001), -.999, -.999)


@pytest.mark.parametrize('center_reference', [True, False])
def test_output_alignment_matches_autograd_with_ratio_kl_signed_ranks_and_clamps(center_reference):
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
    if not center_reference:
        fitness = best_of_two_scores(fitness)
    centered = fitness-fitness.mean(1,keepdim=True) if center_reference else fitness
    objective = (centered*observed.log().sum(-1)).sum()/B
    ref_auto = torch.autograd.grad(objective,(W,bias))
    derivative = raw*(1-raw)*((raw>.001)&(raw<.999))
    ref = reference_gradient(h_gen,p0,derivative,X,fitness,center=center_reference)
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


@pytest.mark.parametrize('score_function', [upper_tail_scores, expected_improvement_scores])
def test_tail_reference_equals_score_function_gradient(score_function):
    torch.manual_seed(7)
    X = torch.randint(2,(2,3,4)).double()
    hidden = torch.randn(2,3,4,2,dtype=torch.double)
    W = torch.randn(2,4,2,dtype=torch.double,requires_grad=True)
    bias = torch.randn(2,4,dtype=torch.double,requires_grad=True)
    q = ((hidden*W[:,None]).sum(-1)+bias[:,None]).sigmoid()
    scores, _ = score_function(torch.tensor([[2.,5.,8.],[20.,50.,80.]]),
                                  [torch.tensor([[0.,2.,4.],[10.,20.,40.]])])
    centered = (scores-scores.mean(1,keepdim=True)).double()
    obj = (centered*torch.where(X==1,q,1-q).log().sum(-1)).sum()/3
    grad = torch.autograd.grad(obj,(W,bias))
    expected = reference_gradient(hidden,q,q*(1-q),X,scores,stable_center=True)
    for a,b in zip(grad,expected):torch.testing.assert_close(a,b)


def test_expected_improvement_prior_threshold_magnitude_zero_and_warmup():
    past = [torch.tensor([[944.,944.,944.], [1044.,1044.,1044.]])]
    fitness = torch.tensor([[943.,948.,952.], [1043.,1048.,1052.]])
    scores, info = expected_improvement_scores(fitness, past)
    torch.testing.assert_close(scores, torch.tensor([[0.,4.,8.],[0.,4.,8.]]))
    assert info['tail_threshold'] == [944.,1044.]
    assert info['ei_all_zero'] == [False,False]
    assert info['ei_score_mean'] == [4.,4.]
    zero, other = expected_improvement_scores(fitness-100, past)
    assert other['tail_threshold'] == info['tail_threshold']
    assert other['ei_all_zero'] == [True,True]
    assert not zero.any()
    warm, other = expected_improvement_scores(fitness, [])
    assert not warm.any() and other['tail_warmup'] and other['tail_threshold'] is None
    equal, _ = expected_improvement_scores(torch.full((2,3),1100.), past)
    ref = reference_gradient(torch.ones(2,3,4,2), torch.full((2,3,4),.5),
                             torch.full((2,3,4),.25), torch.zeros(2,3,4), equal, stable_center=True)
    assert not ref[0].any() and not ref[1].any()


def test_best_of_two_scores_margins_equivariance_ties_and_singleton():
    fitness = torch.tensor([[930.,940.,946.,948.], [1930.,1940.,1946.,1948.]])
    scores = best_of_two_scores(fitness)
    expected = torch.tensor([[0.,10/3,22/3,28/3]]).expand(2,-1)
    torch.testing.assert_close(scores,expected)
    permutation = torch.tensor([2,0,3,1])
    torch.testing.assert_close(best_of_two_scores(fitness[:,permutation]), scores[:,permutation])
    assert not best_of_two_scores(torch.ones(2,4)).any()
    assert not best_of_two_scores(torch.tensor([[7.],[8.]])).any()
    torch.testing.assert_close(best_of_two_scores(torch.tensor([[1.,3.,3.]])), torch.tensor([[0.,1.,1.]]))


def test_best_of_two_reference_expectation_is_half_exact_best_of_two_gradient():
    # Enumerate every ordered pair of Bernoulli outcomes: no Monte Carlo error.
    logit = torch.tensor(.4,dtype=torch.double,requires_grad=True)
    p = logit.sigmoid()
    objective = 3*(1-(1-p)**2)  # rewards 0,3; best of two is 3 if either succeeds
    exact, = torch.autograd.grad(objective,logit)
    expectation = torch.zeros_like(p)
    for x in (0.,1.):
        for y in (0.,1.):
            X = torch.tensor([[[x],[y]]],dtype=torch.double)
            signal = best_of_two_scores(3*X.squeeze(-1))
            q = p.detach().expand_as(X)
            _, ref_bias = reference_gradient(torch.ones(1,2,1,1,dtype=torch.double), q,
                                             q*(1-q),X,signal,center=False)
            pair_probability = (p if x else 1-p)*(p if y else 1-p)
            expectation += pair_probability.detach()*ref_bias.squeeze()
    torch.testing.assert_close(2*expectation,exact)
