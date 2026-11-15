from types import SimpleNamespace
import numpy as np
import pytest
import torch

from scripts.rl_eda_pairing import entropy_transport, decompose_coupling, PopulationPairing
from scripts.rl_eda_cost import reference_gradient, entropy_fitness_column, alignment_cost


def test_constrained_lp_requires_fractional_mixture_and_reconstructs_it():
    A = np.array([[0.,2.],[2.,0.]])
    E = np.array([[2.,0.],[0.,2.]])
    plan, info = entropy_transport(A,E)
    np.testing.assert_allclose(plan,np.full((2,2),.25),atol=1e-9)
    assert info['lp_fitness_expected'] == pytest.approx(A.mean())
    assert info['lp_entropy_expected'] == pytest.approx(1.)
    assert info['lp_dual_lambda'] == pytest.approx(1.)
    weights, permutations, error = decompose_coupling(plan)
    reconstruction = np.zeros((2,2))
    sampled_scores = []
    for w,p in zip(weights,permutations):
        assert sorted(p)==[0,1]
        reconstruction[np.arange(2),p] += w/2
        sampled_scores.append(A[np.arange(2),p].mean())
    np.testing.assert_allclose(reconstruction,plan,atol=1e-9)
    assert weights@np.asarray(sampled_scores) == pytest.approx(A.mean())
    assert min(sampled_scores) < A.mean()  # only expected constraint, no hard guarantee
    assert error < 1e-9


@pytest.mark.parametrize('scale',[1.,1e-12,1e12])
def test_lp_rescaling_does_not_change_feasible_optimum(scale):
    plan, _ = entropy_transport(scale*np.array([[0.,2.],[2.,0.]]),
                                np.array([[2.,0.],[0.,2.]])/scale)
    np.testing.assert_allclose(plan,np.full((2,2),.25),atol=1e-9)


@pytest.mark.parametrize('n',[1,3,10])
def test_lp_degenerate_scores_and_birkhoff_marginals(n):
    plan, info = entropy_transport(np.zeros((n,n)),np.zeros((n,n)))
    weights, permutations, error = decompose_coupling(plan)
    assert info['lp_fitness_slack']==0
    assert weights.sum()==pytest.approx(1.)
    assert all(sorted(p)==list(range(n)) for p in permutations)
    assert error < 1e-7
    # Dense fractional plan exercises substantially more than a single vertex.
    plan = np.random.default_rng(4).dirichlet(np.ones(15))
    perms = [np.random.default_rng(k).permutation(n) for k in range(15)]
    coupling = np.zeros((n,n))
    for w,p in zip(plan,perms):
        coupling[np.arange(n),p] += w/n
    weights, permutations, error = decompose_coupling(coupling)
    assert error < 1e-7


def test_entropy_reference_exact_expectation_and_shared_column_forward(monkeypatch):
    from scripts import rl_eda_cost as module
    p = torch.tensor(.7,dtype=torch.double,requires_grad=True)
    entropy = -p*p.log()-(1-p)*(1-p).log()
    exact, = torch.autograd.grad(entropy,p)
    estimated_logit = 0.
    for x in [0.,1.]:
        X = torch.tensor([[[x]]],dtype=torch.double)
        q = p.detach().expand_as(X)
        observed = torch.where(X==1,q,1-q)
        signal = -observed.log().mean(-1)
        _, bias = reference_gradient(torch.ones(1,1,1,1),q,q*(1-q),X,signal,center=False)
        estimated_logit += observed.item()*bias.item()
    assert estimated_logit == pytest.approx((exact*p*(1-p)).item())
    calls = []
    X = torch.tensor([[[0.,1.],[1.,0.]]])
    q = torch.full_like(X,.6)
    hidden = torch.ones(1,2,2,3)
    def forward(*args):
        calls.append(1)
        return q,hidden,q*(1-q)
    monkeypatch.setattr(module,'output_forward',forward)
    ref = (torch.ones(1,2,3),torch.ones(1,2))
    ctx = {'old_probs': q,'old_actions':torch.where(X==1,q,1-q),
           'reference': ref,'entropy_reference': tuple(2*r for r in ref)}
    strategy = SimpleNamespace(weights=torch.tensor([-1.,1.]),beta=1.)
    A,E = entropy_fitness_column(None,X,None,strategy,ctx)
    expected = -alignment_cost(hidden,q,q*(1-q),X,ctx['old_probs'],ctx['old_actions'],strategy.weights,1.,ref)
    torch.testing.assert_close(A,expected)
    torch.testing.assert_close(E,2*expected)
    assert len(calls)==1


def test_entropy_lp_independent_runs_private_sampling_and_common_bank(monkeypatch):
    from scripts import rl_eda_pairing as module
    from test_rl_eda_pairing import strategy
    A = torch.tensor([[[0.,2.],[2.,0.]],[[2.,0.],[0.,2.]]])
    E = 2-A
    X = torch.tensor([[[0.,1.,0.],[1.,0.,1.]],[[1.,1.,0.],[0.,1.,1.]]])
    counter = [0]
    def score(*args):
        col = counter[0]%2
        counter[0] += 1
        return A[:,:,col],E[:,:,col]
    monkeypatch.setattr(module,'entropy_fitness_column',score)
    rng = torch.get_rng_state().clone()
    a = PopulationPairing('entropy-lp',seed=3)
    b = PopulationPairing('entropy-lp',seed=3)
    mask_a, info = a.match(strategy(),X)
    mask_b, other = b.match(strategy(),X)
    _, random_info = PopulationPairing('random-bank',seed=3).match(strategy(),X)
    assert torch.equal(mask_a,mask_b)
    assert info['pairing_bank_sha256']==random_info['pairing_bank_sha256']
    assert info['pairing_columns']==other['pairing_columns']
    assert torch.equal(rng,torch.get_rng_state())
    assert len(info['entropy_lp_per_run'])==2
    for record in info['entropy_lp_per_run']:
        assert record['lp_fitness_expected'] >= record['lp_fitness_baseline']-1e-9
        assert record['lp_reconstruction_error'] < 1e-7


def test_entropy_population_reference_uses_generation_surprisal_without_center(monkeypatch):
    from scripts import rl_eda_pairing as module
    from test_rl_eda_pairing import strategy
    X = torch.tensor([[[0.,1.],[1.,0.]]])
    q = torch.full_like(X,.7)
    hidden = torch.ones(1,2,2,3)
    monkeypatch.setattr(module,'output_forward',lambda *args: (q,hidden,q*(1-q)))
    pairing = PopulationPairing('entropy-lp')
    pairing.begin_population(strategy(),X,torch.tensor([[0.,3.]]),None,q,q)
    signal = -torch.where(X==1,q,1-q).log().mean(-1)
    ref = reference_gradient(hidden,q,q*(1-q),X,signal,center=False)
    for a,b in zip(ref,pairing.context['entropy_reference']):
        torch.testing.assert_close(a,b)
    assert not pairing.tail_history
    with pytest.raises(ValueError):
        PopulationPairing('hungarian',cost='entropy-fitness')
