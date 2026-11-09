import itertools
import torch
import pytest
from latents import NoLatent
from policy import ConditionalAutoregressivePolicy
from latents import CategoricalLatent, FixedPermutationLatent
from latents import ContinuousLatent, RandomPermutationLatent


def test_no_latent_normalization_and_sampling():
    latent = NoLatent()
    policy = ConditionalAutoregressivePolicy(4, 2, latent, hidden=8, layers=1)
    X = torch.tensor(list(itertools.product(range(2), repeat=4)))
    probs = policy.log_prob(X, latent.sample(len(X), 'cpu')).exp()
    torch.testing.assert_close(probs.sum(), torch.tensor(1.0))
    samples = policy.sample(latent.sample(12000, 'cpu'))
    ids = (samples * torch.tensor([8, 4, 2, 1])).sum(1)
    observed = torch.bincount(ids, minlength=16) / len(ids)
    assert (observed - probs).abs().max() < .018


@pytest.mark.parametrize('d,n', [(2,4), (2,6), (2,8), (3,4)])
@pytest.mark.parametrize('kind', ['categorical', 'permutation'])
def test_conditional_normalization_and_mixture(d, n, kind):
    latent = CategoricalLatent(3) if kind == 'categorical' else FixedPermutationLatent(n, 3)
    policy = ConditionalAutoregressivePolicy(n, d, latent, hidden=8, layers=1).double()
    X = torch.tensor(list(itertools.product(range(d), repeat=n)))
    candidates = latent.enumerate()
    matrix = policy.log_prob_matrix(X, candidates)
    torch.testing.assert_close(matrix.exp().sum(0), torch.ones(3, dtype=torch.float64))
    mixture = (matrix + latent.log_prob(candidates).double()).logsumexp(1).exp()
    torch.testing.assert_close(mixture, matrix.exp().mean(1))
    for j,u in enumerate(candidates):
        torch.testing.assert_close(matrix[:,j], policy.log_prob(X, u.expand(len(X), *u.shape)))


def test_permutation_teacher_forcing_and_visibility():
    latent = FixedPermutationLatent(4, 3)
    policy = ConditionalAutoregressivePolicy(4, 3, latent, hidden=8, layers=1)
    U = latent.sample(20, 'cpu')
    X = policy.sample(U)
    manual = torch.zeros(len(X))
    visible = torch.zeros_like(X, dtype=torch.float32)
    rows = torch.arange(len(X))
    for step in range(4):
        variable = U[:,step]
        logits = policy.next_logits(X, visible, variable, U)
        altered = torch.where(visible.bool(), X, (X+1)%3)
        torch.testing.assert_close(logits, policy.next_logits(altered, visible, variable, U))
        manual = manual + logits.log_softmax(-1)[rows, X[rows,variable]]
        visible = visible.scatter(1, variable[:,None], 1)
    torch.testing.assert_close(policy.log_prob(X,U), manual)


@pytest.mark.parametrize('latent',[CategoricalLatent(3),FixedPermutationLatent(4,3),ContinuousLatent(2),RandomPermutationLatent(4)])
@pytest.mark.parametrize('d',[2,3])
def test_conditional_sampling_frequency(latent,d):
    policy = ConditionalAutoregressivePolicy(4,d,latent,hidden=8,layers=1)
    u = latent.sample(1,'cpu')
    X = torch.tensor(list(itertools.product(range(d),repeat=4)))
    prob = policy.log_prob(X,u.expand(len(X),*u.shape[1:])).exp().detach()
    torch.testing.assert_close(prob.sum(),torch.tensor(1.))
    samples = policy.sample(u.expand(10000,*u.shape[1:]))
    powers = d**torch.arange(3,-1,-1)
    ids = (samples*powers).sum(1)
    frequencies = torch.bincount(ids,minlength=d**4)/len(ids)
    assert (frequencies-prob).abs().max() < .02
