import pytest
import torch
from benchmarks import QUBO
from run import Config
from diagnostics import search_space, flat_gradient, reference_gradient
from estimators import Batch, JointPGEstimator, ExactMarginalPGEstimator, exact_marginal
from estimators import MCMarginalPGEstimator, CrossLatentISEstimator
from latents import CategoricalLatent, FixedPermutationLatent
from latents import ContinuousLatent, RandomPermutationLatent
from policy import ConditionalAutoregressivePolicy


@pytest.mark.parametrize('kind', ['categorical','permutation'])
def test_exhaustive_gradient_expectations_and_posterior_identity(kind):
    latent = CategoricalLatent(3) if kind == 'categorical' else FixedPermutationLatent(4,3)
    policy = ConditionalAutoregressivePolicy(4,2,latent,hidden=5,layers=1).double()
    benchmark = QUBO.generated(4,7)
    X, U = search_space(4,2), latent.enumerate()
    logp, scores = exact_marginal(policy,X,latent)
    weights = scores.detach().softmax(1)
    left = flat_gradient(logp.sum(),policy)
    matrix = policy.log_prob_matrix(X,U)
    right = flat_gradient((weights*matrix).sum(),policy)
    torch.testing.assert_close(left,right)
    reference = reference_gradient(policy,benchmark,latent)
    matrix = policy.log_prob_matrix(X,U)
    joint_prob = (matrix + latent.log_prob(U)[None]).exp().detach()
    marginal_prob = joint_prob.sum(1)
    rewards = benchmark.evaluate(X)
    # Exhaustively integrate the actual estimator losses over behavior samples.
    joint_batch = Batch(X[:,None].expand(-1,len(U),-1).reshape(-1,4), U.repeat(len(X),1).flatten() if U.ndim==1 else U.repeat(len(X),1),
                        (len(X)*len(U)*joint_prob*(rewards[:,None]-0.7)).flatten())
    result = JointPGEstimator().estimate(policy,joint_batch,latent,Config())
    joint = -flat_gradient(result.loss,policy)
    batch = Batch(X, U[0].expand(len(X),*U.shape[1:]), len(X)*marginal_prob*(rewards-0.7))
    result = ExactMarginalPGEstimator().estimate(policy,batch,latent,Config())
    marginal = -flat_gradient(result.loss,policy)
    torch.testing.assert_close(joint,reference,atol=2e-7,rtol=2e-6)
    torch.testing.assert_close(marginal,reference,atol=2e-7,rtol=2e-6)


@pytest.mark.parametrize('kind', ['categorical','permutation'])
def test_rao_blackwell_covariance_exact(kind):
    latent = CategoricalLatent(3) if kind=='categorical' else FixedPermutationLatent(4,3)
    policy = ConditionalAutoregressivePolicy(4,2,latent,hidden=3,layers=1).double()
    X, U = search_space(4,2), latent.enumerate()
    rewards = QUBO.generated(4,5).evaluate(X)
    matrix = policy.log_prob_matrix(X,U)
    probability = (matrix + latent.log_prob(U)[None]).exp().detach()
    scores = torch.stack([flat_gradient(matrix[i,k],policy,retain_graph=True) for i in range(len(X)) for k in range(len(U))]).reshape(len(X),len(U),-1)
    joint = scores * rewards[:,None,None]
    posterior = probability / probability.sum(1,keepdim=True)
    marginal = (posterior[:,:,None]*joint).sum(1)
    mean = (probability[:,:,None]*joint).sum((0,1))
    jc = joint-mean
    mc = marginal-mean
    covariance_joint = torch.einsum('ik,ikp,ikq->pq',probability,jc,jc)
    covariance_marg = torch.einsum('i,ip,iq->pq',probability.sum(1),mc,mc)
    residual = joint-marginal[:,None]
    expected_difference = torch.einsum('ik,ikp,ikq->pq',probability,residual,residual)
    torch.testing.assert_close(covariance_joint-covariance_marg,expected_difference,atol=1e-9,rtol=1e-7)
    assert torch.linalg.eigvalsh(covariance_joint-covariance_marg).min() > -1e-9


def test_mc_convergence_to_exact_gradient():
    latent = CategoricalLatent(3)
    policy = ConditionalAutoregressivePolicy(4,2,latent,hidden=5,layers=1).double()
    X = search_space(4,2)
    rewards = QUBO.generated(4,7).evaluate(X)
    batch = Batch(X,latent.sample(len(X),'cpu'),rewards)
    exact_result = ExactMarginalPGEstimator().estimate(policy,batch,latent,Config())
    exact_gradient = flat_gradient(exact_result.loss,policy)
    errors = []
    for L in (1,512):
        config = Config(mc_latents=L)
        gradients = []
        for _ in range(16):
            result = MCMarginalPGEstimator().estimate(policy,batch,latent,config)
            gradients.append(flat_gradient(result.loss,policy))
        errors.append(torch.stack(gradients).sub(exact_gradient).square().sum(1).mean())
    assert errors[1] < errors[0]/20


def test_full_solution_off_policy_gradient_and_detachment():
    import copy
    latent = CategoricalLatent(3)
    policy = ConditionalAutoregressivePolicy(4,2,latent,hidden=5,layers=1).double()
    old = copy.deepcopy(policy)
    X = search_space(4,2)
    old_logp = exact_marginal(old,X,latent)[0]
    with torch.no_grad():
        for p in policy.parameters():
            p.add_(torch.randn_like(p)*.15)
    rewards = QUBO.generated(4,7).evaluate(X).requires_grad_(True)
    # Enumeration integrates expectation under the OLD marginal.
    advantages = len(X)*old_logp.detach().exp()*(rewards-1.1)
    batch = Batch(X,latent.sample(len(X),'cpu'),advantages,old_logp)
    result = CrossLatentISEstimator().estimate(policy,batch,latent,Config())
    gradient = -flat_gradient(result.loss,policy)
    torch.testing.assert_close(gradient,reference_gradient(policy,QUBO.generated(4,7),latent),atol=2e-7,rtol=2e-6)
    result = CrossLatentISEstimator().estimate(policy,batch,latent,Config(importance_clip=.8))
    result.loss.backward()
    assert rewards.grad is None
    assert all(p.grad is None for p in old.parameters())
    assert result.diagnostics['clipping_biased']
    assert result.diagnostics['importance_clip_fraction'] > 0


@pytest.mark.parametrize('latent', [ContinuousLatent(2),RandomPermutationLatent(4)])
@pytest.mark.parametrize('L', [1,5])
def test_nonfinite_cross_is_exact_proposal_and_independent_target(monkeypatch,latent,L):
    import copy
    import math
    policy = ConditionalAutoregressivePolicy(4,2,latent,hidden=5,layers=1).double()
    old = copy.deepcopy(policy)
    X = search_space(4,2)
    bank = latent.sample(3,'cpu')
    targets = latent.sample(L,'cpu')
    old_logp = old.log_prob_matrix(X,bank).logsumexp(1)-math.log(len(bank))
    with torch.no_grad():
        for p in policy.parameters():
            p.add_(torch.randn_like(p)*.2)
    rewards = QUBO.generated(4,7).evaluate(X)
    monkeypatch.setattr(latent,'sample',lambda size,device: targets.to(device))
    batch = Batch(X,bank[0].expand(len(X),*bank.shape[1:]),len(X)*old_logp.detach().exp()*(rewards-.7),old_logp)
    result = CrossLatentISEstimator().estimate(policy,batch,latent,Config(mc_latents=L))
    observed = -flat_gradient(result.loss,policy)
    target_prob = policy.log_prob_matrix(X,targets).exp().mean(1)
    expected = flat_gradient((target_prob*rewards).sum(),policy)
    torch.testing.assert_close(observed,expected,atol=2e-7,rtol=2e-6)


@pytest.mark.parametrize('n', [6,8])
def test_reference_gradients_larger_tiny_spaces(n):
    latent = FixedPermutationLatent(n,3)
    policy = ConditionalAutoregressivePolicy(n,2,latent,hidden=5,layers=1).double()
    benchmark = QUBO.generated(n,11)
    X = search_space(n,2)
    matrix = policy.log_prob_matrix(X,latent.enumerate())
    probabilities = matrix.exp().detach()/3
    reward = benchmark.evaluate(X)
    joint = flat_gradient((probabilities*reward[:,None]*matrix).sum(),policy)
    logp,_ = exact_marginal(policy,X,latent)
    marginal = flat_gradient((probabilities.sum(1)*reward*logp).sum(),policy)
    reference = reference_gradient(policy,benchmark,latent)
    torch.testing.assert_close(joint,reference,atol=2e-7,rtol=2e-6)
    torch.testing.assert_close(marginal,reference,atol=2e-7,rtol=2e-6)
