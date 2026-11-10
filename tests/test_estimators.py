import pytest
import torch
from environment import QUBO
from utils.diagnostics import search_space, exact_expected_reward, exact_marginal_log_prob, flat_gradient
from utils.estimators import RolloutBatch, ReinforceEstimator, PPOEstimator, graph_policy_loss, clipped_ppo_objective
from utils.structure_utils import StructuralLatentDistribution, enumerate_structures
from utils.olco_utils import DAGResidualPolicy
from main_olco import Config


@pytest.mark.parametrize('d', [2,3])
def test_joint_generator_and_graph_gradient_expectations(d):
    n = 3
    policy = DAGResidualPolicy(n,d,hidden=4,layers=1,embedding_dim=2,beta_init=.4).double()
    prior = StructuralLatentDistribution(n,'learned',.4).double()
    if d == 2:
        benchmark = QUBO.generated(n,7)
    else:
        from environment import NK
        benchmark = NK.generated(n,1,d,seed=7)
    exact = exact_expected_reward(policy,prior,benchmark)
    theta_reference = flat_gradient(exact,policy,retain_graph=True)
    phi_reference = flat_gradient(exact,prior)
    X, bank = search_space(n,d), enumerate_structures(prior)
    N,L = len(X),len(bank)
    probability = (policy.log_prob_matrix(X,bank)+prior.log_prob(bank)[None]).exp().detach()
    torch.testing.assert_close(probability.sum(), torch.tensor(1.,dtype=torch.float64))
    expanded = X.repeat_interleave(L,dim=0)
    structures = bank[torch.arange(L).repeat(N)]
    A = (N*L*probability*(benchmark.evaluate(X)[:,None]-.7)).reshape(-1)
    batch = RolloutBatch(expanded,structures,A)
    config = Config(policy_arch="shared-v1",n=n)
    observed_theta = -flat_gradient(ReinforceEstimator().estimate(policy,batch,config).loss,policy)
    observed_phi = -flat_gradient(graph_policy_loss(prior,structures,A,config),prior)
    torch.testing.assert_close(observed_theta,theta_reference,atol=1e-8,rtol=1e-6)
    torch.testing.assert_close(observed_phi,phi_reference,atol=1e-8,rtol=1e-6)


def test_regularizer_gradients_are_direct_not_detached_edge_counts():
    config = Config(policy_arch="shared-v1",n=3,beta_penalty=.7,graph_sparsity_coef=.4,graph_entropy_coef=.3)
    policy = DAGResidualPolicy(3,hidden=4,layers=1,embedding_dim=2)
    prior = StructuralLatentDistribution(3,'learned',.2)
    u = prior.sample(8)
    X = policy.sample(u)
    ReinforceEstimator().estimate(policy,RolloutBatch(X,u,torch.zeros(8)),config).loss.backward()
    torch.testing.assert_close(policy.beta_logits.grad,.7*policy.beta.detach()*(1-policy.beta.detach()))
    graph_policy_loss(prior,u,torch.zeros(8),config).backward()
    p = prior.graph_prior.probabilities.detach()
    expected = .5*p*(1-p)*(.4+.3*prior.graph_prior.edge_logits.detach())
    expected.fill_diagonal_(0)
    torch.testing.assert_close(prior.graph_prior.edge_logits.grad,expected)


@pytest.mark.parametrize('beta_mode', ['learned','fixed','zero'])
def test_neural_gradient_groups_and_advantage_detachment(beta_mode):
    policy = DAGResidualPolicy(4,hidden=5,layers=1,embedding_dim=3,beta_mode=beta_mode)
    u = StructuralLatentDistribution(4,edge_prob=.5).sample(12)
    X = policy.sample(u)
    advantages = torch.linspace(-1,2,12,requires_grad=True)
    ReinforceEstimator().estimate(policy,RolloutBatch(X,u,advantages),Config(policy_arch="shared-v1",n=4)).loss.backward()
    assert advantages.grad is None
    for name, group in policy.parameter_groups().items():
        gradients = [p.grad for p in group if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in gradients)
        total = sum(g.abs().sum().item() for g in gradients)
        if name == 'sparse' or (name == 'dense' and beta_mode != 'zero') or (name == 'beta' and beta_mode=='learned'):
            assert total > 0
        elif name == 'dense':
            assert total == 0


def test_ppo_positive_negative_clipping():
    current = torch.log(torch.tensor([[2.,.5],[2.,.5]]))
    surrogate, ratios = clipped_ppo_objective(current,torch.zeros_like(current),torch.tensor([1.,-1.]),.2)
    torch.testing.assert_close(surrogate,torch.tensor([[1.2,.5],[-2.,-.8]]))


def test_ppo_frozen_old_denominator_contexts_and_real_updates():
    import copy
    policy = DAGResidualPolicy(4,hidden=5,layers=1,embedding_dim=3)
    old = copy.deepcopy(policy).requires_grad_(False)
    u = StructuralLatentDistribution(4,edge_prob=.5).sample(8)
    X = old.sample(u)
    old_logs = old.action_log_probs(X,u).clone().requires_grad_(True)
    old_all = old.action_logits(X,u).log_softmax(-1).clone().requires_grad_(True)
    torch.testing.assert_close((policy.action_log_probs(X,u)-old_logs).exp(),torch.ones(8,4))
    immutable = old_logs.detach().clone()
    original_u = (u.permutation.clone(),u.adjacency.clone())
    initial = torch.cat([p.detach().flatten() for p in policy.parameters()])
    batch = RolloutBatch(X,u,torch.arange(8.).requires_grad_(True),old_logs,old_all)
    optimizer = torch.optim.Adam(policy.parameters(),lr=.01)
    for _ in range(3):
        loss = PPOEstimator().estimate(policy,batch,Config(policy_arch="shared-v1",n=4)).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert old_logs.grad is None and batch.advantages.grad is None
    assert old_all.grad is None
    torch.testing.assert_close(old_logs.detach(),immutable,rtol=0,atol=0)
    assert torch.equal(u.permutation,original_u[0]) and torch.equal(u.adjacency,original_u[1])
    assert not torch.equal(initial,torch.cat([p.detach().flatten() for p in policy.parameters()]))
    assert all(p.grad is None for p in old.parameters())


def test_exact_marginal_posterior_score_identity():
    policy = DAGResidualPolicy(2,hidden=3,layers=1,embedding_dim=2).double()
    prior = StructuralLatentDistribution(2,'learned',.4).double()
    X, u = search_space(2,2),enumerate_structures(prior)
    scores = policy.log_prob_matrix(X,u)+prior.log_prob(u)[None]
    weights = scores.detach().softmax(1)
    marginal = scores.logsumexp(1)
    left = flat_gradient(marginal.sum(),policy,retain_graph=True)
    right = flat_gradient((weights*scores).sum(),policy)
    torch.testing.assert_close(left,right)
