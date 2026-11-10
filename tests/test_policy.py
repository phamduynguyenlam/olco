import pytest
import torch
from utils.diagnostics import search_space
from utils.structure_utils import StructuralLatentDistribution, Structures
from utils.olco_utils import DAGResidualPolicy


@pytest.mark.parametrize('mode', ['hybrid', 'sparse-only', 'dense-only'])
@pytest.mark.parametrize('n,d', [(4,2), (6,2), (8,2), (4,3)])
def test_normalized_conditional_policy(mode, n, d):
    prior = StructuralLatentDistribution(n, edge_prob=.4)
    policy = DAGResidualPolicy(n, d, hidden=5, layers=1, embedding_dim=3, policy_mode=mode).double()
    X, bank = search_space(n, d), prior.sample(3)
    matrix = policy.log_prob_matrix(X, bank, chunk_size=37)
    torch.testing.assert_close(matrix.exp().sum(0), torch.ones(3, dtype=torch.float64))
    for k in range(3):
        indices = torch.full((len(X),), k)
        torch.testing.assert_close(matrix[:, k], policy.log_prob(X, bank[indices]))


@pytest.mark.parametrize('d', [2,3])
def test_rollout_teacher_forcing_and_sampling_frequencies(d):
    prior = StructuralLatentDistribution(4, edge_prob=.5)
    policy = DAGResidualPolicy(4, d, hidden=5, layers=1, embedding_dim=3)
    u = prior.sample(24)
    X, old_actions = policy.sample(u, return_action_log_probs=True)
    assert X.shape == (24,4) and X.min() >= 0 and X.max() < d
    torch.testing.assert_close(old_actions, policy.action_log_probs(X, u), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(old_actions.sum(1), policy.log_prob(X, u))
    bank = prior.sample(1)
    samples = policy.sample(bank[torch.zeros(10000, dtype=torch.long)])
    all_X = search_space(4, d)
    probabilities = policy.log_prob(all_X, bank[torch.zeros(len(all_X), dtype=torch.long)]).exp().detach()
    identifiers = (samples * d**torch.arange(3,-1,-1)).sum(1)
    observed = torch.bincount(identifiers, minlength=d**4) / len(samples)
    assert (observed-probabilities).abs().max() < .02


def test_sparse_nonparent_and_dense_future_visibility():
    policy = DAGResidualPolicy(4, 3, hidden=7, layers=1, embedding_dim=3)
    X = torch.tensor([[0,1,2,0], [2,0,1,2]])
    parents = torch.tensor([[True,False,False,False]]).expand(2,-1)
    prefix = torch.tensor([[True,True,False,False]]).expand(2,-1)
    variable = torch.tensor([2,2])
    altered_nonparents = torch.where(parents, X, (X+1)%3)
    torch.testing.assert_close(policy.sparse(X, parents, variable), policy.sparse(altered_nonparents, parents, variable))
    altered_future = torch.where(prefix, X, (X+1)%3)
    torch.testing.assert_close(policy.dense(X, prefix, variable), policy.dense(altered_future, prefix, variable))
    # Zero is an observed category, not an absent feature.
    assert not torch.equal(policy.sparse(X, parents, variable), policy.sparse(X, torch.zeros_like(parents), variable))
    # Bound every dense logit independently.
    assert policy.dense(X, prefix, variable).abs().max() <= 2


@pytest.mark.parametrize('beta_mode', ['zero', 'fixed', 'learned'])
def test_beta_ablation_and_disjoint_parameter_groups(beta_mode):
    policy = DAGResidualPolicy(4, hidden=5, layers=1, embedding_dim=3, beta_mode=beta_mode)
    u = StructuralLatentDistribution(4).sample(8)
    X = policy.sample(u)
    logits = policy.action_logits(X,u)
    if beta_mode == 'zero':
        ranks = u.permutation.argsort(1)
        prefix = ranks[:,None,:] < torch.arange(4)[None,:,None]
        parents = u.adjacency.transpose(1,2).gather(1,u.permutation[:,:,None].expand(-1,4,4))
        torch.testing.assert_close(logits, policy.sparse(X,parents,u.permutation))
    assert (policy.beta_logits is not None) == (beta_mode == 'learned')
    groups = policy.parameter_groups()
    ids = [id(p) for group in groups.values() for p in group]
    assert len(ids) == len(set(ids))
    assert policy.parameter_count() == sum(p.numel() for p in policy.parameters())
    if beta_mode == 'learned':
        torch.testing.assert_close(policy.beta, torch.full((4,),.1))


def test_branch_ablation_removes_unused_parameters():
    dense = DAGResidualPolicy(4, policy_mode='dense-only')
    sparse = DAGResidualPolicy(4, policy_mode='sparse-only')
    assert dense.sparse is None and not dense.parameter_groups()['beta']
    assert sparse.dense is None and not sparse.parameter_groups()['beta']


def test_teacher_forcing_rejects_invalid_structures_before_gather():
    policy = DAGResidualPolicy(4)
    invalid = Structures(torch.full((2,4),4,dtype=torch.long),torch.zeros(2,4,4,dtype=torch.bool))
    with pytest.raises(ValueError,match='permutation'):
        policy.action_log_probs(torch.zeros(2,4,dtype=torch.long),invalid)
