import itertools

import torch

from utils.continuous_policy import ContinuousARPolicy


def test_rollout_teacher_forcing_normalization_prefix_and_latent_gradients():
    torch.manual_seed(12)
    p = ContinuousARPolicy(4,3,hidden=5,layers=1,embedding_dim=2).double()
    U = torch.randn(7,3,dtype=torch.double)
    X,logged = p.sample(U,return_action_log_probs=True)
    all_log = p.action_logits(X,U).log_softmax(-1)
    observed = all_log.gather(-1,X.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(observed,logged,atol=1e-12,rtol=1e-12)
    assert p.latent_weight.norm()>0
    for j in range(4):
        changed = X.clone(); changed[:,j:] = 1-changed[:,j:]
        torch.testing.assert_close(p.action_logits(changed,U)[:,j],p.action_logits(X,U)[:,j])
    space = torch.tensor(list(itertools.product([0,1],repeat=4)))
    for latent in U[:2]:
        torch.testing.assert_close(p.log_prob(space,latent.expand(len(space),-1)).exp().sum(),
                                   torch.ones((),dtype=torch.double))
    observed.sum().backward()
    assert p.latent_weight.grad.norm()>0
    assert all(param.grad is not None for param in p.backbone.parameters())


def test_uniform_mixture_matches_binary_policy_probabilities():
    raw = ContinuousARPolicy(3,2,hidden=4,layers=1).double()
    mixed = ContinuousARPolicy(3,2,hidden=4,layers=1,uniform_mix=.005).double()
    mixed.load_state_dict(raw.state_dict())
    X = torch.tensor([[0,1,0],[1,0,1]])
    U = torch.randn(2,2,dtype=torch.double)
    base = raw.action_logits(X,U).softmax(-1)
    torch.testing.assert_close(mixed.action_logits(X,U).softmax(-1),.995*base+.005/2)
