import hashlib
import numpy as np
import pytest
import torch
from environment import QUBO
from utils.diagnostics import (search_space, exact_marginal_log_prob, mc_marginal_log_prob, population_hamming,
                         structural_diagnostics, diagnose_checkpoint)
from utils.structure_utils import StructuralLatentDistribution
from utils.olco_utils import DAGResidualPolicy
from environment.runner import train
from main_olco import Config


def test_exact_and_mc_densities():
    policy=DAGResidualPolicy(2,hidden=4,layers=1,embedding_dim=2)
    prior=StructuralLatentDistribution(2,edge_prob=.5)
    X=search_space(2,2)
    exact=exact_marginal_log_prob(policy,X,prior).detach()
    low_errors,high_errors=[],[]
    for _ in range(12):
        low_errors.append((mc_marginal_log_prob(policy,X,prior,1)-exact).square().mean())
        high_errors.append((mc_marginal_log_prob(policy,X,prior,256)-exact).square().mean())
    assert torch.stack(high_errors).mean()<torch.stack(low_errors).mean()/10
    assert not mc_marginal_log_prob(policy,X,prior,4).requires_grad


def test_population_hamming_and_likelihood_reuse_no_oracle(monkeypatch):
    X=torch.tensor([[0,0],[1,1]])
    assert population_hamming(X,2)==1
    assert population_hamming(X[:1],2)==0
    policy=DAGResidualPolicy(2,hidden=4,layers=1,embedding_dim=2)
    prior=StructuralLatentDistribution(2)
    u=prior.sample(2)
    monkeypatch.setattr(QUBO,'evaluate',lambda *a: pytest.fail('Diagnostics queried objective'))
    rng=torch.get_rng_state().clone()
    result=structural_diagnostics(policy,prior,X,4)
    assert torch.equal(rng,torch.get_rng_state())
    assert result['diagnostic_objective_evaluations']==0


def test_frozen_structural_checkpoint_diagnostics(tmp_path,monkeypatch):
    train(Config(n=4,hidden=5,layers=1,embedding_dim=3,graph_mode='learned',budget=7,batch_size=4,
        ppo_epochs=2,device='cpu',out=str(tmp_path/'train')))
    checkpoint=tmp_path/'train'/'checkpoint.pt'
    original=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    monkeypatch.setattr(QUBO,'evaluate',lambda *a: pytest.fail('Diagnostic objective call'))
    monkeypatch.setattr(torch.optim.Adam,'step',lambda *a,**k: pytest.fail('Diagnostic optimizer step'))
    result=diagnose_checkpoint(Config(mode='diagnose-structure',checkpoint=str(checkpoint),diag_structures=3,
        diag_samples=5,device='cpu',out=str(tmp_path/'diag')))
    assert result['policy_unchanged'] and result['graph_prior_unchanged']
    assert result['sampled_solutions']==15 and result['diagnostic_objective_evaluations']==0
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==original
    data=np.load(tmp_path/'diag'/'structure_samples.npz')
    assert data['adjacency'].shape==(3,4,4) and data['solutions'].shape==(3,5,4)
