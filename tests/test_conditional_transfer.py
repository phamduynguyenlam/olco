"""Replay CT-NLL weight, lifecycle and regularization invariants."""
import csv

import pytest
import torch

from conditional_transfer.strategy import ConditionalOLCO
from conditional_transfer.teacher import ConditionalTransferContext, elite_utility
from environment.runner import train
from main_olco import Config
from utils.loss import fresh_prefix_kl, sampled_endpoint_nll


def test_tied_rank_prior_and_strict_raw_fitness():
    fitness = torch.tensor([1.,3.,3.,5.],dtype=torch.double)
    torch.testing.assert_close(elite_utility(fitness,'rank'),torch.tensor([-1.,0.,0.,1.],dtype=torch.double))
    elites = [dict(solution=x,fitness=f) for x,f in zip(torch.tensor([[0,0],[0,1],[1,0],[1,1]]),fitness,strict=True)]
    config = Config(n=2,transfer_delta=2,transfer_samples=7)
    diagnostics = {}
    context = ConditionalTransferContext.prepare(torch.tensor([1.,3.]),torch.empty(2,0),elites,config,
                                                  torch.Generator().manual_seed(1),diagnostics)
    assert context.anchor_rows.tolist()==[0]
    assert context.columns.tolist()==[[3]*7]
    assert ConditionalTransferContext.prepare(torch.tensor([5.]),torch.empty(1,0),elites,config,
                                              torch.Generator(),{}) is None
    assert ConditionalTransferContext.prepare(torch.tensor([0.]),torch.empty(1,0),(),config,
                                              torch.Generator(),{}) is None


def test_replay_samples_once_and_adds_fresh_after_update(monkeypatch):
    config = Config(n=3,hidden=4,ppo_epochs=3,replay_coef=1,latent_dim=2)
    strategy = ConditionalOLCO(config,2,'cpu')
    prior = torch.tensor([[0,0,0]])
    strategy.replay_buffer.add(prior,torch.tensor([100.]),torch.zeros(1,2),0)
    X = strategy.sample_solutions(2)
    original = ConditionalTransferContext.loss
    seen = []

    def record(panel, policy):
        assert len(strategy.replay_buffer)==1
        seen.append(panel.columns)
        return original(panel,policy)

    monkeypatch.setattr(ConditionalTransferContext,'loss',record)
    metrics = strategy.updateDistribution(X,torch.tensor([1.,2.]))
    assert metrics['teacher_status']=='active'
    assert len(seen)==config.ppo_epochs+2 and all(item is seen[0] for item in seen)
    assert len(strategy.replay_buffer)>1


def test_prefix_kl_and_endpoint_reductions_detach_old():
    old = torch.tensor([[[.3,.7],[.8,.2]]],dtype=torch.double).log().requires_grad_()
    live = torch.tensor([[[.5,.5],[.7,.3]]],dtype=torch.double).log().requires_grad_()
    kl = fresh_prefix_kl(live,old)
    expected = (old.detach().exp()*(old.detach()-live)).sum()
    torch.testing.assert_close(kl,expected)
    torch.testing.assert_close(fresh_prefix_kl(live,old,sum_variables=False),kl/2)
    assert torch.autograd.grad(kl,old,allow_unused=True,retain_graph=True)==(None,)
    trace = torch.tensor([-4.,-9.,-9.],dtype=torch.double)
    torch.testing.assert_close(sampled_endpoint_nll(trace,dimension=2),-trace.mean()/2)
    torch.testing.assert_close(sampled_endpoint_nll(trace[:1],endpoint_count=3)+
                               sampled_endpoint_nll(trace[1:],endpoint_count=3),-trace.mean())


def test_zero_fresh_actor_keeps_kl(tmp_path):
    cfg = Config(n=5,budget=12,batch_size=4,hidden=5,ppo_epochs=4,fresh_ppo_coef=0,
                 ppo_kl_coef=2,out=str(tmp_path/'run'),device='cpu')
    train(cfg)
    with (tmp_path/'run'/'metrics.csv').open() as f:
        rows = list(csv.DictReader(f))
    active = [x for x in rows if x['replay_enabled']=='True']
    assert active and all(float(x['fresh_actor_weighted'])==0 for x in active)
    assert any(float(x['kl_penalty'])>0 for x in active)
    for x in active:
        assert float(x['policy_loss'])==pytest.approx(float(x['kl_penalty'])+float(x['transfer_loss_weighted']))
