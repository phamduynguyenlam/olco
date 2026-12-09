from dataclasses import replace
import pytest
import torch

from main_olco import Config
from conditional_transfer.strategy import ConditionalOLCO
from conditional_transfer.teacher import ConditionalTransferContext


def test_prior_refresh_shares_fresh_and_replay_context_and_preserves_reference(monkeypatch):
    cfg = Config(n=4,latent_dim=3,hidden=5,layers=1,ppo_epochs=6,
                 cross_training='prior',latent_refresh_every=2)
    strategy = ConditionalOLCO(cfg,2,'cpu')
    strategy.replay_buffer.add(torch.zeros(1,4,dtype=torch.long),torch.tensor([100.]),torch.zeros(1,3),0)
    X = strategy.sample_solutions(2)
    generation,old = strategy._rollout[1:]
    frozen = old.clone()
    contexts,reference = [],[]
    fresh = strategy.policy.action_logits
    replay = ConditionalTransferContext.loss

    def score(x,z):
        if x is X:
            contexts.append(z.detach().clone())
        return fresh(x,z)

    def replay_loss(panel,policy):
        if policy is strategy.policy:
            torch.testing.assert_close(panel.anchor_latents,contexts[-1][panel.anchor_rows])
            reference.append(panel.columns.clone())
        return replay(panel,policy)

    monkeypatch.setattr(strategy.policy,'action_logits',score)
    monkeypatch.setattr(ConditionalTransferContext,'loss',replay_loss)
    metrics = strategy.updateDistribution(X,torch.tensor([1.,2.]))
    assert metrics['latent_refreshes']==3 and metrics['generator_updates']==6
    for offset in (0,2,4):
        torch.testing.assert_close(contexts[offset],contexts[offset+1])
    assert not torch.equal(contexts[0],generation)
    assert not torch.equal(contexts[0],contexts[2])
    assert all(torch.equal(x,reference[0]) for x in reference)
    torch.testing.assert_close(old,frozen)


def test_cross_latent_validation():
    with pytest.raises(ValueError):
        Config(cross_training='prior').validate()
    with pytest.raises(ValueError):
        Config(algorithm='teacher-nll',latent_dim=3,cross_training='prior').validate()


def test_uniform_batch_assigns_latent_per_endpoint_per_step(monkeypatch):
    cfg = Config(n=4,latent_dim=3,hidden=5,ppo_epochs=4,replay_latent_sampling='uniform-batch')
    strategy = ConditionalOLCO(cfg,2,'cpu')
    strategy.replay_buffer.add(torch.zeros(1,4,dtype=torch.long),torch.tensor([100.]),torch.zeros(1,3),0)
    X = strategy.sample_solutions(5)
    bank = strategy._rollout[1].clone()
    loss = ConditionalTransferContext.loss
    assigned = []
    def observe(panel,policy):
        if policy is strategy.policy:
            assigned.append(panel.endpoint_latents.clone())
        return loss(panel,policy)
    monkeypatch.setattr(ConditionalTransferContext,'loss',observe)
    strategy.updateDistribution(X,torch.arange(5).float())
    assert len(assigned)==5
    for batch in assigned:
        assert batch.shape==(10,3)
        assert ((batch[:,None,:]==bank[None,:,:]).all(-1).any(1)).all()
    assert any(not torch.equal(assigned[0],batch) for batch in assigned[1:4])
    torch.testing.assert_close(assigned[-1],assigned[-2])
