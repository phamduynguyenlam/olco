"""Permutation+Gaussian pilot: causal scoring, context references and refresh schedules."""
import itertools
from dataclasses import replace
import pytest
import torch
from main_olco import Config
from utils.continuous_policy import ContinuousARPolicy
from eda_strategies.ContinuousOLCO import ContinuousOLCO


@pytest.mark.parametrize('floor',[0.,.001])
def test_permuted_rollout_matches_teacher_forcing_and_has_no_future_leak(floor):
    torch.manual_seed(64)
    policy=ContinuousARPolicy(4,3,hidden=5,layers=1,probability_floor=floor).double()
    U=torch.randn(3,3,dtype=torch.double)
    orders=torch.tensor([[3,1,0,2],[2,0,3,1],[1,3,2,0]])
    X,logs=policy.sample(U,return_action_log_probs=True,orders=orders)
    logits=policy.action_logits(X,U,orders=orders)
    observed=logits.log_softmax(-1).gather(-1,X.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(logs,observed,rtol=1e-12,atol=1e-12)
    for i in range(3):
        for step,j in enumerate(orders[i]):
            changed=X.clone()
            changed[i,orders[i,step:]]=1-changed[i,orders[i,step:]]
            torch.testing.assert_close(policy.action_logits(changed,U,orders=orders)[i,j],logits[i,j])
    space=torch.tensor(list(itertools.product([0,1],repeat=4)))
    ell=policy.action_logits(space,U[:1].expand(16,-1),orders=orders[:1].expand(16,-1)).log_softmax(-1)
    joint=ell.gather(-1,space.unsqueeze(-1)).squeeze(-1).sum(-1)
    torch.testing.assert_close(joint.exp().sum(),torch.ones((),dtype=torch.double))
    with pytest.raises(ValueError,match='permutation'):
        policy.action_logits(X,U,orders=torch.zeros_like(orders))


@pytest.mark.parametrize('reference',['generation','training'])
def test_hybrid_refresh_and_loss_references(reference):
    torch.manual_seed(32)
    config=Config(n=5,latent_dim=16,hidden=5,layers=1,embedding_dim=2,batch_size=3,
        latent_candidates=6,ppo_epochs=6,permutation_mode='independent',cross_training='prior',
        kl_reference=reference,device='cpu').validate()
    strategy=ContinuousOLCO(config,2,'cpu')
    X=strategy.sample_solutions()
    _,U_gen,old_actions,old_all,rollout_logs=strategy._rollout
    torch.testing.assert_close(rollout_logs,old_actions)
    generation_orders=strategy._generation_orders.clone()
    expected_generation_orders=strategy.sample_orders(3,3,-1)
    expected_train_orders=[strategy.sample_orders(3,4,e) for e in range(config.ppo_epochs)]
    frozen=strategy._behavior
    calls=[]
    estimate=strategy.estimator.estimate
    def checked(policy,X,U,weights,old,ref,cfg,train_orders=None):
        assert torch.equal(old,old_actions)
        expected=(old_all if reference=='generation' else
                  frozen.action_logits(X,U,orders=train_orders).log_softmax(-1))
        torch.testing.assert_close(ref,expected)
        assert not ref.requires_grad
        result=estimate(policy,X,U,weights,old,ref,cfg,train_orders)
        live=policy.action_logits(X,U,orders=train_orders).log_softmax(-1)
        logp=live.gather(-1,X.unsqueeze(-1)).squeeze(-1)
        manual=-(weights[:,None]*(logp-old).exp()).mean()+cfg.ppo_kl_coef*(ref.exp()*(ref-live)).sum(-1).mean()
        torch.testing.assert_close(result.loss,manual)
        calls.append((U.clone(),train_orders.clone()))
        return result
    strategy.estimator.estimate=checked
    result=strategy.updateDistribution(X,torch.tensor([1.,2.,3.]))
    assert result['generator_updates']==6 and len(calls)==7
    assert [r['epoch'] for r in strategy.latent_records]==[0,5]
    for epoch in range(6):
        assert torch.equal(calls[epoch][1],expected_train_orders[epoch])
    assert all(torch.equal(calls[0][0],calls[e][0]) for e in range(1,5))
    assert not torch.equal(calls[0][0],calls[5][0])
    assert torch.equal(generation_orders,expected_generation_orders)
    # Permutation RNG is private, so banks are identical to fixed-order prior.
    fixed=ContinuousOLCO(replace(config,permutation_mode='fixed'),2,'cpu')
    bank=torch.randn(6,16,generator=fixed.rng(1,0))
    assignment=torch.randperm(3,generator=fixed.rng(2,0))
    torch.testing.assert_close(calls[0][0],bank[:3][assignment])


def test_hybrid_rejects_unimplemented_filter_and_ot():
    for mode,pairing in [('none','random'),('low-pop-likelihood','random'),('prior','hungarian')]:
        with pytest.raises(ValueError,match='Independent permutation pilot'):
            Config(permutation_mode='independent',cross_training=mode,latent_pairing=pairing).validate()
