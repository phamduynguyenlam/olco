import csv
import json

import pytest
import torch

from benchmarks import QUBO
from conditional_transfer.grouped_ppo import GroupedAdam, group_ppo_loss, train_grouped_ppo
from conditional_transfer.strategy import ConditionalOLCO
from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.continuous_policy import ContinuousARPolicy


def config(**overrides):
    defaults = dict(training_objective='grouped-ppo',n=5,epistasis=1,ppo_groups=2,
                    ppo_epochs=2,hidden=5,layers=1,embedding_dim=3,device='cpu',budget=7,batch_size=3)
    return Config(**(defaults | overrides)).validate()


def test_subset_scores_use_original_variable_context():
    policy = ContinuousARPolicy(4,latent_dim=2,hidden=5,action_sizes=(2,3,2,3),uniform_mix=.01)
    X = torch.tensor([[1,2,0,1],[0,1,1,2]])
    U = torch.randn(2,2)
    targets = torch.tensor([3,0])
    order = torch.tensor([[1,0,3,2],[3,1,2,0]])
    for orders in (None,order):
        all_logits = policy.action_logits(X,U,order=orders)
        torch.testing.assert_close(policy.action_logits(X,U,order=orders,targets=targets),all_logits[:,targets])


def test_group_loss_product_clipping_and_stop_gradient():
    old = torch.full((2,2,2),.5,dtype=torch.double).log().requires_grad_()
    probs = torch.tensor([[[.7,.3],[.6,.4]],[[.4,.6],[.4,.6]]],dtype=torch.double)
    live = probs.log().requires_grad_()
    X = torch.zeros(2,2,dtype=torch.long)
    advantage = torch.tensor([1.,-1.],dtype=torch.double)
    previous = torch.tensor([2.,.5],dtype=torch.double).log().requires_grad_()
    loss,_,_,_,fraction,log_ratios = group_ppo_loss(
        live,old,X,advantage,previous,mode='corrected',clip=.2,kl_coef=0.,entropy_coef=0.)
    torch.testing.assert_close(log_ratios.exp(),torch.tensor([1.68,.64],dtype=torch.double))
    assert loss.item()==pytest.approx(-(2*1.2-.5*.8)/2) and fraction.item()==1.
    loss.backward()
    assert old.grad is None and previous.grad is None


def test_frozen_factors_and_adam_momentum_are_untouched():
    policy = ContinuousARPolicy(4,latent_dim=1,hidden=5)
    optimizer = GroupedAdam(policy,.001)
    params = tuple(policy.parameters())

    def step(group):
        policy.zero_grad(set_to_none=True)
        sum(p.sum() for p in params).backward()
        optimizer.step_group(group,0.)

    step([0,2])
    before = [p.detach().clone() for p in params]
    step([1,3])
    for saved,p in zip(before,params,strict=True):
        assert torch.equal(saved[[0,2]],p[[0,2]])
        assert not torch.equal(saved[[1,3]],p[[1,3]])
    assert all(state['step'].item()==1 for state in optimizer.state.values())
    step([0,3])
    assert all([optimizer.state[row]['step'].item() for row in rows]==[2,1,1,2] for rows in optimizer.rows)


@pytest.mark.parametrize('mode',['per-bit','group-ratio','corrected'])
def test_previous_weights_match_final_factors(mode):
    cfg = config(group_ppo_mode=mode,lr=.01)
    strategy = ConditionalOLCO(cfg,2,'cpu')
    X = strategy.sample_solutions()
    _,latents,old,order = strategy._rollout
    steps,stats = train_grouped_ppo(strategy.policy,strategy.optimizer,X,torch.tensor([0.,2.,1.]),
                                   latents,old,order,cfg,strategy.rng(45))
    assert steps==4
    groups = json.loads(stats['grouped_details'])
    assert sorted(i for group in groups for i in group['variables'])==list(range(cfg.n))
    assert [len(group['variables']) for group in groups]==[3,2]
    assert groups[0]['previous_log_weight_max']==0
    assert groups[0]['previous_ess']==pytest.approx(3)
    final = strategy.policy.action_logits(X,latents).log_softmax(-1)
    group_ratio = (final-old).gather(-1,X.unsqueeze(-1)).squeeze(-1).double()[:,groups[0]['variables']].sum(1)
    expected = group_ratio.softmax(0).square().sum().reciprocal().item() if mode=='corrected' else 3.
    assert groups[1]['previous_ess']==pytest.approx(expected)
    if mode=='corrected':
        assert groups[1]['previous_log_weight_max']==pytest.approx(group_ratio.max().item(),abs=1e-6)


def test_grouped_runner_fe_and_resume(tmp_path,monkeypatch):
    cfg = config(out=str(tmp_path/'grouped'))
    calls = []
    original = QUBO.evaluate

    def evaluate(benchmark,X):
        calls.append(len(X))
        return original(benchmark,X)

    monkeypatch.setattr(QUBO,'evaluate',evaluate)
    result = train(cfg)
    assert calls==[3,3,1]
    assert result['fe']==result['objective_evaluations']==7
    assert result['generator_updates']==12 and result['grouped_updates_per_variable']==6
    with (tmp_path/'grouped'/'metrics.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [row['grouped_updates_per_variable'] for row in rows]==['2','4','6']
    assert len({tuple(map(tuple,(g['variables'] for g in json.loads(row['grouped_details'])))) for row in rows})>1
    _,payload = load_checkpoint(tmp_path/'grouped'/'checkpoint.pt')
    assert all(state['step'].item()==6 for state in payload['generator_optimizer']['state'].values())

    def next_round():
        strategy = ConditionalOLCO(cfg,2,'cpu')
        strategy.load_round_state(payload)
        X = strategy.sample_solutions()
        stats = strategy.updateDistribution(X,original(payload['benchmark'],X))
        assert stats['grouped_updates_per_variable']==8
        return X,stats['grouped_details'],strategy.policy.state_dict()

    X,details,weights = next_round()
    Y,other,reloaded = next_round()
    assert torch.equal(X,Y) and details==other
    assert all(torch.equal(weights[key],reloaded[key]) for key in weights)


def test_grouped_config_defaults_and_bounds():
    assert config().ppo_kl_coef==0 and not config().uses_replay_buffer
    assert Config().ppo_kl_coef==1
    with pytest.raises(ValueError,match='between 1 and n'):
        config(ppo_groups=6)
