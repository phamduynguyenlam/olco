"""Continuous population optimizer lifecycle and checkpoint ownership."""
import pytest
import torch
from main_olco import Config,parser
from eda_strategies.ContinuousOLCO import ContinuousOLCO
from environment.runner import train
from utils.checkpoints import load_checkpoint


def test_adam_population_lifecycle(monkeypatch):
    config=Config(n=4,hidden=5,layers=1,embedding_dim=2,ppo_epochs=3,device='cpu')
    strategy=ContinuousOLCO(config,2,'cpu');policy=strategy.policy
    params=tuple(policy.parameters());original=torch.optim.Adam.step
    expected=[];first_steps=[];count=[0]
    def observe(adam,*args,**kwargs):
        if adam is strategy.optimizer:
            if count[0]==0:
                assert strategy.policy is policy
                for p,saved in zip(params,expected):torch.testing.assert_close(p,saved,rtol=0,atol=0)
                first_steps.append(max((int(s['step']) for s in adam.state.values()),default=0))
            count[0]+=1
        return original(adam,*args,**kwargs)
    monkeypatch.setattr(torch.optim.Adam,'step',observe)
    for B in [4,2]:
        X=strategy.sample_solutions(B);expected[:]=[p.detach().clone() for p in params];count[0]=0
        previous=strategy.optimizer
        strategy.updateDistribution(X,torch.arange(B).float())
        assert strategy.optimizer is not previous and count[0]==3
        assert {int(s['step']) for s in strategy.optimizer.state.values()}=={3}
    assert first_steps==[0,0] and strategy.generator_updates==6


def test_checkpoint_uses_current_population_optimizer(tmp_path):
    result=train(Config(n=4,budget=6,batch_size=4,hidden=5,layers=1,embedding_dim=2,ppo_epochs=3,device='cpu',out=str(tmp_path/'run')))
    _,payload=load_checkpoint(tmp_path/'run/checkpoint.pt')
    assert result['generator_updates']==6 and result['fe']==6
    assert {int(s['step']) for s in payload['generator_optimizer']['state'].values()}=={3}


def test_adam_cli():
    assert parser().parse_args([]).adam_state=='reset'
    with pytest.raises(ValueError,match='adam_state'):Config(adam_state='persistent').validate()
