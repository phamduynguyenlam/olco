"""Diagnostics must expose ambiguous ranks without changing training trajectories."""
import torch

from conditional_transfer.diagnostics import population_diagnostics
from conditional_transfer.strategy import ConditionalOLCO
from main_olco import Config
from utils.logging_utils import seed_all
from utils.rewards import rank_advantages


def test_equal_fitness_exposes_rank_spread():
    rewards = torch.tensor([2.,2.,2.,2.])
    result = population_diagnostics(rewards,rank_advantages(rewards))
    assert result['diagnostic_all_fitness_equal']
    assert result['diagnostic_tied_pair_fraction']==1
    assert result['diagnostic_tied_advantage_range']==2
    assert population_diagnostics(torch.ones(1))['diagnostic_tied_pair_fraction']==0


def test_observations_preserve_parameters_rollouts_and_rng(monkeypatch):
    import conditional_transfer.trainer as trainer
    config = Config(n=4,epistasis=1,hidden=5,layers=1,embedding_dim=3,
                    latent_dim=2,ppo_epochs=3,batch_size=4,device='cpu').validate()

    def execute():
        seed_all(17)
        strategy = ConditionalOLCO(config,2,'cpu')
        updates, populations = [],[]
        for fitness in [torch.arange(4).float(),torch.zeros(4)]:
            X = strategy.sample_solutions()
            populations.append(X.clone())
            updates.append(strategy.updateDistribution(X,fitness))
        return strategy.policy.state_dict(),populations,torch.get_rng_state(),updates

    measured = execute()
    for name in ('gradient_diagnostics','probability_diagnostics','population_diagnostics','endpoint_diagnostics'):
        monkeypatch.setattr(trainer,name,lambda *args,**kwargs: {})
    plain = execute()
    for key,value in measured[0].items():
        assert torch.equal(value,plain[0][key]),key
    assert all(torch.equal(a,b) for a,b in zip(measured[1],plain[1],strict=True))
    assert torch.equal(measured[2],plain[2])
    assert measured[3][-1]['diagnostic_grad_before_actor_norm'] is not None
    assert measured[3][-1]['diagnostic_grad_after_aux_norm'] is not None
