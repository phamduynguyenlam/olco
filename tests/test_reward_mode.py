"""RL-EDA rank weights and end-to-end reward selection."""
import numpy as np
import pytest
import torch

from environment.runner import train
from main_olco import Config, parser
from utils.checkpoints import load_checkpoint
from utils.rewards import rank_advantages


@pytest.mark.parametrize("values", [[7.], [3., 1., 2.], [4., 4., 1., 4.], list(range(9, -1, -1))])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_rank_matches_rl_eda(values, device):
    scores = torch.tensor(values, dtype=torch.float32, device=device, requires_grad=True)
    actual = rank_advantages(scores)
    # Baseline code sorts candidates and applies np.linspace(-1,1,B).
    _, order = torch.sort(scores.detach().unsqueeze(0), dim=1)
    reference = torch.empty_like(scores)
    reference[order[0]] = torch.tensor(np.linspace(-1, 1, len(scores)), dtype=scores.dtype, device=device)
    torch.testing.assert_close(actual, reference)
    assert not actual.requires_grad
    # Rank depends on ordering, independently of objective units/offset.
    torch.testing.assert_close(actual, rank_advantages(scores * 10 + 500))


def test_reward_cli_and_validation():
    config = Config(**vars(parser().parse_args([]))).validate()
    assert (config.problem,config.n,config.epistasis,config.instance_source,config.instance)==(
        'qubo',128,5,'rl-eda','1')
    assert (config.budget,config.batch_size,config.ppo_epochs,config.lr,config.reward)==(
        10000,10,50,.001,'rank')
    assert (config.ppo_kl_coef,config.ppo_entropy_coef,config.grad_clip)==(1,0,10)
    assert Config(reward='raw').validate().reward=='raw'
    with pytest.raises(ValueError,match='reward'):Config(reward='invalid').validate()


@pytest.mark.parametrize('problem',['qubo','nk'])
def test_rank_training_logs_checkpoints_and_raw_scores(tmp_path,problem,capsys,monkeypatch):
    import environment.continuous_runner as runner
    monkeypatch.setattr(runner,'REPORT_FES',(4,7))
    out=tmp_path/'rank'
    result=train(Config(problem=problem,n=4,epistasis=1,budget=7,batch_size=4,ppo_epochs=2,device='cpu',out=str(out)))
    terminal=capsys.readouterr().out
    assert 'reward=rank' in terminal and 'effective_baseline=none' in terminal
    assert (out/'metrics.txt').read_text()==terminal
    _,payload=load_checkpoint(out/'checkpoint.pt')
    assert payload['resolved_config'].reward=='rank' and payload['effective_baseline']=='none'
    assert result['fe']==result['objective_evaluations']==7 and result['generator_updates']==4
    assert result['best_by_fe']['7']==result['best'] and set(result['best_by_fe'])=={'4','7'}
    assert result['best']==pytest.approx(payload['benchmark'].evaluate(torch.tensor([result['best_solution']])).item())
