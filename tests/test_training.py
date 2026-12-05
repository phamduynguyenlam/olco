"""Conditional-transfer training, budget accounting and artifact tools."""
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import torch

from environment import QUBO
from environment.runner import train
from main_olco import Config, parser
from utils.checkpoints import load_checkpoint
from utils.logging_utils import EvaluationCounter


@pytest.mark.parametrize('problem',['qubo','nk'])
@pytest.mark.parametrize('latent_dim',[0,16])
def test_training_and_checkpoint(tmp_path,problem,latent_dim):
    config = Config(problem=problem,n=4,epistasis=1,latent_dim=latent_dim,
                    hidden=5,layers=1,embedding_dim=2,budget=7,batch_size=3,
                    ppo_epochs=2,device='cpu',out=str(tmp_path/'run'))
    summary = train(config)
    assert summary['fe']==summary['objective_evaluations']==7
    assert summary['generator_updates']==6
    policy,payload = load_checkpoint(tmp_path/'run/checkpoint.pt')
    U = torch.randn(3,latent_dim)
    assert torch.isfinite(policy.log_prob(policy.sample(U),U)).all()
    assert payload['population']==3
    assert payload['benchmark'].evaluate(torch.tensor([summary['best_solution']])).item()==summary['best']
    with pytest.raises(FileExistsError):
        train(config)


def test_determinism(tmp_path):
    config = Config(n=4,hidden=5,layers=1,embedding_dim=2,budget=7,batch_size=3,
                    ppo_epochs=2,device='cpu',seed=8,out=str(tmp_path/'a'))
    a = train(config)
    b = train(replace(config,out=str(tmp_path/'b')))
    assert a['best_solution']==b['best_solution']
    times = ['elapsed','replay_seconds','transfer_balance_seconds']
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/'a/metrics.csv').drop(columns=times),
                                  pd.read_csv(tmp_path/'b/metrics.csv').drop(columns=times))


def test_caching_repeats_and_budget():
    for cache in [False,True]:
        counter = EvaluationCounter(QUBO.generated(4),7,cache)
        counter.evaluate(torch.zeros(4,4,dtype=torch.long))
        counter.evaluate(torch.zeros(3,4,dtype=torch.long))
        assert counter.queries==7 and counter.duplicates==6
        assert counter.evaluations==(1 if cache else 7)
        with pytest.raises(ValueError):
            counter.evaluate(torch.zeros(1,4,dtype=torch.long))


@pytest.mark.parametrize('changes',[{'latent_dim':-1},{'ppo_epochs':0},
                                   {'problem':'nk','n':2,'epistasis':2},{'budget':0}])
def test_invalid_configuration(changes):
    with pytest.raises(ValueError):
        Config(**changes).validate()


@pytest.mark.parametrize('flag', [
    '--objective','--policy-arch','--replay-variant','--cross-training','--fresh-latent',
    '--ratio-reference','--kl-reference','--latent-pairing','--posterior-mh-steps',
    '--trajectory-training','--diffusion-steps','--prior-mode','--instance-source',
    '--graph-mode','--gamma-mode','--posterior-perm-moves','--diag-every',
    '--optimizer','--cache','--mode','--lookahead-bestof',
])
def test_removed_cli_flags(flag,capsys):
    with pytest.raises(SystemExit):
        parser().parse_args([flag,'1'])
    assert f'unrecognized arguments: {flag}' in capsys.readouterr().err


@pytest.mark.parametrize('architecture,saved,policy', [
    ('dag-pervar-dense-v2',{},{}),
    (None,{'latent':'categorical'},{}),
    ('continuous-ar-v1',{}, {'backbone.net.0.weight':torch.zeros(4,8)}),
    ('continuous-ar-v1',{'objective':'rl-eda','replay_variant':'baseline'},{}),
    ('continuous-ar-v1',{'objective':'continuous-posterior-ppo-replay','replay_variant':'preference-transfer'},{}),
    ('masked-diffusion-v1',{'objective':'diffusion-posterior-ppo'},{}),
    ('unconditional-ar-v1',{'objective':'prior-ppo'},{}),
])
def test_removed_checkpoints_require_historical_revision(tmp_path,architecture,saved,policy):
    old = tmp_path/'old.pt'
    torch.save({'architecture':architecture,'config':saved,'policy':policy},old)
    with pytest.raises(ValueError,match='historical OLCO revision'):
        load_checkpoint(old)


def test_checkpoint_rejects_unknown_and_active_retired_options(tmp_path):
    config = Config(n=3,hidden=4,layers=1,embedding_dim=2,budget=3,batch_size=2,
                    ppo_epochs=2,device='cpu',out=str(tmp_path/'run'))
    train(config)
    payload = torch.load(tmp_path/'run/checkpoint.pt',weights_only=False)
    path = tmp_path/'unsupported.pt'
    for extra,message in (
        ({'unknown_future_option':1},'Unknown continuous checkpoint config'),
        ({'cross_training':'posterior','fresh_latent':'posterior'},'historical OLCO revision'),
        ({'latent_conditioning':'bilinear'},'historical OLCO revision'),
    ):
        torch.save({**payload,'config':{**payload['config'],**extra}},path)
        with pytest.raises(ValueError,match=message):
            load_checkpoint(path)


def test_plotting_cli(tmp_path):
    for selection in ('top','diverse'):
        train(Config(n=4,hidden=5,layers=1,embedding_dim=2,budget=7,batch_size=3,
                     ppo_epochs=2,device='cpu',replay_selection=selection,out=str(tmp_path/selection)))
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable,str(root/'plot.py'),str(tmp_path),'--out',str(tmp_path/'figures'),
                             '--bootstrap-samples','20'],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert len(list((tmp_path/'figures').glob('*.pdf')))>=2
