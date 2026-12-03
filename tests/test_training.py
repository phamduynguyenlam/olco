"""Continuous training entry point, reproducibility and common budget tooling."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import pandas as pd
import pytest
import torch
from main_olco import Config,parser
from environment.runner import train
from utils.checkpoints import load_checkpoint
from utils.logging_utils import EvaluationCounter
from environment import QUBO


@pytest.mark.parametrize('problem',['qubo','nk'])
@pytest.mark.parametrize('cross,pairing,cost',[('none','random','logprob'),('prior','random','logprob'),
    ('low-pop-likelihood','hungarian','alignment'),('prior','lookahead','alignment')])
def test_training_and_checkpoint(tmp_path,problem,cross,pairing,cost):
    c=Config(problem=problem,n=4,epistasis=1,cross_training=cross,latent_pairing=pairing,latent_pairing_cost=cost,
        latent_dim=4,hidden=5,layers=1,embedding_dim=2,latent_candidates=6,budget=7,batch_size=3,ppo_epochs=2,device='cpu',out=str(tmp_path/'run'))
    summary=train(c)
    assert summary['fe']==summary['objective_evaluations']==7
    assert summary['generator_updates']==6 and 'graph_updates' not in summary
    p,payload=load_checkpoint(tmp_path/'run/checkpoint.pt')
    U=torch.randn(3,4);X=p.sample(U)
    assert torch.isfinite(p.log_prob_matrix(X,U)).all()
    assert payload['benchmark'].evaluate(torch.tensor([summary['best_solution']])).item()==summary['best']
    with pytest.raises(FileExistsError):train(c)


def test_determinism(tmp_path):
    c=Config(n=4,hidden=5,layers=1,embedding_dim=2,budget=7,batch_size=3,ppo_epochs=2,device='cpu',seed=8,out=str(tmp_path/'a'))
    a=train(c);b=train(replace(c,out=str(tmp_path/'b')))
    assert a['best_solution']==b['best_solution']
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/'a/metrics.csv').drop(columns='elapsed'),pd.read_csv(tmp_path/'b/metrics.csv').drop(columns='elapsed'))


def test_caching_repeats_and_budget():
    for cache in [False,True]:
        counter=EvaluationCounter(QUBO.generated(4),7,cache)
        counter.evaluate(torch.zeros(4,4,dtype=torch.long));counter.evaluate(torch.zeros(3,4,dtype=torch.long))
        assert counter.queries==7 and counter.duplicates==6
        assert counter.evaluations==(1 if cache else 7)
        with pytest.raises(ValueError):counter.evaluate(torch.zeros(1,4,dtype=torch.long))


@pytest.mark.parametrize('changes',[{'policy_arch':'pervar-dag'},{'cross_training':'posterior'},
    {'latent_dim':0},{'ppo_epochs':0},{'problem':'nk','n':2,'epistasis':2},{'budget':0}])
def test_invalid_configuration(changes):
    with pytest.raises(ValueError):Config(**changes).validate()


def test_removed_cli_flags():
    for flag in ['--graph-mode','--gamma-mode','--posterior-perm-moves','--diag-every',
                 '--optimizer','--cache','--mode','--lookahead-bestof']:
        with pytest.raises(SystemExit):parser().parse_args([flag,'1'])


def test_legacy_checkpoint_clear_error(tmp_path):
    old=tmp_path/'old.pt';torch.save({'architecture':'dag-pervar-dense-v2','config':{},'policy':{}},old)
    with pytest.raises(ValueError,match='DAG-latent'):load_checkpoint(old)
    torch.save({'config':{'latent':'categorical'},'policy':{}},old)
    with pytest.raises(ValueError,match='legacy'):load_checkpoint(old)
    torch.save({'architecture':'continuous-ar-v1','config':{},
                'policy':{'backbone.net.0.weight':torch.zeros(4,8)}},old)
    with pytest.raises(ValueError,match='Shared-MLP'):load_checkpoint(old)


def test_old_continuous_checkpoint_migrates_only_known_removed_fields(tmp_path):
    c=Config(n=3,hidden=4,layers=1,embedding_dim=2,budget=3,batch_size=2,ppo_epochs=2,device='cpu',out=str(tmp_path/'run'))
    train(c)
    old=tmp_path/'run/checkpoint.pt'
    payload=torch.load(old,weights_only=False)
    payload.pop('objective_id')
    payload['config'].pop('objective')
    payload['config'].update(policy_mode='hybrid',graph_mode='fixed',gamma_mode='learned',
        baseline='ema',utility='raw',reward='raw',ppo_minibatch_size=32,ppo_reduction='mean',checkpoint=None)
    legacy=tmp_path/'legacy-continuous.pt';torch.save(payload,legacy)
    policy,loaded=load_checkpoint(legacy)
    assert loaded['resolved_config'].reward=='rank'
    for key,value in policy.state_dict().items():torch.testing.assert_close(value,payload['policy'][key],rtol=0,atol=0)
    payload['config']['unknown_future_option']=1;torch.save(payload,legacy)
    with pytest.raises(ValueError,match='Unknown continuous checkpoint config'):load_checkpoint(legacy)


def test_plotting_cli_and_sweep(tmp_path):
    for mode in ['none','prior']:
        train(Config(n=4,cross_training=mode,hidden=5,layers=1,embedding_dim=2,budget=7,batch_size=3,ppo_epochs=2,device='cpu',out=str(tmp_path/mode)))
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,str(root/'plot.py'),str(tmp_path),'--out',str(tmp_path/'figures'),'--bootstrap-samples','20'],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert len(list((tmp_path/'figures').glob('*.pdf')))>=2
    result=subprocess.run([sys.executable,str(root/'scripts/sweep_continuous.py'),'--dry-run','--instances','1','--seeds','0','--n','64','--instance-source','rl-eda'],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert '--instance-source rl-eda' in result.stdout
