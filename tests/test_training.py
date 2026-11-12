import json
import math
from pathlib import Path
import subprocess
import sys
import pandas as pd
import pytest
import torch
from main_olco import Config
from environment.runner import train
from utils.checkpoints import load_checkpoint
from utils.olco_utils import make_policy
from utils.logging_utils import seed_all, EvaluationCounter
from environment import QUBO


ABLATIONS = [('dense-only','zero','fixed'),('sparse-only','zero','fixed'),
             ('hybrid','fixed','fixed'),('hybrid','learned','fixed'),('hybrid','learned','learned'),('hybrid','zero','learned')]


@pytest.mark.parametrize('problem',['qubo','nk','nk3'])
@pytest.mark.parametrize('optimizer',['ppo','reinforce'])
@pytest.mark.parametrize('mode,beta,graph',ABLATIONS)
def test_compatible_training_and_checkpoint(tmp_path,problem,optimizer,mode,beta,graph):
    config = Config(policy_arch="shared-v1",problem=problem,n=4,epistasis=1,optimizer=optimizer,policy_mode=mode,beta_mode=beta,graph_mode=graph,
        graph_edge_prob=.3,hidden=5,layers=1,embedding_dim=3,budget=11,batch_size=4,ppo_epochs=2,ppo_minibatch_size=3,
        diag_every=1,diag_structures=3,device='cpu',out=str(tmp_path/'run'))
    summary = train(config)
    assert summary['fe']==summary['objective_evaluations']==11
    assert summary['unique_solutions']+summary['duplicates']==11
    assert summary['graph_updates']==(3 if graph=='learned' else 0)
    expected_updates=2*(math.ceil(4/3)*2+math.ceil(3/3)) if optimizer=='ppo' else 3
    assert summary['generator_updates']==expected_updates
    frame=pd.read_csv(tmp_path/'run'/'metrics.csv')
    assert frame.fe.tolist()==[4,8,11]
    assert frame.filter(regex='grad_norm').notna().all().all()
    assert len(json.loads(frame.beta_values.iloc[-1]))==4
    policy,payload=load_checkpoint(tmp_path/'run'/'checkpoint.pt')
    u=payload['structural_distribution'].sample(4)
    assert torch.isfinite(policy.log_prob(policy.sample(u),u)).all()
    assert payload['generator_optimizer'] and (payload['graph_optimizer'] is not None)==(graph=='learned')
    if graph=='learned':
        initial=math.log(.3/.7)
        assert not torch.allclose(payload['structural_distribution'].graph_prior.edge_logits,torch.full((4,4),initial))
    if mode=='hybrid' and beta=='learned':
        assert not torch.equal(policy.beta.detach(),torch.full((4,),.1))
    assert pd.read_csv(tmp_path/'run'/'diagnostics.csv').diagnostic_objective_evaluations.sum()==0
    X=torch.tensor([summary['best_solution']])
    assert payload['benchmark'].evaluate(X).item()==summary['native_objective_score']
    with pytest.raises(FileExistsError):
        train(config)


def test_determinism_and_diagnostic_rng_isolation(tmp_path):
    config=Config(n=4,graph_mode='learned',hidden=5,layers=1,embedding_dim=3,budget=11,batch_size=4,
        ppo_epochs=2,device='cpu',seed=8,out=str(tmp_path/'a'))
    a=train(config)
    config.diag_every,config.out=1,str(tmp_path/'b')
    b=train(config)
    assert a['best_solution']==b['best_solution']
    left=pd.read_csv(tmp_path/'a'/'metrics.csv').drop(columns=['elapsed', 'relabel_time'])
    right=pd.read_csv(tmp_path/'b'/'metrics.csv').drop(columns=['elapsed', 'relabel_time'])
    pd.testing.assert_frame_equal(left,right)


def test_caching_repeats_and_budget():
    for cache in [False,True]:
        counter=EvaluationCounter(QUBO.generated(4),7,cache)
        counter.evaluate(torch.zeros(4,4,dtype=torch.long))
        counter.evaluate(torch.zeros(3,4,dtype=torch.long))
        assert counter.queries==7 and counter.duplicates==6
        assert counter.evaluations==(1 if cache else 7)
        with pytest.raises(ValueError):
            counter.evaluate(torch.zeros(1,4,dtype=torch.long))


@pytest.mark.parametrize('changes',[dict(graph_edge_prob=-1),dict(graph_mode='learned',graph_edge_prob=0),
    dict(beta_init=0),dict(beta_fixed=2),dict(residual_bound=0),dict(ppo_clip=1),dict(ppo_epochs=0),
    dict(policy_mode='dense-only',graph_mode='learned'),dict(problem='nk',n=2,epistasis=2),dict(budget=0)])
def test_invalid_configuration(changes):
    with pytest.raises(ValueError):
        Config(**changes).validate()


def test_legacy_checkpoint_clear_error(tmp_path):
    path=tmp_path/'old.pt'
    torch.save({'config':{'latent':'categorical'},'policy':{}},path)
    with pytest.raises(ValueError,match='legacy'):
        load_checkpoint(path)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('optimizer',['reinforce','ppo'])
@pytest.mark.parametrize('graph',['fixed','learned'])
def test_cuda_training(tmp_path,optimizer,graph):
    result=train(Config(problem='nk3',n=4,epistasis=1,optimizer=optimizer,graph_mode=graph,hidden=5,layers=1,
        embedding_dim=3,budget=7,batch_size=4,ppo_epochs=2,device='cuda',out=str(tmp_path/'cuda')))
    assert result['fe']==7


def test_plotting_cli_and_sweep(tmp_path):
    for mode in ['hybrid','sparse-only','dense-only']:
        train(Config(n=4,policy_mode=mode,hidden=5,layers=1,embedding_dim=3,budget=7,batch_size=4,
            ppo_epochs=2,device='cpu',out=str(tmp_path/mode)))
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,str(root/'plot.py'),str(tmp_path),'--out',str(tmp_path/'figures'),
        '--bootstrap-samples','20'],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert len(list((tmp_path/'figures').glob('*.pdf')))>=10
    result=subprocess.run([sys.executable,str(root/'scripts'/'sweep_phase1.py'),'--dry-run','--problems','qubo',
        '--instances','1','--seeds','0','--n','64','--instance-source','rl-eda'],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert '--instance-source rl-eda' in result.stdout
