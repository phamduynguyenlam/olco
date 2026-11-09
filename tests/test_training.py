import json
import pandas as pd
import pytest
import torch
from run import Config
from trainer import train, load_checkpoint


@pytest.mark.parametrize('problem', ['qubo', 'nk', 'nk3'])
def test_budget_seed_checkpoint(tmp_path, problem):
    config = Config(problem=problem, n=4, epistasis=1, budget=11, batch_size=4, hidden=8, layers=1,
                    out=str(tmp_path / 'a'))
    a = train(config)
    config.out = str(tmp_path / 'b')
    b = train(config)
    assert a['fe'] == b['fe'] == 11
    assert a['best_solution'] == b['best_solution']
    assert a['best'] == b['best']
    frame = pd.read_csv(tmp_path / 'a' / 'metrics.csv')
    assert frame.fe.tolist() == [4, 8, 11]
    policy, payload = load_checkpoint(tmp_path / 'a' / 'checkpoint.pt')
    assert payload['counter'].queries == 11
    assert torch.isfinite(policy.log_prob(torch.tensor([a['best_solution']]), policy.latent_distribution.sample(1, 'cpu'))).all()
    assert json.loads((tmp_path / 'a' / 'summary.json').read_text())['native_objective_score'] == a['best']
    with pytest.raises(FileExistsError):
        train(config)


COMBINATIONS = [(latent, estimator) for latent in ['none','categorical','fixed-permutation','random-permutation','continuous']
                for estimator in ['joint','exact','mc','cross-is']
                if not (latent in ['random-permutation','continuous'] and estimator == 'exact')]


@pytest.mark.parametrize('latent,estimator', COMBINATIONS)
@pytest.mark.parametrize('problem', ['qubo','nk','nk3'])
def test_compatible_smoke(tmp_path,latent,estimator,problem):
    config = Config(problem=problem,n=4,epistasis=1,latent=latent,estimator=estimator,hidden=5,layers=1,
                    budget=9,batch_size=4,mc_latents=3,updates_per_batch=2 if estimator=='cross-is' else 1,
                    device='cpu',out=str(tmp_path/'smoke'))
    summary = train(config)
    assert summary['fe'] == summary['objective_evaluations'] == 9
    assert summary['unique_solutions'] + summary['duplicates'] == 9
    policy,payload = load_checkpoint(tmp_path/'smoke'/'checkpoint.pt')
    U = policy.latent_distribution.sample(4,'cpu')
    assert torch.isfinite(policy.log_prob(policy.sample(U),U)).all()


@pytest.mark.parametrize('changes', [dict(updates_per_batch=2),dict(latent='continuous',estimator='exact'),
                                    dict(latent='random-permutation',estimator='exact'),dict(dropout=.1),
                                    dict(importance_clip=2),dict(n=2,epistasis=2,problem='nk'),dict(budget=0)])
def test_invalid_combinations(changes):
    with pytest.raises(ValueError):
        Config(**changes).validate()


def test_repeated_samples_and_cache():
    from utils import EvaluationCounter
    from benchmarks import QUBO
    for cache in (False,True):
        counter = EvaluationCounter(QUBO.generated(4),7,cache)
        counter.evaluate(torch.zeros(4,4,dtype=torch.long))
        counter.evaluate(torch.zeros(3,4,dtype=torch.long))
        assert counter.queries == 7 and counter.duplicates == 6
        assert counter.evaluations == (1 if cache else 7)
        with pytest.raises(ValueError):
            counter.evaluate(torch.zeros(1,4,dtype=torch.long))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('latent,estimator', COMBINATIONS)
def test_cuda_smoke(tmp_path,latent,estimator):
    config = Config(n=4,latent=latent,estimator=estimator,budget=5,batch_size=4,hidden=5,layers=1,
                    device='cuda',out=str(tmp_path/'cuda'))
    assert train(config)['fe'] == 5


@pytest.mark.parametrize('latent,estimator',[('categorical','exact'),('continuous','cross-is')])
def test_diagnostics_do_not_change_training(tmp_path,latent,estimator):
    config = Config(n=4,latent=latent,estimator=estimator,budget=9,batch_size=4,hidden=5,layers=1,
                    seed=4,device='cpu',out=str(tmp_path/'plain'))
    plain = train(config)
    config.diag_every,config.diag_samples,config.out = 1,3,str(tmp_path/'diagnostic')
    diagnostic = train(config)
    assert plain['best_solution'] == diagnostic['best_solution']
    a = pd.read_csv(tmp_path/'plain'/'metrics.csv').drop(columns=['elapsed'])
    b = pd.read_csv(tmp_path/'diagnostic'/'metrics.csv').drop(columns=['elapsed'])
    pd.testing.assert_frame_equal(a,b)
    diag = pd.read_csv(tmp_path/'diagnostic'/'diagnostics.csv')
    assert len(diag)==3 and diag.grad_var.notna().all()
    assert diag.reference_available.all() == (latent=='categorical')
    assert diag.diagnostic_oracle_calls.sum()==36
    assert diagnostic['objective_evaluations']==9
    policy,payload = load_checkpoint(tmp_path/'diagnostic'/'checkpoint.pt')
    reference_policy,_ = load_checkpoint(tmp_path/'plain'/'checkpoint.pt')
    for a,b in zip(policy.parameters(),reference_policy.parameters()):
        torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_plot_real_logs_and_confidence_intervals(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    import numpy as np
    for seed in [0,1]:
        train(Config(n=4,latent='categorical',estimator='exact',budget=5,batch_size=4,hidden=5,layers=1,
                     diag_every=1,diag_samples=2,device='cpu',seed=seed,out=str(tmp_path/f'run{seed}')))
    # Exercise the public plotting CLI in its own process. Some Anaconda
    # installations bundle incompatible OpenMP DLLs in MKL and PyTorch;
    # training and publication plotting are separate entry points by design.
    out = tmp_path/'figures'
    command = [sys.executable,str(Path(__file__).resolve().parents[1]/'plot.py'),str(tmp_path),
               '--out',str(out),'--bootstrap-samples','20']
    result = subprocess.run(command,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert (out/'manifest.json').is_file()
    assert len(list(out.glob('*.pdf')))>=7
    from plot import bootstrap_interval
    mean,low,high = bootstrap_interval([[1.,2.],[3.,4.]],['a','a'],[0,1],samples=100)
    np.testing.assert_allclose(mean,[2.,3.])
    assert (low<=mean).all() and (mean<=high).all()
    result = subprocess.run(command,capture_output=True,text=True)
    assert result.returncode!=0 and 'exists' in result.stderr
