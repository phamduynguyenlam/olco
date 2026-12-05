from dataclasses import replace
import math
import subprocess
import sys

import pytest
import torch

from conditional_transfer.scale import RecentFitnessScale
from conditional_transfer.strategy import ConditionalOLCO
from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from conditional_transfer.teacher import ConditionalTransferContext
from utils.loss import relative_transfer_loss


def config(**changes):
    defaults = dict(n=4,epistasis=1,transfer_loss='relative',
                    transfer_weight='fixed',device='cpu',hidden=5,embedding_dim=3,
                    transfer_samples=0,replay_coef=.01,ppo_epochs=2,budget=13,batch_size=5)
    return Config(**(defaults | changes)).validate()


def test_raw_mse_target_and_detached_reference():
    winner = torch.tensor([[2.,4.]],requires_grad=True)
    anchor = torch.tensor([1.],requires_grad=True)
    old_winner = torch.tensor([[2.,4.]],requires_grad=True)
    old_anchor = torch.tensor([1.],requires_grad=True)
    target = torch.tensor([[1.,2.]],requires_grad=True)
    weights = torch.tensor([[.25,.75]],requires_grad=True)
    loss,stats = relative_transfer_loss(winner,anchor,old_winner,old_anchor,target,weights=weights)
    assert loss.item()==3.25 and stats['score'].item()==0
    loss.backward()
    assert winner.grad.tolist()==[[-.5,-3.]] and anchor.grad.tolist()==[3.5]
    assert all(x.grad is None for x in (old_winner,old_anchor,target,weights))
    with torch.no_grad():
        improved,_ = relative_transfer_loss(winner-.01*winner.grad,anchor-.01*anchor.grad,
                                             old_winner,old_anchor,target,weights=weights)
        assert 0<improved<loss
    winner.grad = None
    anchor.grad = None
    perfect,_ = relative_transfer_loss(winner+target.detach(),anchor,old_winner,old_anchor,target,weights=weights)
    perfect.backward()
    assert perfect.item()==0 and not winner.grad.any() and not anchor.grad.any()


@pytest.mark.parametrize('d', [0,16])
@pytest.mark.parametrize('samples', [0,4])
def test_panel_scores_and_gradient_match_pairwise_loop(d,samples):
    cfg = config(latent_dim=d,transfer_samples=samples)
    X = torch.tensor([[0,0,1,0],[1,0,0,1]])
    elites = [{'solution':torch.tensor(x),'fitness':f,'generation_latent':torch.full((d,),999.)}
              for x,f in [([1,1,0,0],4.),([0,1,1,1],6.)]]
    Z = torch.tensor([[1.]*d,[3.]*d],requires_grad=True)

    class Toy:
        def __init__(self,value):
            self.weight = torch.tensor(value,dtype=torch.double,requires_grad=True)

        def log_prob(self,x,z):
            features = x.double() @ torch.tensor([1.,2.,3.,4.],dtype=torch.double)
            return features*self.weight*(z.double().sum(1)+1.)

    panel = ConditionalTransferContext.prepare(X,torch.tensor([1.,3.]),elites,cfg,torch.Generator().manual_seed(4))
    old,live = Toy(.1),Toy(.15)
    panel.bind_behavior(old,Z,2.)
    before = panel.diagnostics(old,old)
    assert before['relative_d_before']==0 and before['relative_d_after']==0
    expected = []
    for i in range(2):
        columns = panel.columns[i] if samples else range(2)
        row = []
        for j in columns:
            winner = elites[int(j)]['solution'][None]
            anchor = X[i:i+1]
            latent = Z[i:i+1].detach()
            delta = (live.log_prob(winner,latent)-old.log_prob(winner,latent).detach()
                     -live.log_prob(anchor,latent)+old.log_prob(anchor,latent).detach())
            gap = elites[int(j)]['fitness']-[1.,3.][i]
            row.append((delta-cfg.transfer_eta*gap/2.).square().squeeze())
        values = torch.stack(row)
        expected.append(values.mean() if samples else (values*panel.weights[i]).sum())
    expected = torch.stack(expected).mean()
    loss = panel.loss(live)
    torch.testing.assert_close(loss,expected)
    torch.testing.assert_close(torch.autograd.grad(loss,live.weight)[0],torch.autograd.grad(expected,live.weight)[0])
    assert old.weight.grad is None and Z.grad is None


def test_sampled_teacher_converges_to_exact_raw_mse():
    X = torch.tensor([[0,0,0,0],[1,1,1,1]])
    elites = [{'solution':torch.tensor(x),'fitness':f}
              for x,f in [([1,1,0,0],4.),([0,1,1,1],6.)]]
    values = torch.tensor([[.2,.6],[.1,.8]],dtype=torch.double)
    generator = torch.Generator().manual_seed(1)
    exact_cfg = config()
    exact = ConditionalTransferContext.prepare(X,torch.tensor([1.,3.]),elites,exact_cfg,generator)
    sampled = ConditionalTransferContext.prepare(
        X,torch.tensor([1.,3.]),elites,replace(exact_cfg,transfer_samples=8192),generator)
    expected = (exact.weights*values).sum(-1).mean()
    observed = values.gather(-1,sampled.columns).mean()
    torch.testing.assert_close(observed,expected,atol=.01,rtol=0)


def test_recent_scale_eviction_fixed_and_restore():
    cfg = config(transfer_scale_window=3)
    scale = RecentFitnessScale(cfg)
    assert scale.observe(torch.tensor([.2,.2],dtype=torch.double))==(1.,'fallback')
    value,status = scale.observe(torch.tensor([.5],dtype=torch.double))
    assert status=='recent-std' and value==pytest.approx(math.sqrt(.02))
    restored = RecentFitnessScale(cfg)
    restored.load_state_dict(scale.state_dict())
    assert restored.observe(torch.tensor([.7,.7,.7]))==(value,'last-valid')
    assert len(restored.values)==3
    with pytest.raises(ValueError,match='finite observed'):
        restored.observe(torch.tensor([float('nan')]))
    fixed = RecentFitnessScale(replace(cfg,transfer_scale_mode='fixed',transfer_scale=.02).validate())
    assert fixed.observe(torch.ones(3))==(.02,'fixed')


@pytest.mark.parametrize('d', [0,16])
def test_relative_runner_checkpoint_and_partial_budget(tmp_path,d):
    settings = config(out=str(tmp_path/'relative'),latent_dim=d)
    result = train(settings)
    assert result['fe']==result['objective_evaluations']==13
    assert result['context_mode']=='same-generation' and result['transfer_loss_id']=='conditional-transfer-relative-v1'
    _,payload = load_checkpoint(tmp_path/'relative/checkpoint.pt')
    assert len(payload['restored_fitness_scale'].values)==13
    assert payload['resolved_config'].transfer_loss=='relative'
    assert result['transfer_nll_after'] is None


def test_scale_tracks_evaluations_with_zero_transfer():
    strategy = ConditionalOLCO(config(replay_coef=0.),2,'cpu')
    assert strategy.replay_buffer is None
    for _ in range(2):
        X = strategy.sample_solutions(3)
        result = strategy.updateDistribution(X,torch.tensor([.1,.1,.7]))
        assert result['transfer_scale']<1 and result['transfer_loss_weighted']==0.
    assert len(strategy.fitness_scale.values)==6


def test_main_cli_help_and_training_imports(tmp_path):
    code = """
import runpy, sys
out = sys.argv[1]
sys.argv = ['run.py', '--help']
try:
    runpy.run_path('run.py', run_name='__main__')
except SystemExit as error:
    assert error.code == 0, error
assert not any(name == 'legacy' or name.startswith(('legacy.', 'scipy')) for name in sys.modules)
sys.argv = ['run.py', '--n', '4', '--budget', '3', '--ppo-epochs', '1',
            '--device', 'cpu', '--out', out]
runpy.run_path('run.py', run_name='__main__')
assert not any(name == 'legacy' or name.startswith(('legacy.', 'scipy')) for name in sys.modules)
"""
    result = subprocess.run([sys.executable,'-c',code,str(tmp_path/'clean-import')],
                            check=True,capture_output=True,text=True)
    assert '--transfer-loss' in result.stdout and '--posterior-mh-steps' not in result.stdout
