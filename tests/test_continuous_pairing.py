import hashlib
import itertools
from dataclasses import replace
import pytest
import torch
from main_olco import Config
from utils.continuous_pairing import hungarian_assignment,pairing_diagnostics
from utils.run_naming import run_directory_name,run_start_time
from eda_strategies.ContinuousOLCO import ContinuousOLCO,select_latents


def config(**kwargs):
    return replace(Config(policy_arch='continuous-ar',optimizer='rl-eda',n=4,
        hidden=5,layers=1,embedding_dim=2,batch_size=3,latent_candidates=7,latent_dim=4,
        ppo_epochs=6,device='cpu',cross_training='prior'),**kwargs).validate()


def test_hungarian_known_minimum_and_reverse_nll_sign():
    ell = torch.tensor([[-1.,-9.,-2.],[-8.,-1.,-3.],[-2.,-4.,-7.]],requires_grad=True)
    assignment = hungarian_assignment(ell,4)
    assert assignment.tolist()==[1,0,2]
    costs = [sum(ell[i,p[i]].item()/4 for i in range(3)) for p in itertools.permutations(range(3))]
    info = pairing_diagnostics(ell,4,assignment)
    assert info['matched_cost']==pytest.approx(min(costs)/3)
    assert info['matched_cost'] < max(costs)/3
    assert info['pairing_gain']>0 and info['pairing_interaction_rms']>0
    assert assignment.dtype==torch.long and assignment.device==ell.device
    assert not assignment.requires_grad and ell.grad is None


def test_interaction_diagnostic_removes_row_column_offsets_and_singleton():
    rows = torch.tensor([-1.,-4.,-2.],dtype=torch.double)
    cols = torch.tensor([-2.,-1.,-3.],dtype=torch.double)
    ell = rows[:,None]+cols[None,:]
    info = pairing_diagnostics(ell,4,hungarian_assignment(ell,4))
    assert info['pairing_interaction_rms']==pytest.approx(0.,abs=1e-14)
    assert info['pairing_gain']==pytest.approx(0.,abs=1e-14)
    singleton = torch.tensor([[-123.]])
    a = hungarian_assignment(singleton,128)
    assert a.tolist()==[0]
    assert pairing_diagnostics(singleton,128,a)['pairing_gain']==0.


@pytest.mark.parametrize('ell',[torch.tensor([[float('nan')]]),torch.tensor([[float('inf')]]),
    torch.tensor([[float('-inf')]]),torch.zeros(2,3),torch.empty(0,0),torch.zeros(2)])
def test_invalid_matching_inputs(ell):
    with pytest.raises(ValueError):hungarian_assignment(ell,4)


@pytest.mark.parametrize('mode',['prior','low-pop-likelihood'])
@pytest.mark.parametrize('pairing',['random','hungarian'])
def test_matching_reuses_frozen_scoring_and_historical_private_rng(mode,pairing,monkeypatch):
    torch.manual_seed(17)
    s = ContinuousOLCO(config(cross_training=mode,latent_pairing=pairing),2,'cpu')
    X = s.sample_solutions()
    original_X = X.clone()
    bank = torch.randn(7,4,generator=s.rng(1,0))
    bank_hash = hashlib.sha256(bank.numpy().tobytes()).hexdigest()
    with torch.no_grad():ell=s._behavior.log_prob_matrix(X,bank)
    selected,_ = select_latents(ell,3,mode)
    expected = (torch.randperm(3,generator=s.rng(2,0)) if pairing=='random'
                else hungarian_assignment(ell[:,selected],4))
    old_score = s._behavior.log_prob_matrix
    calls=[]
    def score(*args):
        calls.append(1)
        return old_score(*args)
    monkeypatch.setattr(s._behavior,'log_prob_matrix',score)
    with torch.no_grad():
        for param in s.policy.parameters():param.add_(20.)
    rng = torch.get_rng_state().clone()
    U = s.training_latents(X,0)
    record=s.latent_records[-1]
    assert len(calls)==1
    assert record['candidate_bank_sha256']==bank_hash
    assert record['selected_columns']==selected.tolist()
    assert record['assignment']==expected.tolist()
    assert torch.equal(X,original_X) and torch.equal(rng,torch.get_rng_state())
    torch.testing.assert_close(U,bank[selected][expected],rtol=0,atol=0)
    expected_cost=(ell[:,selected].double()/4)[torch.arange(3),expected].mean().item()
    assert record['matched_cost']==pytest.approx(expected_cost)
    assert record['latent_pairing']==pairing


def test_cli_validation_and_random_names_preserved():
    with pytest.raises(ValueError):config(cross_training='none',latent_pairing='hungarian')
    with pytest.raises(ValueError):Config(latent_pairing='hungarian').validate()
    when=run_start_time()
    c=config(kl_reference='training')
    old='olco-pv-continuous-ar-d4-prior-klt_qubo4-t2-gen-i0-s0_'+when.strftime('%Y%m%d-%H%M%S-%f')
    assert run_directory_name(c,when)==old
    assert '-hung-' in run_directory_name(replace(c,latent_pairing='hungarian'),when)
