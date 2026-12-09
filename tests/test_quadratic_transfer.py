"""QACT: cube algebra, structural loss, stream isolation and runner behavior."""
import csv
from copy import deepcopy
from dataclasses import replace
import itertools
import math

import pytest
import torch

from conditional_transfer.improvement_teacher import SampledTeacherContext
from environment.runner import train as train_olco
from main_olco import Config
from quadratic_transfer import QACTConfig
from quadratic_transfer import strategy as qact_strategy
from quadratic_transfer.checkpoints import load_checkpoint
from quadratic_transfer.cli import main as qact_main
from quadratic_transfer.runner import qact_run_directory_name, train
from quadratic_transfer.structure import (MIXED_DIFFERENCE_COEFFICIENTS, VERTEX_FLIPS, CubeBank,
    cube_vertices, mixed_difference, sample_triples, structural_loss)
from utils.checkpoints import load_checkpoint as load_olco_checkpoint
from utils.logging_utils import EvaluationCounter
from utils.olco_utils import make_policy


def small(**overrides):
    settings = dict(n=5,epistasis=1,budget=24,batch_size=4,hidden=5,ppo_epochs=2,nll_epochs=2,
        classifier_steps=2,classifier_warmup_fe=4,classifier_batch_size=6,teacher_candidates=64,
        quadratic_bank_size=4,quadratic_cubes_per_step=2,sequential_kl_samples=3,device='cpu')
    settings.update(overrides)
    return QACTConfig(**settings)


def rows(path):
    with (path/'metrics.csv').open() as stream:
        return list(csv.DictReader(stream))


def generator(seed):
    return torch.Generator().manual_seed(seed)


def frozen_pair(n=6, seed=3):
    config = small(n=n,seed=seed)
    policy = make_policy(config,2,'cpu')
    reference = deepcopy(policy).eval().requires_grad_(False)
    return config,policy,reference


def build_bank(reference, size=6, mix=.5, chunk=64, seed=0):
    return CubeBank.build(reference,size,mix,chunk,mix_rng=generator(seed),uniform_rng=generator(seed+1),
                          policy_rng=generator(seed+2),triple_rng=generator(seed+3))


# 1. Cube vertices ---------------------------------------------------------------

def test_cube_vertices_flip_exactly_the_selected_bits_in_fixed_order():
    assert VERTEX_FLIPS==((0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1))
    assert MIXED_DIFFERENCE_COEFFICIENTS==(-1,1,1,1,-1,-1,-1,1)
    bases = torch.randint(0,2,(5,9),generator=generator(1))
    triples = sample_triples(5,9,generator(2))
    vertices = cube_vertices(bases,triples)
    assert vertices.shape==(5,8,9) and vertices.dtype==torch.long
    for c in range(5):
        assert len({tuple(v.tolist()) for v in vertices[c]})==8
        for v,flip in enumerate(VERTEX_FLIPS):
            expected = bases[c].clone()
            for position,bit in zip(triples[c].tolist(),flip):
                expected[position] ^= bit
            assert torch.equal(vertices[c,v],expected)


# 2. Distinct sampled indices -----------------------------------------------------

def test_triples_are_distinct_in_range_and_cover_all_variables():
    triples = sample_triples(2000,5,generator(4))
    assert triples.shape==(2000,3)
    assert all(len(set(row))==3 for row in triples.tolist())
    assert triples.min()>=0 and triples.max()<5 and set(triples.flatten().tolist())=={0,1,2,3,4}
    with pytest.raises(ValueError):
        sample_triples(1,2,generator(0))


# 3./4. Pseudo-Boolean algebra ---------------------------------------------------

def evaluate_on_cubes(function, n=7, cubes=20, seed=5):
    bases = torch.randint(0,2,(cubes,n),generator=generator(seed))
    triples = sample_triples(cubes,n,generator(seed+1))
    vertices = cube_vertices(bases,triples).double()
    return function(vertices),triples


@pytest.mark.parametrize('degree',[0,1,2])
def test_mixed_difference_vanishes_up_to_quadratic(degree):
    g = generator(degree)
    n = 7
    constant = torch.randn((),generator=g,dtype=torch.double)
    linear = torch.randn(n,generator=g,dtype=torch.double)*(degree>=1)
    quadratic = torch.randn(n,n,generator=g,dtype=torch.double)*(degree>=2)
    values,_ = evaluate_on_cubes(lambda x: constant+x@linear+torch.einsum('cvi,ij,cvj->cv',x,quadratic,x))
    difference = mixed_difference(values)
    assert difference.dtype==torch.float64
    torch.testing.assert_close(difference,torch.zeros_like(difference),rtol=0,atol=1e-10)


def test_mixed_difference_detects_cubic_term_on_the_selected_triple():
    n,coefficient = 7,2.5
    bases = torch.randint(0,2,(30,n),generator=generator(9))
    triples = sample_triples(30,n,generator(10))
    x = cube_vertices(bases,triples).double()
    quadratic = torch.randn(n,n,generator=generator(11),dtype=torch.double)
    cubic = coefficient*x.gather(2,triples[:,None,:].expand(-1,8,-1)).prod(-1)
    values = cubic+torch.einsum('cvi,ij,cvj->cv',x,quadratic,x)
    torch.testing.assert_close(mixed_difference(values).abs(),torch.full((30,),coefficient,dtype=torch.double))
    # A cubic term on a different triple is invisible to these cubes unless it shares all three bits.
    other = x[...,:3].prod(-1)
    shares = torch.tensor([set(t)=={0,1,2} for t in triples.tolist()])
    assert (mixed_difference(other).abs()>.5).eq(shares).all()


# 5./6./7. Structural loss on the policy -----------------------------------------

def test_identical_live_and_reference_give_exactly_zero_penalty():
    _,policy,reference = frozen_pair()
    bank = build_bank(reference)
    differences = bank.mixed_differences(policy,torch.arange(len(bank)),64)
    assert torch.equal(differences,torch.zeros_like(differences))
    assert structural_loss(differences).item()==0.


def test_structural_gradient_is_finite_nonzero_and_reference_stays_frozen():
    _,policy,reference = frozen_pair()
    bank = build_bank(reference)
    assert not bank.reference_log_probs.requires_grad and bank.reference_log_probs.dtype==torch.float64
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.add_(.3*torch.randn(parameter.shape,generator=generator(7)))
    reference_before = [p.clone() for p in reference.parameters()]
    loss = structural_loss(bank.mixed_differences(policy,torch.arange(len(bank)),64))
    assert loss.dtype==torch.float64 and loss.item()>0 and math.isfinite(loss.item())
    loss.backward()
    grads = [p.grad for p in policy.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum().item() for g in grads)>0
    assert all(p.grad is None and not p.requires_grad for p in reference.parameters())
    assert all(torch.equal(a,b) for a,b in zip(reference_before,reference.parameters()))
    assert next(policy.parameters()).dtype==torch.float32


def test_reference_cache_uses_normalized_joint_log_probabilities():
    _,_,reference = frozen_pair(n=4)
    bank = build_bank(reference,size=3)
    every = torch.tensor(list(itertools.product((0,1),repeat=4)))
    total = torch.logsumexp(reference.log_prob(every,every.new_empty(16,0).float()),0)
    torch.testing.assert_close(total,torch.zeros((),dtype=torch.float64),rtol=0,atol=1e-5)
    direct = reference.log_prob(bank.vertices.reshape(-1,4),torch.empty(24,0)).reshape(3,8)
    torch.testing.assert_close(bank.reference_log_probs,direct)


def test_chunked_structural_backward_matches_single_pass():
    from quadratic_transfer.trainer import _structural_backward
    _,policy,reference = frozen_pair()
    bank = build_bank(reference,size=6)
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.add_(.2*torch.randn(parameter.shape,generator=generator(8)))
    grads = []
    for chunk in (64,8):
        policy.zero_grad(set_to_none=True)
        _structural_backward(policy,bank,torch.tensor([0,2,3,5]),.7,chunk,4)
        grads.append([p.grad.clone() for p in policy.parameters()])
    for left,right in zip(*grads,strict=True):
        torch.testing.assert_close(left,right)


def test_bank_mixture_and_determinism():
    _,_,reference = frozen_pair()
    first,second = build_bank(reference,size=40,mix=.25,seed=4),build_bank(reference,size=40,mix=.25,seed=4)
    assert torch.equal(first.vertices,second.vertices) and torch.equal(first.triples,second.triples)
    assert torch.equal(first.reference_log_probs,second.reference_log_probs)
    assert 0<first.uniform.sum()<40
    assert build_bank(reference,size=8,mix=0.).uniform.sum()==0
    assert build_bank(reference,size=8,mix=1.).uniform.sum()==8


# Configuration --------------------------------------------------------------------

@pytest.mark.parametrize('overrides',[dict(n=2),dict(quadratic_coef=-1.),dict(quadratic_coef=float('nan')),
    dict(quadratic_coef=float('inf')),dict(quadratic_uniform_mix=1.5),dict(quadratic_bank_size=0),
    dict(quadratic_bank_size=2,quadratic_cubes_per_step=3),dict(quadratic_every=0),dict(nll_epochs=0),
    dict(sequential_kl_samples=-1),dict(latent_dim=4),dict(problem='nk'),dict(algorithm='classifier-ct-nll')])
def test_invalid_configuration_is_rejected(overrides):
    with pytest.raises(ValueError):
        small(**overrides).validate()


def test_defaults_match_the_benchmark_protocol():
    config = QACTConfig().validate()
    assert (config.problem,config.n,config.epistasis,config.instance,config.instance_source)==('qubo',128,5,'1','rl-eda')
    assert (config.budget,config.batch_size,config.hidden,config.latent_dim,config.ppo_epochs,config.nll_epochs)==(
        10000,10,20,0,50,50)
    assert (config.lr,config.ppo_clip,config.ppo_kl_coef,config.ppo_entropy_coef,config.grad_clip)==(.001,.2,1.,0.,10.)
    assert (config.teacher_candidates,config.transfer_samples,config.sequential_kl_samples)==(128,2,10)
    assert (config.quadratic_coef,config.quadratic_bank_size,config.quadratic_cubes_per_step,
            config.quadratic_uniform_mix,config.quadratic_every)==(.01,16,4,.2,1)
    assert config.teacher_audit is False and config.sequential_teacher=='classifier'
    name = qact_run_directory_name(config)
    assert name.startswith('qact-classifier-q0.01-') and '_qubo128-t5-puboi-i1-s0_' in name


# 8./14. Oracle accounting and smoke ---------------------------------------------

def test_small_qubo_smoke_has_finite_losses_and_no_extra_oracle_calls(tmp_path,monkeypatch):
    calls = []
    evaluate = EvaluationCounter.evaluate
    def counted(counter,X):
        calls.append(len(X))
        return evaluate(counter,X)
    monkeypatch.setattr(EvaluationCounter,'evaluate',counted)
    oracle = []
    from benchmarks.qubo import QUBO
    raw = QUBO.evaluate
    monkeypatch.setattr(QUBO,'evaluate',lambda self,X: oracle.append(len(X)) or raw(self,X))
    config = small(budget=40,sequential_teacher='empirical',out=str(tmp_path/'run'))
    result = train(config)
    assert sum(calls)==sum(oracle)==result['fe']==result['objective_evaluations']==40
    data = rows(tmp_path/'run')
    active = [row for row in data if row['teacher_status']=='active']
    assert active
    for row in data:
        assert int(row['quadratic_extra_oracle_evaluations'])==0
        assert all(math.isfinite(float(row[key])) for key in ('policy_loss','grad_norm','kl'))
    for row in active:
        assert int(row['quadratic_active_steps'])==2 and int(row['sequential_nll_updates'])==2
        for key in ('quadratic_loss','quadratic_mixed_diff_rms','sequential_nll_kl_after','transfer_nll_after'):
            assert math.isfinite(float(row[key]))
        assert int(row['quadratic_extra_likelihood_evaluations'])==2*2*8+4*4*8


def test_quadratic_every_changes_the_active_step_count(tmp_path):
    result = train(small(nll_epochs=5,quadratic_every=2,sequential_teacher='empirical',out=str(tmp_path/'run')))
    active = [row for row in rows(tmp_path/'run') if row['teacher_status']=='active']
    assert active and all(int(row['quadratic_active_steps'])==3 for row in active)
    assert result['structural_schedule'].startswith('every 2 NLL epoch')


# 9. lambda_Q = 0 equivalence ------------------------------------------------------

@pytest.mark.parametrize('teacher',['classifier','empirical'])
def test_zero_lambda_without_nll_kl_reproduces_sequential_ct_nll(tmp_path,monkeypatch,teacher):
    def forbidden(*args,**kwargs):
        raise AssertionError('lambda_Q=0 must not build a structural bank')
    monkeypatch.setattr(CubeBank,'build',classmethod(forbidden))
    common = dict(n=6,epistasis=1,budget=28,batch_size=4,hidden=5,ppo_epochs=3,classifier_steps=2,
        classifier_warmup_fe=4,classifier_batch_size=6,teacher_candidates=32,sequential_teacher=teacher,
        teacher_audit=False,device='cpu')
    reference = train_olco(Config(algorithm='sequential-ct-nll',out=str(tmp_path/'olco'),**common))
    qact = train(QACTConfig(quadratic_coef=0.,sequential_kl_samples=0,nll_epochs=3,out=str(tmp_path/'qact'),**common))
    assert qact['best_solution']==reference['best_solution']
    assert qact['generator_updates']==reference['generator_updates']
    expected,_ = load_olco_checkpoint(tmp_path/'olco'/'checkpoint.pt')
    actual,_ = load_checkpoint(tmp_path/'qact'/'checkpoint.pt')
    for left,right in zip(expected.parameters(),actual.parameters(),strict=True):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
    left,right = rows(tmp_path/'olco'),rows(tmp_path/'qact')
    assert any(row['teacher_status']=='active' for row in left)
    for a,b in zip(left,right,strict=True):
        for key in ('fe','best','mean_reward','teacher_status','transfer_nll_after','grad_norm','policy_loss'):
            assert a[key]==b[key]


def test_structural_term_leaves_original_streams_untouched(tmp_path,monkeypatch):
    sample = SampledTeacherContext.sample_indices
    def recorder(store):
        def record(panel,count,rng):
            indices = sample(panel,count,rng)
            store.append((panel.pool.clone(),indices.clone()))
            return indices
        return record
    draws = {}
    for coef in (0.,.5):
        draws[coef] = []
        with monkeypatch.context() as patch:
            patch.setattr(SampledTeacherContext,'sample_indices',recorder(draws[coef]))
            train(small(quadratic_coef=coef,sequential_teacher='empirical',budget=12,
                        out=str(tmp_path/f'run{coef}')))
    # The first active round starts from identical post-PPO weights, so the panel
    # and every endpoint draw (stream 33) must match whether or not lambda_Q > 0.
    epochs = small().nll_epochs
    assert len(draws[0.])>=epochs and len(draws[.5])>=epochs
    for (pool_off,indices_off),(pool_on,indices_on) in zip(draws[0.][:epochs],draws[.5][:epochs]):
        assert torch.equal(pool_off,pool_on) and torch.equal(indices_off,indices_on)


# 10. Determinism --------------------------------------------------------------------

def test_matched_seeds_are_deterministic(tmp_path):
    first = train(small(out=str(tmp_path/'a')))
    second = train(small(out=str(tmp_path/'b')))
    assert first['best_solution']==second['best_solution']
    ignore = {'elapsed'}
    for a,b in zip(rows(tmp_path/'a'),rows(tmp_path/'b'),strict=True):
        assert {k:v for k,v in a.items() if k not in ignore}=={k:v for k,v in b.items() if k not in ignore}
    third = train(small(seed=1,out=str(tmp_path/'c')))
    assert rows(tmp_path/'c')[-1]['policy_loss']!=rows(tmp_path/'a')[-1]['policy_loss'] or \
        third['best_solution']!=first['best_solution']


# 11. No valid anchors ---------------------------------------------------------------

def test_no_valid_anchors_skips_nll_and_structure(tmp_path,monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('no anchors: no bank')
    monkeypatch.setattr(CubeBank,'build',classmethod(forbidden))
    config = small(sequential_teacher='empirical',transfer_delta=1e9,classifier_margin_schedule='fixed',
                   out=str(tmp_path/'run'))
    result = train(config)
    data = rows(tmp_path/'run')
    assert result['fe']==24 and {row['teacher_status'] for row in data}=={'no-valid-teacher'}
    for row in data:
        assert int(row['sequential_nll_updates'])==0 and int(row['sequential_ppo_updates'])==2
        assert int(row['quadratic_active_steps'])==0 and row['quadratic_loss']==''
        assert int(row['generator_updates'])%2==0


# 12. Checkpoint resume ----------------------------------------------------------

def test_resume_reproduces_uninterrupted_run(tmp_path,monkeypatch):
    import environment.continuous_runner as runner
    config = small(budget=21,save_every=2,out=str(tmp_path/'reference'))
    reference = train(config)
    save = runner.save_checkpoint
    def interrupt(path,payload):
        save(path,payload)
        if payload['step']==2:
            raise InterruptedError('test interruption after checkpoint')
    with monkeypatch.context() as patch:
        patch.setattr(runner,'save_checkpoint',interrupt)
        with pytest.raises(InterruptedError):
            train(replace(config,out=str(tmp_path/'interrupted')))
    _,payload = load_checkpoint(tmp_path/'interrupted'/'checkpoint.pt')
    assert isinstance(payload['resolved_config'],QACTConfig)
    resumed = train(replace(config,out=str(tmp_path/'resumed')),payload)
    assert resumed['best_solution']==reference['best_solution']
    assert resumed['generator_updates']==reference['generator_updates']
    expected,_ = load_checkpoint(tmp_path/'reference'/'checkpoint.pt')
    actual,_ = load_checkpoint(tmp_path/'resumed'/'checkpoint.pt')
    for left,right in zip(expected.parameters(),actual.parameters(),strict=True):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
    with pytest.raises(ValueError):
        load_olco_checkpoint(tmp_path/'reference'/'checkpoint.pt')


def test_cli_runs_and_resumes(tmp_path):
    common = ['--n','6','--epistasis','1','--batch-size','4','--hidden','5','--ppo-epochs','2',
              '--nll-epochs','2','--classifier-steps','2','--classifier-warmup-fe','4',
              '--teacher-candidates','16','--quadratic-bank-size','4','--quadratic-cubes-per-step','2',
              '--device','cpu']
    result = qact_main([*common,'--budget','8','--save-every','1','--out',str(tmp_path/'cli')])
    assert result['algorithm']=='qact' and result['fe']==8
    with pytest.raises(SystemExit):
        qact_main(['--resume',str(tmp_path/'cli'/'checkpoint.pt'),'--quadratic-coef','1','--out',str(tmp_path/'x')])


# 13. CPU and CUDA -------------------------------------------------------------------

@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason='CUDA unavailable'))])
def test_device_compatibility(tmp_path,device):
    result = train(small(device=device,sequential_teacher='empirical',out=str(tmp_path/device)))
    active = [row for row in rows(tmp_path/device) if row['teacher_status']=='active']
    assert result['fe']==24 and active
    assert all(math.isfinite(float(row['quadratic_loss'])) for row in active)
    _,policy,reference = frozen_pair()
    policy,reference = policy.to(device),reference.to(device)
    bank = CubeBank.build(reference,4,.5,64,mix_rng=generator(0),uniform_rng=generator(1),
        policy_rng=torch.Generator(device=device).manual_seed(2),triple_rng=generator(3))
    assert bank.vertices.device.type==device and bank.reference_log_probs.device.type==device
    assert structural_loss(bank.mixed_differences(policy,torch.arange(4),64)).item()==0.
