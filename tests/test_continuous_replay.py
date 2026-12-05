import csv
import math
from dataclasses import replace
from itertools import product

import pytest
import torch

from legacy.latent.strategy import ContinuousOLCO
from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.elite_replay import EliteReplayBuffer
from utils.olco_utils import make_policy
from legacy.replay import PreferenceReplay,ReplayContext,joint_log_prob_matrix


def test_top_replay_view_uses_fitness_and_lexicographic_ties():
    solutions = torch.tensor([[0,0,0],[0,1,0],[0,0,1],[1,1,1],[0,0,0]])
    rewards = torch.tensor([9.,8.,8.,1.,10.])
    latents = torch.zeros((len(solutions),1))
    top = EliteReplayBuffer(4,2,64,selection='top')
    diverse = EliteReplayBuffer(4,2,1,selection='diverse')
    assert top.select_elites()==()
    for buffer in (top,diverse):
        buffer.add(solutions,rewards,latents,0)
    assert len(top)==4
    assert [entry['solution'].tolist() for entry in top.select_elites()]==[[0,0,0],[0,0,1]]
    assert [entry['fitness'] for entry in top.select_elites()]==[9.,8.]
    assert [entry['solution'].tolist() for entry in diverse.select_elites()]==[[0,0,0],[1,1,1]]
    previous = top.select_elites()
    top.add(solutions[:1],torch.tensor([99.]),latents[:1],1)
    assert top.select_elites() is previous
    top.add(torch.tensor([[1,0,0]]),torch.tensor([11.]),latents[:1],1)
    assert len(top)==4 and top.select_elites() is not previous
    assert [entry['fitness'] for entry in top.select_elites()]==[11.,9.]
    assert all(entry['fitness']!=1. for entry in top.state_dict()['entries'])
    restored = EliteReplayBuffer(4,2,64,selection='top')
    restored.load_state_dict(top.state_dict())
    assert [entry['solution'].tolist() for entry in restored.select_elites()]==[[1,0,0],[0,0,0]]
    with pytest.raises(ValueError,match='selection mismatch'):
        diverse.load_state_dict(top.state_dict())


def config(**kwargs):
    base = Config(objective='continuous-posterior-ppo-replay',n=4,latent_dim=2,hidden=8,layers=1,
                  embedding_dim=4,likelihood_chunk_size=2,ppo_uniform_mix=.005,
                  replay_pool_size=8,replay_capacity=4,replay_topk=2,replay_batch_size=5,
                  replay_latent_candidates=3,device='cpu')
    return replace(base,**kwargs).validate()


def seeded(seed=7):
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize('context', ['generation','posterior'])
def test_preference_only_skips_ppo_and_updates_only_with_valid_pairs(monkeypatch,context):
    import legacy.posterior_ppo

    def unexpected(*args,**kwargs):
        pytest.fail('Preference-only run evaluated the fresh PPO surrogate')

    monkeypatch.setattr(legacy.posterior_ppo,'per_bit_surrogate_loss',unexpected)
    cfg = config(replay_variant='preference-transfer',fresh_ppo_coef=0.,replay_coef=1.,
                 fresh_latent=context,ppo_epochs=2,batch_size=4,posterior_mh_steps=1,
                 posterior_refresh_every=1)
    strategy = ContinuousOLCO(cfg,2,'cpu')
    initial = {key:value.clone() for key,value in strategy.policy.state_dict().items()}
    X = strategy.sample_solutions()
    empty = strategy.updateDistribution(X,torch.full((4,),10.))
    assert empty['generator_updates']==0 and empty['fresh_policy_loss'] is None
    assert empty['policy_loss']==0 and len(strategy.replay_buffer)>0
    assert not strategy.optimizer.state
    for key,value in strategy.policy.state_dict().items():
        torch.testing.assert_close(value,initial[key],rtol=0,atol=0)
    X = strategy.sample_solutions()
    result = strategy.updateDistribution(X,torch.zeros(4))
    assert result['replay_valid_pairs']==4 and result['generator_updates']==2
    assert result['posterior_proposals']==(8 if context=='posterior' else 0)
    assert result['fresh_policy_loss'] is None and 'ppo_actor_loss' not in result
    assert result['policy_loss']==result['replay_loss_weighted']==result['replay_preference_loss_after']
    assert any(not torch.equal(value,initial[key]) for key,value in strategy.policy.state_dict().items())
    X = strategy.sample_solutions()
    no_winners = strategy.updateDistribution(X,torch.full((4,),20.))
    assert no_winners['replay_valid_pairs']==0 and no_winners['generator_updates']==2


def test_preference_only_requires_preference_replay_and_positive_replay_coef():
    with pytest.raises(ValueError,match='continuous preference-transfer'):
        config(replay_variant='baseline',fresh_ppo_coef=0.)
    with pytest.raises(ValueError,match='positive replay-coef'):
        config(replay_variant='preference-transfer',fresh_ppo_coef=0.,replay_coef=0.)


def test_balanced_rectangular_assignment_has_uniform_marginals_and_uses_joint_cost():
    cfg = config(replay_variant='balanced')
    policy = make_policy(cfg,2).double()
    with torch.no_grad():
        policy.latent_weight.copy_(torch.tensor([[.2,.4],[-.5,.4],[-.4,.2],[.1,.3]]))
    x = torch.tensor([[0,0,1,1],[0,1,0,1]])
    context = ReplayContext.prepare(policy,x,torch.tensor([10.,500.]),cfg,seeded())
    plan = context.assignment/len(x)
    torch.testing.assert_close(plan.sum(1),plan.new_full((2,),.5),atol=1e-5,rtol=0)
    torch.testing.assert_close(plan.sum(0),plan.new_full((3,),1/3),atol=1e-5,rtol=0)
    # For the entropic optimum, log(plan)+NLL/epsilon is the sum of row and column potentials.
    log_kernel_correction = plan.log()-joint_log_prob_matrix(policy,x,context.bank)/cfg.replay_ot_eps
    differences = log_kernel_correction[0]-log_kernel_correction[1]
    torch.testing.assert_close(differences,differences[0].expand_as(differences))


def test_preference_uses_only_strict_winners_and_joint_margin():
    cfg = config(replay_variant='preference-transfer')
    old = make_policy(cfg,2).double().requires_grad_(False)
    live = make_policy(cfg,2).double()
    live.load_state_dict(old.state_dict())
    x = torch.tensor([[0,0,0,0],[0,1,0,0],[0,0,1,0]])
    rewards = torch.tensor([1.,3.,5.])
    elites = ({'solution':x[0], 'fitness':1.}, {'solution':x[2], 'fitness':3.})
    context = PreferenceReplay.prepare(x,rewards,elites,10.,seeded())
    assert context.rows.tolist()==[0] and context.fitness_gap.tolist()==[2.]
    assert PreferenceReplay.prepare(x,rewards+2,elites,10.,seeded()) is None
    z = torch.tensor([[1.,2.],[3.,4.],[5.,6.]],dtype=torch.double)
    context.refresh(old,z)
    assert context.loss(live).item()==pytest.approx(math.log(2)/cfg.n)
    with torch.no_grad():
        live.latent_weight.add_(.2)
    context.refresh(old,z+1)
    pref = (live.log_prob(x[2:3],z[:1]+1)-old.log_prob(x[2:3],z[:1]+1)
            -live.log_prob(x[:1],z[:1]+1)+old.log_prob(x[:1],z[:1]+1))
    torch.testing.assert_close(context.loss(live),-torch.nn.functional.logsigmoid(pref).mean()/cfg.n)


@pytest.mark.parametrize('variant',[
    'latent-off','balanced','preference-transfer','fresh-generation','replay-generation',
    'both-generation','replay-only',
])
def test_replay_variant_end_to_end(variant,tmp_path):
    out = tmp_path/variant
    cfg = config(out=str(out),budget=7,batch_size=3,ppo_epochs=50,replay_variant=variant)
    summary = train(cfg)
    assert summary['fe']==summary['objective_evaluations']==7
    assert summary['generator_updates']==(100 if variant=='replay-only' else 150)
    policy,payload = load_checkpoint(out/'checkpoint.pt')
    assert payload['resolved_config'].replay_variant==variant
    assert payload['policy_metadata']['replay_variant']==variant
    with (out/'metrics.csv').open() as stream:
        first,*later = csv.DictReader(stream)
    assert first['replay_enabled']=='False'
    if variant=='latent-off':
        assert summary['posterior_proposals']==0 and summary['posterior_latent_l2']==0
        assert not policy.latent_weight.requires_grad and not policy.latent_weight.count_nonzero()
        assert all(not entry['generation_latent'].count_nonzero() for entry in payload['replay_buffer']['entries'])
    elif variant=='balanced':
        assert all(float(row['replay_ot_marginal_error'])<=1e-5 for row in later)
    elif variant=='fresh-generation':
        assert summary['posterior_proposals']==0 and summary['posterior_latent_l2']==0
        assert policy.latent_weight.requires_grad and policy.latent_weight.count_nonzero()
        assert all(float(row['replay_latent_ess'])>1 for row in later)
    elif variant in ('replay-generation','both-generation'):
        if variant=='both-generation':
            assert summary['posterior_proposals']==0 and summary['posterior_latent_l2']==0
            assert policy.latent_weight.requires_grad and policy.latent_weight.count_nonzero()
        else:
            assert summary['posterior_proposals']>0 and summary['posterior_latent_l2']>0
        assert all(float(row['replay_latent_ess'])==1 for row in later)
    elif variant=='replay-only':
        assert int(first['generator_updates'])==0
        assert [int(row['generator_updates']) for row in later]==[50,100]
        assert all(not row['fresh_policy_loss'] and not row['kl'] and int(row['posterior_proposals'])==0
                   for row in (first,*later))
        assert all(float(row['policy_loss'])==float(row['replay_loss_weighted'])
                   and float(row['replay_latent_ess'])>1 for row in later)
    else:
        assert all(0<=int(row['replay_valid_pairs'])<=size for row,size in zip(later,(3,1)))
        assert all(not row['replay_nll_after'] for row in later)


def test_generation_replay_keeps_sampled_rows_paired_with_saved_latents():
    cfg = config(replay_variant='replay-generation')
    policy = make_policy(cfg,2)
    buffer = EliteReplayBuffer(4,4,2)
    x = torch.tensor([[0,1,0,1],[1,0,1,0]])
    z = torch.tensor([[1.,2.],[3.,4.]])
    buffer.add(x,torch.tensor([10.,20.]),z,0)
    baseline = buffer.sample(5,10.,seeded())
    replay_x,rewards,ess,latents = buffer.sample(5,10.,seeded(),include_latents=True)
    torch.testing.assert_close(replay_x,baseline[0])
    torch.testing.assert_close(rewards,baseline[1])
    assert ess==baseline[2]
    torch.testing.assert_close(latents,z[replay_x[:,0]])
    context = ReplayContext.prepare(policy,replay_x,rewards,cfg,generation_latents=latents)
    assert context.assignment is None
    torch.testing.assert_close(context.loss(policy,None),-policy.log_prob(replay_x,latents).mean()/cfg.n)


def test_preference_transfer_at_generation_latent(tmp_path,monkeypatch):
    from legacy.posterior_ppo import PosteriorChain

    sampled_latents = []
    refreshed = []
    sample = ContinuousOLCO.sample_solutions
    refresh = PreferenceReplay.refresh

    def sample_and_record(strategy,count):
        endpoints = sample(strategy,count)
        sampled_latents.append(strategy._rollout[1].clone())
        return endpoints

    def reject_mh(*args):
        pytest.fail('Generation latent training must skip posterior MH')

    def check_refresh(context,behavior,latent):
        torch.testing.assert_close(latent,sampled_latents[-1],rtol=0,atol=0)
        refresh(context,behavior,latent)
        torch.testing.assert_close(context.latent,latent[context.rows],rtol=0,atol=0)
        refreshed.append(len(context.rows))

    monkeypatch.setattr(ContinuousOLCO,'sample_solutions',sample_and_record)
    monkeypatch.setattr(PosteriorChain,'advance',reject_mh)
    monkeypatch.setattr(PreferenceReplay,'refresh',check_refresh)
    out = tmp_path/'generation-preference'
    cfg = config(replay_variant='preference-transfer',fresh_latent='generation',
                 budget=11,batch_size=3,ppo_epochs=2,out=str(out))
    summary = train(cfg)
    assert refreshed and summary['posterior_proposals']==0 and summary['posterior_latent_l2']==0
    assert summary['fe']==summary['objective_evaluations']==11 and summary['generator_updates']==8
    _,payload = load_checkpoint(out/'checkpoint.pt')
    assert payload['fresh_training_context']=='generation'
    assert payload['resolved_config'].fresh_latent=='generation'
    assert payload['resolved_config'].replay_variant=='preference-transfer'
    assert not replace(cfg,fresh_latent='posterior').validate().fresh_generation_latent
    assert not replace(cfg,fresh_latent='auto').validate().fresh_generation_latent


def test_dedup_and_elite_selection_keep_top_fitness_and_break_ties_deterministically():
    x = torch.tensor([[0,0,0],[0,0,1],[1,0,1],[1,1,0],[1,1,1],[0,1,0]])
    fitness = torch.tensor([10.,9.,1.,6.,6.,-2.],dtype=torch.double)
    z = torch.arange(12,dtype=torch.double).reshape(-1,2)
    buffer = EliteReplayBuffer(5,4,2)
    reversed_buffer = EliteReplayBuffer(5,4,2)
    buffer.add(x,fitness,z,0)
    reversed_buffer.add(x.flip(0),fitness.flip(0),z.flip(0),0)
    # 110 and 111 first tie on Hamming distance and fitness. The smaller key
    # wins. Of the remaining distance-one entries, 111 has higher fitness.
    expected = [[0,0,0],[0,0,1],[1,1,0],[1,1,1]]
    assert [entry['solution'].tolist() for entry in buffer.select_elites()]==expected
    assert [entry['solution'].tolist() for entry in reversed_buffer.select_elites()]==expected
    before = buffer.sample(20,200.,seeded())
    buffer.add(x[:1].expand(9,-1),fitness[:1].expand(9),z[:1].expand(9,-1),1)
    after = buffer.sample(20,200.,seeded())
    assert len(buffer)==5 and len(after[0])==20
    assert len(torch.unique(after[0],dim=0))<=4
    for a,b in zip(before[:2],after[:2]):
        torch.testing.assert_close(a,b)
    assert before[2]==after[2]
    assert buffer.select_elites()[0]['round_found']==0


def test_frozen_joint_assignment_and_sampled_loss_gradient_match_full_expectation(monkeypatch):
    cfg = config()
    torch.manual_seed(3)
    old = make_policy(cfg,2).double()
    policy = make_policy(cfg,2).double()
    x = torch.tensor([[0,0,1,1],[0,1,0,1]])
    context = ReplayContext.prepare(old,x,torch.tensor([10.,500.]),cfg,seeded())
    old_scores = joint_log_prob_matrix(old,x,context.bank)
    expected_assignment = old_scores.softmax(dim=1)
    torch.testing.assert_close(context.assignment,expected_assignment)
    torch.testing.assert_close(context.assignment.sum(1),torch.ones(2,dtype=torch.double))
    assert not context.assignment.requires_grad and context.assignment.dtype==torch.double

    sampled = 0.
    assignment = context.assignment
    for left,right in product(range(3),repeat=2):
        monkeypatch.setattr(torch,'multinomial',lambda *a,**k:torch.tensor([[left],[right]]))
        sampled = sampled+assignment[0,left]*assignment[1,right]*context.loss(policy,seeded())
    live_scores = joint_log_prob_matrix(policy,x,context.bank)
    exact = -(assignment*live_scores).sum(1).mean()/cfg.n
    torch.testing.assert_close(sampled,exact)
    for a,b in zip(torch.autograd.grad(sampled,tuple(policy.parameters())),
                   torch.autograd.grad(exact,tuple(policy.parameters()))):
        torch.testing.assert_close(a,b)
    global_rng = torch.random.get_rng_state()
    local_rng = seeded()
    local_state = local_rng.get_state()
    diagnostics = context.diagnostics(policy)
    assert diagnostics['replay_nll_after']==pytest.approx(exact.item())
    assert torch.equal(torch.random.get_rng_state(),global_rng)
    assert torch.equal(local_rng.get_state(),local_state)

    # Jensen's bound adds KL(a || uniform) to the expected conditional NLL.
    correction = (assignment*(assignment.log()+math.log(len(context.bank)))).sum(1)
    old_bound = -(assignment*old_scores).sum(1)+correction
    torch.testing.assert_close(old_bound,-old_scores.logsumexp(1)+math.log(len(context.bank)))
    live_bound = -(assignment*live_scores).sum(1)+correction
    assert (live_bound>=-live_scores.logsumexp(1)+math.log(len(context.bank))-1e-9).all()


def test_past_only_with_replay_rounds_and_partial_population(tmp_path,monkeypatch):
    original_sample = EliteReplayBuffer.sample
    original_add = EliteReplayBuffer.add
    added = []
    replay_rounds = []

    def sample(buffer,*args):
        seen_rounds = {entry['round_found'] for entry in buffer.select_elites()}
        assert seen_rounds and max(seen_rounds)<len(added)
        replay_rounds.append(len(added))
        return original_sample(buffer,*args)

    def add(buffer,solutions,rewards,z,round_id):
        assert round_id==len(added)
        added.append(len(solutions))
        return original_add(buffer,solutions,rewards,z,round_id)

    monkeypatch.setattr(EliteReplayBuffer,'sample',sample)
    monkeypatch.setattr(EliteReplayBuffer,'add',add)
    out = tmp_path/'replay'
    summary = train(config(out=str(out),budget=7,batch_size=3,ppo_epochs=50))
    assert added==[3,3,1] and replay_rounds==[1,2]
    assert summary['fe']==summary['objective_evaluations']==7 and summary['generator_updates']==150
    assert summary['advantage_std']==0
    with (out/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r['replay_enabled'] for r in rows]==['False','True','True']
    assert [int(r['replay_batch_size']) for r in rows]==[0,5,5]
    for row in rows:
        assert float(row['policy_loss'])==pytest.approx(float(row['fresh_policy_loss'])+float(row['replay_loss_weighted']))
    policy,payload = load_checkpoint(out/'checkpoint.pt')
    assert policy.uniform_mix==.005 and payload['posterior_population']==3
    assert all(int(v['step'])==50 for v in payload['generator_optimizer']['state'].values())
    assert len(payload['replay_buffer']['entries'])>payload['resolved_config'].replay_capacity
    saved = payload['replay_buffer']
    buffer = EliteReplayBuffer(saved['pool_size'],saved['capacity'],saved['topk'])
    buffer.load_state_dict(saved)
    original = EliteReplayBuffer(saved['pool_size'],saved['capacity'],saved['topk'])
    for entry in saved['entries']:
        original_add(original,entry['solution'][None],torch.tensor([entry['fitness']],dtype=torch.double),
                     entry['generation_latent'][None],entry['round_found'])
    for a,b in zip(buffer.select_elites(),original.select_elites()):
        torch.testing.assert_close(a['solution'],b['solution'])
        assert a['fitness']==b['fitness'] and a['round_found']==b['round_found']
    a,b = buffer.sample(10,200.,seeded()),original.sample(10,200.,seeded())
    torch.testing.assert_close(a[0],b[0])
    torch.testing.assert_close(a[1],b[1])
    assert a[2]==b[2]


def test_zero_replay_exactly_matches_existing_ppo_rollouts_and_updates(monkeypatch):
    cfg = config(ppo_epochs=6,batch_size=3,replay_coef=0.)
    original_rng = ContinuousOLCO.rng

    def rng(self,stream,epoch):
        assert stream not in (21,22,23)
        return original_rng(self,stream,epoch)

    monkeypatch.setattr(ContinuousOLCO,'rng',rng)

    def run(c):
        torch.manual_seed(9)
        strategy = ContinuousOLCO(c,2,'cpu')
        endpoints,losses = [],[]
        for size in (3,3,1):
            x = strategy.sample_solutions(size)
            endpoints.append(x.clone())
            losses.append(strategy.updateDistribution(x,x.sum(1).double())['policy_loss'])
        return endpoints,losses,strategy.policy.state_dict(),torch.random.get_rng_state()

    a,b = run(cfg),run(replace(cfg,objective='continuous-posterior-ppo'))
    assert a[1]==b[1]
    for x,y in zip(a[0],b[0]):
        assert torch.equal(x,y)
    assert all(torch.equal(a[2][key],b[2][key]) for key in a[2])
    assert torch.equal(a[3],b[3])
