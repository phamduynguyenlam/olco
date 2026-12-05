import random
import pickle
import sqlite3

import pytest
import torch

from benchmark_functions.nasbench101 import ACTION_SIZES, EDGE_ROWS, EDGE_COLS, INDEX_FORMAT, NASBench101, architecture_hash
from main_olco import Config
from utils.elite_replay import EliteReplayBuffer
from utils.loss import per_bit_surrogate_loss
from utils.olco_utils import make_policy


def encoded(edges=(), operations=(0,0,0,0,0)):
    return [int(edge in edges) for edge in zip(EDGE_ROWS,EDGE_COLS,strict=True)]+list(operations)


def test_graph_validity_pruning_and_operation_labels(tmp_path):
    path = tmp_path/'fixture.sqlite3'
    direct = encoded([(0,6)])
    pruned = encoded([(0,6),(1,2)],(2,2,2,2,2))
    chain = [(0,1),(1,6)]
    op1 = encoded(chain,(0,0,0,0,0))
    op2 = encoded(chain,(1,0,0,0,0))
    assert architecture_hash(direct)==architecture_hash(pruned)
    assert architecture_hash(op1)!=architecture_hash(op2)
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE metadata(key TEXT, value TEXT)')
        db.execute("INSERT INTO metadata VALUES ('format',?)",(INDEX_FORMAT,))
        db.execute('CREATE TABLE scores(digest TEXT, validation REAL)')
        db.executemany('INSERT INTO scores VALUES (?,?)',[(architecture_hash(direct),.8),(architecture_hash(op1),.9)]*3)
    benchmark = NASBench101(path)
    too_many = encoded(list(zip(EDGE_ROWS,EDGE_COLS,strict=True))[:10])
    batch = torch.tensor([direct, pruned, op1, encoded(), too_many])
    torch.testing.assert_close(benchmark.evaluate(batch),torch.tensor([.8,.8,.9,0.,0.]))
    assert benchmark.last_invalid==2
    with pytest.raises(ValueError,match='missing from the index'):
        benchmark.evaluate(torch.tensor([op2]))
    batch[0,0] = 2
    with pytest.raises(ValueError,match='edges must be binary'):
        benchmark.evaluate(batch)


def test_repeat_draws_are_per_valid_attempt_seeded_and_pickleable(tmp_path):
    path = tmp_path/'repeats.sqlite3'
    valid = encoded([(0,6)])
    scores = [.7,.8,.95]
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE metadata(key TEXT, value TEXT)')
        db.execute("INSERT INTO metadata VALUES ('format',?)",(INDEX_FORMAT,))
        db.execute('CREATE TABLE scores(digest TEXT, validation REAL)')
        db.executemany('INSERT INTO scores VALUES (?,?)',[(architecture_hash(valid),s) for s in scores])
    benchmark = NASBench101(path,seed=42)
    reference = random.Random(42)
    global_state = random.getstate()
    batch = torch.tensor([encoded(),valid,valid,valid])
    expected = torch.tensor([0.,*(reference.choice(scores) for _ in range(3))])
    torch.testing.assert_close(benchmark.evaluate(batch),expected,rtol=0,atol=0)
    assert benchmark.last_invalid==1 and random.getstate()==global_state
    restored = pickle.loads(pickle.dumps(benchmark))
    expected = torch.tensor([0.,*(reference.choice(scores) for _ in range(3))])
    torch.testing.assert_close(restored.evaluate(batch),expected,rtol=0,atol=0)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE metadata SET value='olco-nasbench101-v1'")
    with pytest.raises(ValueError,match='per-repeat index'):
        NASBench101(path)


@pytest.mark.parametrize('uniform', [0.,.005])
def test_mixed_action_support_sampling_scoring_and_gradients(uniform):
    kwargs = dict(hidden=5,layers=1,latent_dim=2)
    cfg = Config(problem='nasbench101',n=26,objective='continuous-posterior-ppo',
                 ppo_uniform_mix=uniform,**kwargs)
    if uniform:
        cfg.validate()
    policy = make_policy(cfg,3)
    z = torch.randn(32,2)
    x,observed = policy.sample(z,return_action_log_probs=True)
    logs = policy.action_logits(x,z).log_softmax(-1)
    assert torch.isneginf(logs[:,:21,2]).all() and torch.isfinite(logs[:,21:]).all()
    assert (x[:,:21]<2).all() and (x[:,21:]==2).any()
    torch.testing.assert_close(observed,logs.gather(-1,x.unsqueeze(-1)).squeeze(-1))
    old = logs.detach().clone()
    with torch.no_grad():
        policy.backbone.net[-1].bias[:,0].add_(.2)
    logs = policy.action_logits(x,z).log_softmax(-1)
    loss,stats = per_bit_surrogate_loss(logs,old,old,x,torch.linspace(-1,1,len(x)),
        ratio_reference='training',kl_reference='training',kl_coef=1.,entropy_coef=.1,
        clipping=True,clip_epsilon=.2)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(stats['kl']) and stats['kl']>0
    assert all(torch.isfinite(param.grad).all() for param in policy.parameters())
    assert policy.backbone.net[-1].bias.grad[21:,2].abs().sum()>0
    assert not policy.backbone.net[-1].bias.grad[:21,2].any()


def test_mixed_replay_state_and_validation():
    row = torch.tensor([encoded([(0,6)],(2,2,0,2,0))])
    buffer = EliteReplayBuffer(4,4,2,action_sizes=ACTION_SIZES)
    buffer.add(row,torch.ones(1),torch.zeros(1,2),0)
    restored = EliteReplayBuffer(4,4,2,action_sizes=ACTION_SIZES)
    restored.load_state_dict(buffer.state_dict())
    assert torch.equal(restored.select_elites()[0]['solution'],row[0])
    with pytest.raises(ValueError,match='categorical actions'):
        EliteReplayBuffer(4,4,2).add(row,torch.ones(1),torch.zeros(1,2),0)
    with pytest.raises(ValueError,match='continuous-ar'):
        Config(problem='nasbench101',n=26).validate()
