import itertools
import numpy as np
import torch
import json
import csv
import hashlib
import pytest
from pathlib import Path
from benchmarks import QUBO, NK
from benchmarks.loaders import load_nk, load_qubo, make_benchmark, read_puboi_txt, format_puboi_txt
from main_olco import Config


@pytest.mark.parametrize(('legacy_module','kind'),[
    ('environment.qubo','QUBO'),
    ('environment.nk','NK'),
    ('environment.bot','BestOfTraps'),
    ('benchmark_functions.bot','BestOfTraps'),
    ('benchmark_functions.nasbench101','NASBench101'),
])
def test_checkpoint_loads_old_benchmark_module(tmp_path,monkeypatch,legacy_module,kind):
    import sys
    from types import ModuleType

    import benchmarks
    from utils.logging_utils import load_checkpoint_data

    evaluator = getattr(benchmarks,kind)
    path = tmp_path/'legacy.pt'
    parent_name,child_name = legacy_module.split('.')
    with monkeypatch.context() as patch:
        parent = sys.modules.get(parent_name)
        if parent is None:
            parent = ModuleType(parent_name)
            patch.setitem(sys.modules,parent_name,parent)
        module = ModuleType(legacy_module)
        setattr(module,kind,evaluator)
        patch.setitem(sys.modules,legacy_module,module)
        patch.setattr(parent,child_name,module,raising=False)
        patch.setattr(evaluator,'__module__',legacy_module)
        torch.save({'benchmark':evaluator.__new__(evaluator)},path)
    assert type(load_checkpoint_data(path)['benchmark']) is evaluator


def test_qubo_spin_convention():
    Q = np.array([[1, 2], [2, -3]], dtype=float)
    X = torch.tensor(list(itertools.product(range(2), repeat=2)))
    expected = [-((2*x.numpy()-1) @ Q @ (2*x.numpy()-1)) for x in X]
    torch.testing.assert_close(QUBO(Q).evaluate(X), torch.tensor(expected, dtype=torch.float32))


def test_nk_tables_and_seeds(tmp_path):
    for d in (2, 3):
        nk = NK.generated(4, 2, d, 5)
        other = NK.generated(4, 2, d, 5)
        torch.testing.assert_close(nk.tables, other.tables)
        X = torch.tensor(list(itertools.product(range(d), repeat=4)))
        expected = []
        for x in X:
            expected.append(sum(nk.tables[i, sum(int(x[j])*d**(2-t) for t,j in enumerate(neigh))] for i,neigh in enumerate(nk.neighbors))/4)
        torch.testing.assert_close(nk.evaluate(X), torch.stack(expected))
        path = tmp_path / f"nk{d}.txt"
        path.write_text(f"4 2 {d}\n" + '\n'.join(map(str, nk.neighbors.flatten().tolist() + nk.tables.flatten().tolist())))
        torch.testing.assert_close(load_nk(path, d).evaluate(X), nk.evaluate(X))


def test_reference_puboi_fixture():
    path = Path(__file__).parent/'fixtures'/'puboi_evo_n_64_t_0_i_1.json'
    problem = json.loads(path.read_text())['problem']
    benchmark = load_qubo(path)
    X = torch.randint(2,(23,64))
    spins = 2*X-1
    # Direct reference objective for this pairwise PUBOi instance.
    assert all(len(t['ids'])==2 for t in problem['terms'])
    expected = -sum(float(t['w'])*spins[:,t['ids'][0]]*spins[:,t['ids'][1]] for t in problem['terms'])
    torch.testing.assert_close(benchmark.evaluate(X),expected.float())


def test_puboi_repeated_diagonal_and_constant_terms(tmp_path):
    path = tmp_path/'qubo.json'
    path.write_text(json.dumps({'problem':{'n':2,'terms':[{'w':3,'ids':[0]}, {'w':2,'ids':[0]},
        {'w':4,'ids':[0,1]},{'w':2,'ids':[0,1]},{'w':99,'ids':[]}]}}))
    benchmark = load_qubo(path)
    torch.testing.assert_close(benchmark.Q,torch.tensor([[5.,3.],[3.,0.]]))


def test_reference_nk_fixtures():
    for d,name in [(2,'nk_64_1_0.txt'),(3,'nk_64_1_3_0.txt')]:
        path = Path(__file__).parent/'fixtures'/name
        benchmark = load_nk(path,d)
        X = torch.randint(d,(23,64))
        # Compute directly from file positions, preserving RL-EDA base-D indexing.
        rows = path.read_text().splitlines()
        expected = []
        for x in X.tolist():
            value = 0
            for i in range(64):
                a,b = int(rows[1+2*i]),int(rows[2+2*i])
                value += float(rows[1+128+i*d*d+x[a]*d+x[b]])/64
            expected.append(value)
        torch.testing.assert_close(benchmark.evaluate(X),torch.tensor(expected))


def test_instances_independent_of_optimizer_seed():
    for problem in ['qubo','nk','nk3']:
        a = make_benchmark(Config(problem=problem,n=4,epistasis=1,seed=0))
        b = make_benchmark(Config(problem=problem,n=4,epistasis=1,seed=99))
        X = torch.randint(2,(20,4))
        assert a.instance_id == b.instance_id
        torch.testing.assert_close(a.evaluate(X),b.evaluate(X))


def test_puboi_txt_lossless_round_trip(tmp_path):
    source = Path(__file__).parent/'fixtures'/'puboi_evo_n_64_t_0_i_1.json'
    problem = json.loads(source.read_text())['problem']
    path = tmp_path/'instance.txt'
    path.write_text(format_puboi_txt(problem, {'upstream_commit': 'test-commit'}), encoding='utf-8')
    restored, provenance = read_puboi_txt(path)
    assert restored == problem
    assert provenance['upstream_commit'] == 'test-commit'
    torch.testing.assert_close(load_qubo(path).Q, load_qubo(source).Q, atol=0, rtol=0)
    assert load_qubo(path).instance_metadata['puboi_metadata']['bound'] == problem['bound']


@pytest.mark.parametrize('text', [
    'WRONG\nn 2\nterms 1\n1 2 0 1\n',
    'PUBOI_TERMS_V1\nn 2\nterms 2\n1 2 0 1\n',
    'PUBOI_TERMS_V1\nn 2\nterms 1\n1 2 0\n',
    'PUBOI_TERMS_V1\nn 2\nterms 1\n1 3 0 1 1\n',
    'PUBOI_TERMS_V1\nn 2\nterms 1\n1 1 2\n',
    'PUBOI_TERMS_V1\nn 2\nterms 1\nnan 2 0 1\n',
])
def test_invalid_puboi_txt(tmp_path, text):
    path = tmp_path/'bad.txt'
    path.write_text(text)
    with pytest.raises(ValueError):
        load_qubo(path)


def test_txt_constant_singleton_repeated_terms(tmp_path):
    problem = {'n':2, 'terms':[{'w':99,'ids':[]}, {'w':3,'ids':[0]}, {'w':2,'ids':[0]},
                              {'w':4,'ids':[0,1]}, {'w':2,'ids':[0,1]}]}
    path = tmp_path/'small.txt'
    path.write_text(format_puboi_txt(problem))
    torch.testing.assert_close(load_qubo(path).Q, torch.tensor([[5.,3.],[3.,0.]]))
    restored, _ = read_puboi_txt(path)
    assert restored == problem


def test_bundled_rl_eda_qubo_catalog_and_integrity():
    root = Path(__file__).resolve().parents[1]/'problems'/'QUBO'
    with (root/'catalog.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 180
    expected = set(itertools.product([64,128,256], range(6), range(1,11)))
    assert {(int(row['n']),int(row['type_t']),int(row['instance'])) for row in rows} == expected
    for row in rows:
        path = root/row['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['txt_sha256']
        benchmark = load_qubo(path)
        assert benchmark.dimension == int(row['n'])
        assert benchmark.instance_metadata['source_git_blob_sha1'] == row['source_git_blob_sha1']
        assert benchmark.instance_metadata['upstream_commit'] == row['upstream_commit']


def test_rl_eda_directory_resolution_and_bundled_default():
    for directory in (None, str(Path(__file__).resolve().parents[1]/'problems'),
                      str(Path(__file__).resolve().parents[1]/'problems'/'QUBO')):
        config = Config(instance_path=directory, n=64, epistasis=0, instance='1')
        config.validate()
        benchmark = make_benchmark(config)
        assert benchmark.instance_id == 'puboi_evo_n_64_t_0_i_1'
        assert benchmark.instance_metadata['source'].endswith('.txt')
    with pytest.raises(FileNotFoundError, match='IDs are 1..10'):
        make_benchmark(Config(n=64, epistasis=0, instance='0'))


def test_nk_catalog_covers_all_seeds_for_both_alphabets():
    from benchmarks.catalog import NK_INSTANCE_COUNT, NK_SHAPES

    for problem,alphabet in [('nk',2), ('nk3',3)]:
        for n,k in NK_SHAPES:
            hashes = set()
            for instance in range(NK_INSTANCE_COUNT):
                benchmark = make_benchmark(Config(problem=problem,n=n,epistasis=k,instance=str(instance),seed=99))
                assert (benchmark.dimension,benchmark.epistasis,benchmark.alphabet_size)==(n,k,alphabet)
                assert benchmark.instance_metadata['instance_seed']==instance
                hashes.add(benchmark.instance_metadata['sha256'])
            assert len(hashes)==NK_INSTANCE_COUNT
    with pytest.raises(FileNotFoundError, match='catalog IDs are 0..9'):
        make_benchmark(Config(problem='nk',n=128,epistasis=4,instance='10'))


def test_nk3_catalog_supports_conditional_transfer_policy():
    from utils.olco_utils import make_policy

    config = Config(problem='nk3',n=64,epistasis=1,instance='3').validate()
    benchmark = make_benchmark(config)
    policy = make_policy(config,benchmark.alphabet_size)
    assert policy.action_sizes == (3,)*config.n
