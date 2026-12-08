from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import torch
import pytest
from scripts.rl_eda_pairing import PopulationPairing, sinkhorn
from scripts.patch_rl_eda_pairing import pairing_edits


def test_old_reference_uses_rollout_prefix_after_fitness_sort():
    # Run against the vendored utils package rather than OLCO's utils package.
    root = Path(__file__).resolve().parents[1]
    script = """
import sys
import torch
from eda_strategies.RL_EDA import RL_EDA

torch.manual_seed(13)
device = sys.argv[1]
strategy = RL_EDA(
    N=8, lambda_=4, alpha=1, beta=1, device=device, typeModel="NeuralNet",
    numberHiddenLayersG=1, nh=5, isUnivariate=0, dropoutGen=0, dropoutTrain=0,
    withoutCausalMaskTraining=False, dim_variables=None, learnDAG=False,
    noise_rescale=1, modeCritic=False, shareParameters=False, nb_train=1,
    coeff_dropout=1, mode_gibbs_sampling=False, nb_sampling_gibbs=10,
)
strategy.reset_learned_parameters(1)
rollout = torch.empty(1, 4, 8, device=device)
packed = []

def record(_, inputs, probs):
    probs = -strategy.second_threshold(-strategy.first_threshold(probs.detach()))
    if len(inputs) == 4:
        rollout.scatter_(2, inputs[3].unsqueeze(-1), probs.unsqueeze(-1))
    else:
        packed.append(probs)

with strategy.generator.register_forward_hook(record):
    solutions = strategy.sample_solutions()
    scores = torch.tensor([[3., 1., 4., 2.]], device=device)
    strategy.updateDistribution(solutions, scores)

expected = rollout.gather(1, scores.argsort(1).unsqueeze(-1).expand_as(rollout))
torch.testing.assert_close(packed[0], expected, atol=1e-6, rtol=0)
print("old reference max error", (packed[0] - expected).abs().max().item())
"""
    result = subprocess.run([sys.executable, "-c", script, "cpu"],
                            cwd=root/"baseline/RL-EDA/source_code",
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def strategy():
    # Different sorted solutions score differently under each bank context.
    def generator(X, masks, _):
        return torch.sigmoid((masks*X[:, :, :, None]).sum(-2)*.7-.4)
    return SimpleNamespace(generator=generator, mask_categorical=None,
                           first_threshold=lambda x: x.clamp_min(.001),
                           second_threshold=lambda x: x.clamp_min(-.999))


def test_sinkhorn_uniform_marginals_independent_runs_and_mass_assignment():
    cost = torch.tensor([[0., 2., 3.], [2., 0., 3.], [3., 2., 0.]])
    plan, error, iterations = sinkhorn(cost, .1, 200)
    torch.testing.assert_close(plan.sum(0), torch.ones(3).double()/3, atol=1e-6, rtol=0)
    torch.testing.assert_close(plan.sum(1), torch.ones(3).double()/3, atol=1e-6, rtol=0)
    assert error < 1e-6 and 1 <= iterations <= 200
    assert torch.equal(plan.argmax(1), torch.arange(3))


def test_bank_shared_seed_global_rng_and_column_uniqueness():
    torch.manual_seed(4)
    X = torch.randint(2, (2, 5, 6)).float()
    random_pairing = PopulationPairing('random-bank', 3)
    ot_pairing = PopulationPairing('sinkhorn', 3)
    for _ in range(2):
        rng = torch.get_rng_state().clone()
        random_masks, a = random_pairing.match(strategy(), X)
        ot_masks, b = ot_pairing.match(strategy(), X)
        assert torch.equal(rng, torch.get_rng_state())
        assert a['pairing_bank_sha256'] == b['pairing_bank_sha256']
        assert a['pairing_columns_valid'] and b['pairing_columns_valid']
        for info in (a, b):
            assert all(sorted(columns) == list(range(5)) for columns in info['pairing_columns'])
            assert len(info['pairing_iters_per_run']) == 2
        assert not random_masks.requires_grad and not ot_masks.requires_grad
        assert (ot_masks.diagonal(dim1=-2, dim2=-1) == 0).all()
        assert (ot_masks.sum((-1,-2)) == 15).all()


def test_independent_no_work_or_rng_consumption():
    pairing = PopulationPairing()
    rng = torch.get_rng_state().clone()
    assert pairing.match(None, None) == (None, {})
    assert torch.equal(rng, torch.get_rng_state())


def test_cost_rows_follow_sorted_input_and_use_sign_flipped_nll():
    captured = []
    base = strategy()
    original = base.generator
    def generator(X, masks, dummy):
        captured.append((X.clone(), masks.clone()))
        return original(X, masks, dummy)
    base.generator = generator
    X = torch.tensor([[[1., 0., 1.], [0., 0., 0.], [1., 1., 1.]]])
    masks, info = PopulationPairing('random-bank', 1).match(base, X)
    assert len(captured) == 3
    for population, column in captured:
        assert torch.equal(population, X)
        assert torch.equal(column[:, 0], column[:, 1])
    p = original(X, masks, None).clamp(.001, .999)
    expected = torch.where(X == 1, p, 1-p).log().mean()
    assert info['pairing_matched_cost'] == pytest.approx(expected.item())


def test_patch_idempotent_and_preserves_generation_references():
    main = '''import argparse
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    strategy = factory.createStrategyEA()
'''
    code = '''class Strategy:
    def updateDistribution(self):
        proba_action_init = init_distributions
        pbar = range(self.nb_train)
        for epoch in pbar:
            if(self.sameDagTraining):
                dag = sorted_dag.data
            else:
                order_variables, drawn_mask = self.orderGenerator.get_order(True)
                dag = drawn_mask
            ratio = -generated_probas_action / proba_action_init.data
            d_kl = kl_divergence(init_distributions.data, generated_probas)
        # OLCO structured logging v1
        self.last_update_metrics = {}
'''
    a, b = pairing_edits(main, code)
    assert pairing_edits(a, b) == (a, b)
    assert "'ei-alignment'" in a
    assert "'best-of-two-alignment'" in a
    assert "'entropy-lp'" in a and "'entropy-fitness'" in a
    assert '--pairing-bank-filter' in a and '--pairing-candidates' in a
    assert b.index('pairing.match(self, input_pop)') < b.index('for epoch in pbar')
    assert 'ratio = -generated_probas_action / proba_action_init.data' in b
    assert 'd_kl = kl_divergence(init_distributions.data, generated_probas)' in b
    assert "args.type_problem not in ('QUBO', 'NK')" in a


def test_nk_generated_format_reproducibility_and_no_overwrite(tmp_path):
    from scripts.generate_rl_eda_nk import generate
    from benchmarks.loaders import load_nk
    paths = generate(8, 2, 2, 123, tmp_path)
    before = [p.read_bytes() for p in paths]
    assert [p.read_bytes() for p in generate(8, 2, 2, 123, tmp_path)] == before
    benchmark = load_nk(paths[0], 2)
    assert benchmark.dimension == 8 and benchmark.epistasis == 2
    assert before[0] != before[1]
    with pytest.raises(FileExistsError):
        generate(8, 2, 2, 124, tmp_path)


def test_epoch_refresh_common_banks_and_frozen_cost_model():
    class Generator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(.7))
        def forward(self, X, masks, _):
            return ((masks*X[:, :, :, None]).sum(-2)*self.weight-.4).sigmoid()
    a, b = strategy(), strategy()
    a.generator, b.generator = Generator(), Generator()
    X = torch.randint(2, (2, 4, 5)).float()
    random_pair = PopulationPairing('random-bank', 3, refresh='epoch')
    ot_pair = PopulationPairing('sinkhorn', 3, refresh='epoch')
    random_pair.begin_population(a)
    ot_pair.begin_population(b)
    with torch.no_grad():
        b.generator.weight.fill_(99.)
    state = torch.get_rng_state().clone()
    hashes = []
    for epoch in range(3):
        _, ra = random_pair.match(a, X, epoch, random_pair.cost_generator)
        _, rb = ot_pair.match(b, X, epoch, ot_pair.cost_generator)
        assert ra['pairing_bank_sha256'] == rb['pairing_bank_sha256']
        assert ra['pairing_mean_cost'] == rb['pairing_mean_cost']
        assert ra['pairing_population'] == rb['pairing_population'] == 0
        hashes.append(rb['pairing_bank_sha256'])
    assert torch.equal(state, torch.get_rng_state())
    assert len(set(hashes)) == 3
    summary = ot_pair.finish_epochs()
    assert summary['pairing_refreshes'] == len(summary['pairing_epochs']) == 3
    assert summary['pairing_seconds'] == sum(r['pairing_seconds'] for r in summary['pairing_epochs'])
    assert ot_pair.population == 1 and ot_pair.cost_generator is None


def test_best_of_two_population_uses_uncentered_reference_without_history(monkeypatch):
    from scripts import rl_eda_pairing as module
    from scripts.rl_eda_cost import best_of_two_scores, reference_gradient
    X = torch.tensor([[[0.,1.],[1.,0.],[1.,1.]]])
    q = torch.full_like(X,.5)
    hidden = torch.arange(12).reshape(1,3,2,2).float()
    monkeypatch.setattr(module,'output_forward',lambda *args: (q,hidden,q*(1-q)))
    pairing = PopulationPairing('hungarian',cost='best-of-two-alignment')
    fitness = torch.tensor([[930.,940.,948.]])
    pairing.begin_population(strategy(),X,fitness,None,q,q)
    signal = best_of_two_scores(fitness)
    expected = reference_gradient(hidden,q,q*(1-q),X,signal,center=False)
    centered = reference_gradient(hidden,q,q*(1-q),X,signal)
    for a,b in zip(pairing.context['reference'],expected):
        torch.testing.assert_close(a,b)
    assert not torch.equal(expected[1],centered[1])
    assert not pairing.tail_history
    assert 'tail_threshold' not in pairing.tail_metrics
    pairing.begin_population(strategy(),X,torch.ones_like(fitness),None,q,q)
    assert pairing.tail_metrics['best_of_two_all_zero']==[True]
    assert pairing.tail_metrics['best_of_two_reference_norm']==[0.]
