from copy import deepcopy
from itertools import product

import pandas as pd
import pytest
import torch

from eda_strategies.PriorPPO import PriorPPO
from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.loss import empirical_prior_loss, prior_distillation_loss
from utils.masked_network import PerVariableLinear
from utils.online_prior import EliteArchive, OnlinePrior
from utils.unconditional_policy import UnconditionalARPolicy


def config(**overrides):
    settings = dict(policy_arch='ar', objective='prior-ppo', latent_dim=0, n=4, hidden=8,
                    layers=2, embedding_dim=4, instance_source='generated', budget=11,
                    batch_size=4, ppo_epochs=2, device='cpu', save_every=100,
                    prior_warmup_fe=8, prior_every=2, prior_steps=2,
                    prior_batch_size=4, prior_samples=5)
    return Config(**(settings | overrides)).validate()


@pytest.mark.parametrize('override', [
    {'latent_dim': 1}, {'cross_training': 'prior'}, {'reward': 'raw'},
    {'permutation_mode': 'independent'}, {'surrogate_clipping': 'off'},
    {'replay_variant': 'preference-transfer'}, {'mi_coef': .1}, {'latent_pairing': 'hungarian'},
])
def test_incompatible_modes(override):
    with pytest.raises(ValueError):
        config(**override)


@pytest.mark.parametrize('mode,coefficient', [('off', .1), ('empirical', 0.), ('learned', 0.)])
def test_disabled_prior_bypasses_archive_model_and_rng(monkeypatch, mode, coefficient):
    def unexpected(*args):
        pytest.fail('Disabled prior constructed auxiliary state')

    monkeypatch.setattr(OnlinePrior, '__init__', unexpected)
    strategy = PriorPPO(config(prior_mode=mode, prior_coef=coefficient), 2, 'cpu')
    X = strategy.sample_solutions(4)
    update = strategy.updateDistribution(X, torch.arange(4.))
    assert update['policy_loss'] == update['fresh_policy_loss']
    assert update['prior_aux_loss_after'] == update['prior_archive_size'] == 0
    assert strategy.checkpoint_state() == {}


def test_policy_initialization_fresh_sampling_and_separate_rng():
    torch.manual_seed(77)
    control = PriorPPO(config(), 2, 'cpu')
    initial_rng = torch.random.get_rng_state()
    torch.manual_seed(77)
    learned = PriorPPO(config(prior_mode='learned'), 2, 'cpu')
    assert torch.equal(initial_rng, torch.random.get_rng_state())
    assert not learned.policy.latent_parameters()
    layers = [layer for layer in learned.policy.backbone.net if isinstance(layer, PerVariableLinear)]
    assert len(layers) == 3 and all(layer.weight.shape[0] == 4 for layer in layers)
    assert learned.policy.parameter_counts()['latent'] == 0
    for name, parameter in learned.policy.named_parameters():
        teacher = dict(learned.prior.model.named_parameters())[name]
        torch.testing.assert_close(parameter, dict(control.policy.named_parameters())[name])
        torch.testing.assert_close(parameter, teacher)
        assert teacher.data_ptr() != parameter.data_ptr()
    X = control.sample_solutions(4)
    torch.random.set_rng_state(initial_rng)
    assert torch.equal(X, learned.sample_solutions(4))
    before_fit = torch.random.get_rng_state()
    learned.prior.observe(X, torch.arange(4.), 1)
    learned.prior.observe(X, torch.arange(4.), 2)
    learned.prior.prepare_auxiliary()
    assert torch.equal(before_fit, torch.random.get_rng_state())


def test_sampled_conditional_kl_matches_joint_kl_and_detaches_teacher():
    teacher = UnconditionalARPolicy(3, hidden=6, layers=1).double()
    policy = deepcopy(teacher)
    with torch.no_grad():
        policy.backbone.net[-1].bias[:, 1].add_(1.)
    X = torch.tensor(list(product((0, 1), repeat=3)))
    p = teacher.action_logits(X).log_softmax(-1)
    q = policy.action_logits(X).log_softmax(-1)
    logp, logq = teacher.log_prob(X), policy.log_prob(X)
    joint = (logp.exp() * (logp - logq)).sum() / 3
    exact_conditional = sum(
        weight * prior_distillation_loss(live, old)
        for weight, live, old in zip(logp.exp(), q, p, strict=True)
    )
    torch.testing.assert_close(exact_conditional, joint)
    torch.testing.assert_close(prior_distillation_loss(p, p), torch.zeros((), dtype=p.dtype))
    Y = teacher.sample(8192, torch.Generator().manual_seed(81))
    distillation = prior_distillation_loss(policy.action_logits(Y).log_softmax(-1),
                                          teacher.action_logits(Y).log_softmax(-1))
    torch.testing.assert_close(distillation, joint, atol=.004, rtol=0)
    distillation.backward()
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert policy.backbone.net[-1].bias.grad.abs().sum() > 0
    torch.testing.assert_close(empirical_prior_loss(q, X), -logq.mean() / 3)


def test_archive_deduplication_elite_ties_and_restore():
    archive = EliteArchive(2)
    archive.add(torch.tensor([[1, 0], [0, 1], [0, 0], [1, 0]]), torch.tensor([3., 3., 3., 5.]), 1)
    assert archive.top_elites() == ((1, 0), (0, 0))
    archive.add(torch.tensor([[1, 0], [0, 1]]), torch.tensor([1., 4.]), 2)
    assert archive.top_elites() == ((1, 0), (0, 1))
    restored = EliteArchive(2)
    restored.load_state_dict(archive.state_dict())
    assert restored.state_dict() == archive.state_dict()


@pytest.mark.parametrize('mode', ['off', 'empirical', 'learned'])
def test_round_order_checkpoint_and_exact_fe(tmp_path, monkeypatch, mode):
    original_observe = OnlinePrior.observe
    original_panel = OnlinePrior.prepare_auxiliary
    original_forward = UnconditionalARPolicy.action_logits
    panel_versions = []
    observations = []
    panel = None

    def observe(self, X, rewards, round_id):
        observations.append((round_id, self.version))
        assert len(panel_versions) == max(0, round_id - 2)
        if round_id == 3:
            assert panel is not None and panel['uses'] == 4  # Before, two updates, and after.
        return original_observe(self, X, rewards, round_id)

    def prepare(self):
        nonlocal panel
        panel_versions.append((self.round_id, self.version))
        X, logs = original_panel(self)
        panel = {'X': X, 'uses': 0, 'version': self.version, 'prior': self}
        return X, logs

    def score(self, X):
        if panel is not None and X is panel['X']:
            panel['uses'] += 1
            assert panel['prior'].version == panel['version']
        return original_forward(self, X)

    monkeypatch.setattr(OnlinePrior, 'observe', observe)
    monkeypatch.setattr(OnlinePrior, 'prepare_auxiliary', prepare)
    monkeypatch.setattr(UnconditionalARPolicy, 'action_logits', score)
    out = tmp_path / mode
    summary = train(config(prior_mode=mode, out=str(out)))
    metrics = pd.read_csv(out / 'metrics.csv')
    active = mode != 'off'
    assert list(metrics.fe) == list(metrics.objective_evaluations) == [4, 8, 11]
    assert summary['generator_updates'] == 6
    assert list(metrics.prior_ready) == [False, False, active]
    assert list(metrics.prior_version_used) == [0, 0, int(active)]
    assert list(metrics.prior_version_after[:2]) == [0, int(active)]
    assert metrics.prior_version_after.iloc[-1] in ([1, 2] if mode == 'empirical' else [int(active)])
    assert summary['prior_updates_total'] == (2 if mode == 'learned' else 0)
    assert observations == ([(1, 0), (2, 0), (3, 1)] if active else [])
    assert panel_versions == ([(2, 1)] if active else [])
    assert list(metrics.prior_aux_loss_before[:2]) == [0., 0.]
    if active:
        assert panel['uses'] == 4
        assert summary['prior_aux_loss_before'] != 0.
    policy, payload = load_checkpoint(out / 'checkpoint.pt')
    assert not policy.latent_parameters() and 'latent_prior' not in payload
    if active:
        restored = payload['restored_prior']
        original = panel['prior']
        assert restored.archive.state_dict() == original.archive.state_dict()
        expected_panel = original_panel(original)
        restored_panel = original_panel(restored)
        assert torch.equal(expected_panel[0], restored_panel[0])
        if mode == 'learned':
            torch.testing.assert_close(expected_panel[1], restored_panel[1])
            assert restored.optimizer.state_dict()['state']
        assert torch.equal(original.fit_rng.get_state(), restored.fit_rng.get_state())
    else:
        assert 'online_prior' not in payload
