"""Fixed-order PPO with an optional auxiliary panel from previous populations."""
from time import perf_counter

import torch

from legacy.latent.estimators import clip_joint_grad_norm
from utils.loss import empirical_prior_loss, per_bit_surrogate_loss, prior_distillation_loss
from utils.olco_utils import make_policy
from utils.online_prior import OnlinePrior
from utils.rewards import RewardProcessor


PRIOR_PPO_FIELDS = (
    'ppo_actor_loss', 'ppo_entropy', 'ppo_clip_fraction', 'ratio_mean', 'ratio_max',
    'fresh_policy_loss', 'advantage_mean', 'advantage_std', 'prior_mode', 'prior_ready',
    'prior_version_used', 'prior_version_after', 'prior_archive_size', 'prior_fit_this_round',
    'prior_updates_total', 'prior_aux_loss_before', 'prior_aux_loss_after', 'prior_loss_weighted',
    'prior_fit_train_nll', 'prior_fit_val_nll', 'prior_sample_seconds', 'prior_fit_seconds',
)


class PriorPPO:
    def __init__(self, config, alphabet_size, device):
        self.config = config
        self.policy = make_policy(config, alphabet_size, device)
        self.prior = OnlinePrior(self.policy, config, device) if config.prior_enabled else None
        self.processor = RewardProcessor(reward='rank')
        self.optimizer = None
        self.population = self.generator_updates = 0
        self._behavior_logs = None

    def checkpoint_state(self):
        return {'online_prior': self.prior.state_dict()} if self.prior is not None else {}

    @torch.no_grad()
    def sample_solutions(self, batch_size):
        # Cache the behavior conditionals before evaluation and all live updates.
        solutions = self.policy.sample(batch_size)
        self._behavior_logs = self.policy.action_logits(solutions).log_softmax(-1)
        return solutions

    def updateDistribution(self, X, rewards):
        config = self.config
        old = self._behavior_logs
        if old is None:
            raise RuntimeError('Sample a population before updating prior PPO')
        self._behavior_logs = None
        advantages = self.processor.advantages(rewards).detach()
        version_used = 0
        panel, sample_seconds = None, 0.
        if self.prior is not None and self.prior.ready:
            version_used = self.prior.version
            start = perf_counter()
            panel = self.prior.prepare_auxiliary()
            sample_seconds = perf_counter() - start

        def fresh_loss():
            live = self.policy.action_logits(X).log_softmax(-1)
            return per_bit_surrogate_loss(
                live, old, old, X, advantages, ratio_reference=config.resolved_ratio_reference,
                kl_reference=config.resolved_kl_reference, kl_coef=config.ppo_kl_coef,
                entropy_coef=config.ppo_entropy_coef, clipping=True, clip_epsilon=config.ppo_clip)

        def auxiliary_loss():
            samples, teacher = panel
            live = self.policy.action_logits(samples).log_softmax(-1)
            if teacher is None:
                return empirical_prior_loss(live, samples)
            return prior_distillation_loss(live, teacher)

        before = 0.
        if panel is not None:
            with torch.no_grad():
                before = auxiliary_loss().item()
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.lr)
        for _ in range(config.ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            loss, _ = fresh_loss()
            if panel is not None:
                loss = loss + config.prior_coef * auxiliary_loss()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite prior PPO loss')
            loss.backward()
            norm = clip_joint_grad_norm(self.policy.parameters(), config.grad_clip)
            self.optimizer.step()
            self.generator_updates += 1
        with torch.no_grad():
            fresh, diagnostics = fresh_loss()
            after = auxiliary_loss().item() if panel is not None else 0.
        weighted = config.prior_coef * after

        self.population += 1
        prior_metrics = (self.prior.observe(X, rewards, self.population) if self.prior is not None else {
            'prior_fit_this_round': False, 'prior_fit_train_nll': None, 'prior_fit_val_nll': None,
            'prior_fit_seconds': 0., 'prior_version_after': 0, 'prior_updates_total': 0,
            'prior_archive_size': 0,
        })
        return {
            'policy_loss': fresh.item() + weighted, 'fresh_policy_loss': fresh.item(),
            **{key: value.item() for key, value in diagnostics.items()},
            'grad_norm': norm.item(), 'generator_updates': self.generator_updates,
            'population_unique_fraction': len(X.unique(dim=0)) / len(X),
            'advantage_mean': advantages.mean().item(),
            'advantage_std': advantages.std(unbiased=False).item(),
            'prior_mode': config.prior_mode, 'prior_ready': panel is not None,
            'prior_version_used': version_used,
            'prior_aux_loss_before': before, 'prior_aux_loss_after': after,
            'prior_loss_weighted': weighted, 'prior_sample_seconds': sample_seconds,
            **prior_metrics,
        }
