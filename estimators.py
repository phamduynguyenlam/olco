"""Likelihood objectives. All rewards and behavior densities are detached."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
import torch


@dataclass
class Batch:
    X: torch.Tensor
    U: torch.Tensor
    advantages: torch.Tensor
    behavior_log_prob: torch.Tensor | None = None


@dataclass
class GradientResult:
    loss: torch.Tensor
    diagnostics: dict = field(default_factory=dict)
    posterior_weights: torch.Tensor | None = None


class GradientEstimator(ABC):
    @abstractmethod
    def estimate(self, policy, batch, latent_distribution, config):
        pass


class JointPGEstimator(GradientEstimator):
    def estimate(self, policy, batch, latent_distribution, config):
        return GradientResult(-(batch.advantages.detach() * policy.log_prob(batch.X, batch.U)).mean())


def exact_marginal(policy, X, latent_distribution):
    if not latent_distribution.enumerable:
        raise ValueError("Exact marginal requires enumerable latents")
    candidates = latent_distribution.enumerate().to(X.device)
    scores = policy.log_prob_matrix(X, candidates) + latent_distribution.log_prob(candidates)[None]
    return torch.logsumexp(scores, dim=1), scores


def posterior_diagnostics(scores):
    with torch.no_grad():
        weights = scores.detach().softmax(1)
        ess = weights.square().sum(1).reciprocal().mean().item()
        overlap = weights.mean(0).square().sum().item()
    return weights, {"latent_ess": ess, "latent_overlap": overlap}


class ExactMarginalPGEstimator(GradientEstimator):
    def estimate(self, policy, batch, latent_distribution, config):
        log_prob, scores = exact_marginal(policy, batch.X, latent_distribution)
        weights, diagnostics = posterior_diagnostics(scores)
        return GradientResult(-(batch.advantages.detach() * log_prob).mean(), diagnostics, weights)


class MCMarginalPGEstimator(GradientEstimator):
    """Independent prior proposals. Finite-L log-mean-exp score is generally biased.

    Proposal weights cancel because the proposal is the fixed latent prior.
    This approximation is not automatically a Rao-Blackwell improvement.
    """

    def estimate(self, policy, batch, latent_distribution, config):
        candidates = latent_distribution.sample(config.mc_latents, batch.X.device)
        scores = policy.log_prob_matrix(batch.X, candidates)
        log_prob = torch.logsumexp(scores, 1) - math.log(config.mc_latents)
        weights, diagnostics = posterior_diagnostics(scores)
        diagnostics["finite_L_biased"] = True
        return GradientResult(-(batch.advantages.detach() * log_prob).mean(), diagnostics, weights)


class CrossLatentISEstimator(GradientEstimator):
    """Full-solution target-latent transfer from a frozen old marginal.

    g = E_{x~qbar_old} A(x) sum_k p(k) q_new(x|k)/qbar_old(x)
        grad log q_new(x|k).
    The prior is fixed; weights are neither self-normalized nor per-action.
    For enumerable priors, the sum and old marginal are exact. Otherwise the
    behavior sampler uses a fresh finite prior-drawn bank, whose frozen old
    mixture is exactly evaluable. Independent prior target samples approximate
    the numerator sum. The ratio times marginal score cancels its random
    normalization, so this FULL estimator is unbiased without clipping even
    at finite target L. This is different from the biased MC log-score alone.
    Clipping caps the (possibly sampled) marginal ratio and is biased.
    """

    def estimate(self, policy, batch, latent_distribution, config):
        if batch.behavior_log_prob is None:
            raise ValueError("cross-is requires frozen old marginal behavior likelihoods")
        if latent_distribution.enumerable:
            current, scores = exact_marginal(policy, batch.X, latent_distribution)
        else:
            candidates = latent_distribution.sample(config.mc_latents, batch.X.device)
            scores = policy.log_prob_matrix(batch.X, candidates)
            current = scores.logsumexp(1) - math.log(len(candidates))
        log_ratio = current - batch.behavior_log_prob.detach()
        ratio = log_ratio.detach().exp()
        if not torch.isfinite(ratio).all():
            raise FloatingPointError("Nonfinite full-solution importance weights")
        clipped = ratio if config.importance_clip is None else ratio.clamp(max=config.importance_clip)
        weights, diagnostics = posterior_diagnostics(scores)
        with torch.no_grad():
            scaled = clipped / clipped.max().clamp_min(torch.finfo(clipped.dtype).tiny)
            diagnostics.update(importance_ess=(scaled.sum().square() / scaled.square().sum().clamp_min(1e-30)).item(),
                               importance_max=ratio.max().item(),
                               importance_clip_fraction=(clipped < ratio).float().mean().item(),
                               clipping_biased=config.importance_clip is not None,
                               target_mc=not latent_distribution.enumerable)
        # Detached marginal ratio times posterior score implements the full
        # target sum above without constructing parameter-gradient tensors.
        loss = -(batch.advantages.detach() * clipped * current).mean()
        return GradientResult(loss, diagnostics, weights)


def make_estimator(name):
    return {"joint": JointPGEstimator, "exact": ExactMarginalPGEstimator,
            "mc": MCMarginalPGEstimator, "cross-is": CrossLatentISEstimator}[name]()
