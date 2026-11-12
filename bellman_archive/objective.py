"""Empirical batch reward source and Bellman mixture cross-entropy."""
import math
import torch


def source_weights(values, scale, tau):
    """softmax(f/(s*tau)) over draws, including duplicate multiplicities.

    Max-centering leaves the target unchanged. No importance correction,
    positive-part or reward clipping is applied.
    """
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("Expected a nonempty vector of evaluated batch rewards")
    if scale <= 0 or tau <= 0 or not math.isfinite(scale * tau) or scale * tau <= 0:
        raise ValueError("scale and tau must be finite and positive")
    values = values.detach().double()
    if not torch.isfinite(values).all():
        raise ValueError("Rewards must be finite")
    utilities = (values - values.max()) / (scale * tau)
    if not torch.isfinite(utilities).all():
        raise FloatingPointError("Nonfinite source utilities; check oracle scores and scale*tau")
    return utilities.softmax(0).detach()


def mixture_loss(distribution, actions, weights, teacher=None, gamma=0.0):
    """Both terms use the supplied parent context S_t; teacher count can differ."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0,1]")
    if weights.shape != (len(actions),):
        raise ValueError("One weight is required per batch draw")
    if gamma and (teacher is None or len(teacher) == 0):
        raise ValueError("Positive gamma requires frozen teacher samples")
    samples = torch.cat([actions, teacher]) if gamma else actions
    logs = distribution.log_prob(samples)
    source = -(weights.detach() * logs[:len(actions)]).sum()
    teacher_loss = -logs[len(actions):].mean() if gamma else source.new_zeros(())
    return (1 - gamma) * source + gamma * teacher_loss, source, teacher_loss
