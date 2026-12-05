"""Uniform categorical probability mixture."""
import math
import torch


def mix_categorical_logits(logits, epsilon):
    """Return logits for (1-epsilon) * softmax(logits) + epsilon / K."""
    if not epsilon:
        return logits
    uniform_log_mass = logits.new_tensor(math.log(epsilon / logits.shape[-1]))
    return torch.logaddexp(logits.log_softmax(-1)+math.log1p(-epsilon),uniform_log_mass)


