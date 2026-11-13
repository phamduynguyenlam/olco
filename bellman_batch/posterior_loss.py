"""Empirical forward-KL fit to the distributional Bellman mixture."""
import torch
from .posterior_model import incumbent


def distribution_loss(student, archive, teacher_samples, gamma):
    device = next(student.parameters()).device
    best = torch.tensor(incumbent(archive), device=device)[None]
    anchor = -student.log_prob(best, archive, gamma).mean()
    bootstrap = (-student.log_prob(teacher_samples.detach(), archive, gamma).mean()
                 if gamma else anchor.new_zeros(()))
    return (1-gamma)*anchor+gamma*bootstrap, anchor, bootstrap
