"""Shared gradient norm and clipping."""
from contextlib import nullcontext

import torch


@torch.no_grad()
def clip_joint_grad_norm(parameters, max_norm, *, profile=None):
    """Measure the gradient norm in float64 before applying the configured cap."""
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    with profile.stage('grad_norm_fp64') if profile else nullcontext():
        norm = torch.linalg.vector_norm(torch.stack([
            torch.linalg.vector_norm(grad,dtype=torch.float64) for grad in gradients
        ]))
    with profile.stage('grad_norm_finite_check') if profile else nullcontext():
        if not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite policy gradients; reduce the learning rate')
    with profile.stage('grad_scale') if profile else nullcontext():
        if max_norm>0:
            scale = (max_norm / (norm + 1e-6)).clamp(max=1.)
            for grad in gradients:
                grad.mul_(scale)
    return norm
