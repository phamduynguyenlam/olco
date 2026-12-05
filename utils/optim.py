"""Shared gradient norm and clipping."""
import torch


@torch.no_grad()
def clip_joint_grad_norm(parameters, max_norm):
    """Measure the gradient norm in float64 before applying the configured cap."""
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    norm = torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(grad,dtype=torch.float64) for grad in gradients
    ]))
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite joint-ratio gradients; reduce the learning rate')
    if max_norm>0:
        scale = (max_norm / (norm + 1e-6)).clamp(max=1.)
        for grad in gradients:
            grad.mul_(scale)
    return norm
