"""Hard continuous-latent matching, independent of permutation-policy hooks."""
import torch


def _cost(selected_log_probs, dimension):
    if not isinstance(dimension,int) or dimension < 1:
        raise ValueError('Solution dimension must be a positive integer')
    if selected_log_probs.ndim != 2 or not selected_log_probs.shape[0] or selected_log_probs.shape[0] != selected_log_probs.shape[1]:
        raise ValueError('Selected latent joint log probabilities must have shape [B,B], B >= 1')
    if not torch.isfinite(selected_log_probs).all():
        raise ValueError('Selected latent joint log probabilities must be finite')
    # Minimize log probability, NOT positive NLL: harder-to-regenerate pairs.
    return selected_log_probs.detach().double()/dimension


@torch.no_grad()
def hungarian_assignment(selected_log_probs, dimension):
    cost = _cost(selected_log_probs,dimension)
    B = len(cost)
    if B == 1:
        return torch.zeros(1,device=cost.device,dtype=torch.long)
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as error:
        raise ValueError('Hungarian latent pairing requires scipy; install with pip install ".[ot]"') from error
    rows,columns = linear_sum_assignment(cost.cpu().numpy())
    assignment = torch.empty(B,device=cost.device,dtype=torch.long)
    assignment[torch.as_tensor(rows,device=cost.device)] = torch.as_tensor(columns,device=cost.device)
    return assignment


def hungarian_cost_assignment(cost):
    """Minimize an already formed cost matrix, preserving its units and sign."""
    return hungarian_assignment(cost,1)


@torch.no_grad()
def pairing_diagnostics(selected_log_probs, dimension, assignment):
    cost = _cost(selected_log_probs,dimension)
    B = len(cost)
    if assignment.shape != (B,) or assignment.dtype != torch.long or assignment.device != cost.device:
        raise ValueError('Assignment must be a [B] long tensor on the cost device')
    if not torch.equal(assignment.sort().values,torch.arange(B,device=cost.device)):
        raise ValueError('Assignment must use every selected latent exactly once')
    expected = cost.mean()
    matched = cost[torch.arange(B,device=cost.device),assignment].mean()
    interaction = cost-cost.mean(1,keepdim=True)-cost.mean(0,keepdim=True)+expected
    return {'pairing_cost':'logprob','pairing_cost_reference':'population-snapshot',
            'random_expected_cost':expected.item(),'matched_cost':matched.item(),
            'pairing_gain':(expected-matched).item(),
            'pairing_interaction_rms':interaction.square().mean().sqrt().item()}
