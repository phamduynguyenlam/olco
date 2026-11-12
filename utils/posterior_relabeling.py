"""Full-likelihood MH kernels targeting p_old(z) q_old(x|z) for fixed x.

Only neural/prior likelihoods are evaluated; no objective queries are made.
Representation states are (permutation, DAG), not equivalence classes of DAGs.
"""
from time import perf_counter

import torch

from .structure_utils import Structures, eligible_edges


POSTERIOR_FIELDS = [
    "posterior_perm_accept_rate", "posterior_dag_accept_rate", "posterior_global_accept_rate",
    "perm_changed_fraction", "dag_changed_fraction", "joint_changed_fraction", "dag_hamming", "relabel_time",
]


@torch.no_grad()
def propose_adjacent_swap(structures, positions=None):
    """Symmetric involution: swap neighbors and reverse their possible edge."""
    sigma, graph = structures.permutation.clone(), structures.adjacency.clone()
    B, n = sigma.shape
    if n < 2:
        return Structures(sigma, graph)
    if positions is None:
        positions = torch.randint(n - 1, (B,), device=sigma.device)
    batch = torch.arange(B, device=sigma.device)
    a, b = sigma[batch, positions].clone(), sigma[batch, positions + 1].clone()
    edge = graph[batch, a, b].clone()
    graph[batch, a, b] = False
    graph[batch, b, a] = edge
    sigma[batch, positions], sigma[batch, positions + 1] = b, a
    return Structures(sigma, graph)


@torch.no_grad()
def propose_dag_block(structures, frozen_distribution, block_size):
    """Uniform eligible-edge subset refreshed from the frozen Bernoulli prior."""
    if block_size < 0:
        raise ValueError("DAG block size must be nonnegative")
    sigma, graph = structures.permutation, structures.adjacency.clone()
    B, n = sigma.shape
    k = min(block_size, n * (n - 1) // 2)
    if k:
        scores = torch.rand(B, n * n, device=sigma.device)
        scores.masked_fill_(~eligible_edges(sigma).reshape(B, n * n), float("inf"))
        chosen = scores.topk(k=k, dim=1, largest=False).indices
        src, dst = chosen // n, chosen % n
        probabilities = frozen_distribution.graph_prior.probabilities[src, dst]
        graph[torch.arange(B, device=sigma.device)[:, None], src, dst] = torch.rand_like(probabilities) < probabilities
    return Structures(sigma.clone(), graph)


@torch.no_grad()
def log_acceptance_ratio(current, proposal, current_log_q, proposed_log_q, frozen_distribution, move_type):
    """Prior/proposal terms cancel for prior-refresh DAG and global moves."""
    log_alpha = proposed_log_q - current_log_q
    if move_type == "permutation":
        log_alpha = log_alpha + frozen_distribution.log_prob(proposal) - frozen_distribution.log_prob(current)
    elif move_type not in ("dag", "global"):
        raise ValueError(f"Unknown posterior move: {move_type}")
    return log_alpha


@torch.no_grad()
def mh_accept(X, current, proposal, current_log_q, behavior_policy, frozen_distribution, move_type):
    proposed_log_q = behavior_policy.log_prob(X, proposal)
    log_alpha = log_acceptance_ratio(current, proposal, current_log_q, proposed_log_q, frozen_distribution, move_type)
    if torch.isnan(log_alpha).any():
        raise FloatingPointError("Nonfinite posterior MH acceptance ratio")
    accepted = torch.rand_like(log_alpha).log() < log_alpha.clamp(max=0)
    state = Structures(
        torch.where(accepted[:, None], proposal.permutation, current.permutation),
        torch.where(accepted[:, None, None], proposal.adjacency, current.adjacency),
    )
    return state, torch.where(accepted, proposed_log_q, current_log_q), accepted


class PosteriorChains:
    """One persistent chain per solution, initialized at its generation latent.

    Generation latents already have the posterior law conditional on sampled X;
    invariant transitions need no burn-in. Epoch states remain correlated.
    """
    @torch.no_grad()
    def __init__(self, X, original, behavior, distribution):
        self.X, self.original = X, original
        self.behavior, self.distribution = behavior, distribution
        self.structures = Structures(original.permutation.clone(), original.adjacency.clone())
        self.log_q = behavior.log_prob(X, self.structures)
        self.accepted = dict(permutation=0, dag=0, global_=0)
        self.attempted = dict(permutation=0, dag=0, global_=0)
        self.elapsed = 0.0

    @torch.no_grad()
    def step(self, config):
        if self.X.is_cuda:
            torch.cuda.synchronize(self.X.device)
        start = perf_counter()
        for move, count in (("permutation", config.posterior_perm_moves),
                            ("dag", config.posterior_dag_moves), ("global", config.posterior_global_moves)):
            key = "global_" if move == "global" else move
            for _ in range(count):
                if move == "permutation":
                    proposal = propose_adjacent_swap(self.structures)
                elif move == "dag":
                    proposal = propose_dag_block(self.structures, self.distribution, config.posterior_dag_block_size)
                else:
                    proposal = self.distribution.sample(len(self.X), self.X.device)
                self.structures, self.log_q, accepted = mh_accept(
                    self.X, self.structures, proposal, self.log_q, self.behavior, self.distribution, move)
                self.accepted[key] += accepted.sum().item()
                self.attempted[key] += len(self.X)
        if self.X.is_cuda:
            torch.cuda.synchronize(self.X.device)
        self.elapsed += perf_counter() - start
        return self.structures

    @torch.no_grad()
    def diagnostics(self):
        # Coverage is for the final epoch's training states vs generation states.
        perm = (self.structures.permutation != self.original.permutation).any(1)
        edges = self.structures.adjacency != self.original.adjacency
        dag = edges.any((1, 2))
        rates = {f"posterior_{label}_accept_rate": self.accepted[key] / self.attempted[key] if self.attempted[key] else 0.0
                 for label, key in (("perm", "permutation"), ("dag", "dag"), ("global", "global_"))}
        return {**rates, "perm_changed_fraction": perm.float().mean().item(),
                "dag_changed_fraction": dag.float().mean().item(),
                "joint_changed_fraction": (perm & dag).float().mean().item(),
                "dag_hamming": edges.sum((1, 2)).float().mean().item(), "relabel_time": self.elapsed}
