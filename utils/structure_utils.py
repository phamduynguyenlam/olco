"""Permutation-conditioned Bernoulli DAG priors; no benchmark information is used."""
from dataclasses import dataclass
import itertools
import math
import torch
from torch import nn
from torch.nn import functional as F


def eligible_edges(permutations):
    ranks = permutations.argsort(1)
    return ranks[:, :, None] < ranks[:, None, :]


@dataclass
class Structures:
    permutation: torch.Tensor
    adjacency: torch.Tensor  # [batch, source, destination], bool

    def __len__(self):
        return len(self.permutation)

    def __getitem__(self, index):
        if isinstance(index, int):
            index = slice(index, index + 1)
        return Structures(self.permutation[index], self.adjacency[index])

    def to(self, device):
        return Structures(self.permutation.to(device), self.adjacency.to(device))

    def validate(self):
        p, g = self.permutation, self.adjacency
        if p.ndim != 2 or p.dtype != torch.long or g.dtype != torch.bool:
            raise ValueError("Structures require long permutations [B,n] and bool adjacency [B,n,n]")
        b, n = p.shape
        if n < 1 or g.shape != (b, n, n) or p.device != g.device:
            raise ValueError("Incompatible structure dimensions/devices")
        if not torch.equal(p.sort(1).values, torch.arange(n, device=p.device).expand(b, n)):
            raise ValueError("Invalid permutation")
        if (g & ~eligible_edges(p)).any():
            raise ValueError("Graph has a self-loop or an edge inconsistent with its permutation")
        return self


class BernoulliDAGPrior(nn.Module):
    """Independent directed edge probabilities, scored only where sigma permits."""
    def __init__(self, dimension, mode="fixed", edge_prob=.05):
        super().__init__()
        if dimension < 1 or mode not in ("fixed", "learned") or not 0 <= edge_prob <= 1:
            raise ValueError("Invalid graph prior configuration")
        if mode == "learned" and not 0 < edge_prob < 1:
            raise ValueError("Learned edge initialization must be strictly between zero and one")
        self.dimension, self.mode, self.initial_edge_prob = dimension, mode, edge_prob
        if mode == "learned":
            self.edge_logits = nn.Parameter(torch.full((dimension, dimension), math.log(edge_prob / (1-edge_prob))))
            self.register_buffer("fixed_probabilities", None)
        else:
            self.register_parameter("edge_logits", None)
            self.register_buffer("fixed_probabilities", torch.full((dimension, dimension), float(edge_prob)))

    @property
    def probabilities(self):
        return self.edge_logits.sigmoid() if self.mode == "learned" else self.fixed_probabilities

    @torch.no_grad()
    def sample(self, batch_size, permutations):
        if permutations.shape != (batch_size, self.dimension):
            raise ValueError("Permutation shape differs from graph-prior batch/dimension")
        graphs = torch.rand(batch_size, self.dimension, self.dimension, device=permutations.device)
        return (graphs < self.probabilities.to(permutations.device)) & eligible_edges(permutations)

    def log_prob(self, graphs, permutations):
        allowed = eligible_edges(permutations)
        if graphs.shape != allowed.shape or graphs.dtype != torch.bool:
            raise ValueError("Expected bool graphs [B,n,n]")
        if self.mode == "learned":
            yes, no = F.logsigmoid(self.edge_logits), F.logsigmoid(-self.edge_logits)
        else:
            yes, no = self.probabilities.log(), torch.log1p(-self.probabilities)
        terms = torch.where(graphs, yes, no)
        scores = torch.where(allowed, terms, 0).sum((1, 2))
        return scores.masked_fill((graphs & ~allowed).any((1, 2)), -torch.inf)

    def _edge_entropies(self):
        p = self.probabilities
        if self.mode == "learned":
            return -p * F.logsigmoid(self.edge_logits) - (1-p) * F.logsigmoid(-self.edge_logits)
        return -torch.special.xlogy(p, p) - torch.special.xlogy(1-p, 1-p)

    def entropy(self, permutations):
        return (self._edge_entropies() * eligible_edges(permutations)).sum((1, 2))

    def expected_num_edges(self, permutations):
        return (self.probabilities * eligible_edges(permutations)).sum((1, 2))

    @property
    def metadata(self):
        return {"type": "independent_bernoulli_dag", "mode": self.mode,
                "dimension": self.dimension, "initial_edge_prob": self.initial_edge_prob}


class StructuralLatentDistribution(nn.Module):
    """A distribution on REPRESENTATIONS (sigma,G), including permutation mass."""
    def __init__(self, dimension, graph_mode="fixed", edge_prob=.05, order_mode="random"):
        super().__init__()
        if order_mode not in ("random", "fixed"):
            raise ValueError("order_mode must be random or fixed")
        self.dimension, self.order_mode = dimension, order_mode
        self.graph_prior = BernoulliDAGPrior(dimension, graph_mode, edge_prob)

    @torch.no_grad()
    def sample(self, batch_size, device=None):
        device = device or self.graph_prior.probabilities.device
        if self.order_mode == "random":
            permutations = torch.stack([torch.randperm(self.dimension, device=device) for _ in range(batch_size)])
        else:
            permutations = torch.arange(self.dimension, device=device).expand(batch_size, -1).clone()
        return Structures(permutations, self.graph_prior.sample(batch_size, permutations))

    def log_prob(self, structures):
        structures.validate()
        graph_score = self.graph_prior.log_prob(structures.adjacency, structures.permutation)
        if self.order_mode == "random":
            return graph_score - math.lgamma(self.dimension + 1)
        valid = (structures.permutation == torch.arange(self.dimension, device=graph_score.device)).all(1)
        return graph_score.masked_fill(~valid, -torch.inf)

    def _average_eligible(self):
        p = self.graph_prior.probabilities
        if self.order_mode == "random":
            return (~torch.eye(self.dimension, device=p.device, dtype=torch.bool)).to(p.dtype) * .5
        return torch.triu(torch.ones_like(p), diagonal=1)

    def expected_num_edges(self):
        return (self.graph_prior.probabilities * self._average_eligible()).sum()

    def entropy(self):
        """E_sigma H(rho(G|sigma)), not the entropy of the DAG quotient space."""
        return (self.graph_prior._edge_entropies() * self._average_eligible()).sum()

    @property
    def metadata(self):
        return {**self.graph_prior.metadata, "order_mode": self.order_mode,
                "representation": "permutation and adjacency; G[source,destination]"}


def make_structural_distribution(config, device="cpu"):
    return StructuralLatentDistribution(config.n, config.graph_mode, config.graph_edge_prob, config.order_mode).to(device)


def enumerate_structures(distribution, max_representations=10000):
    """Tiny-space correctness oracle only; never enumerate in online training."""
    n = distribution.dimension
    count = (math.factorial(n) if distribution.order_mode == "random" else 1) * 2 ** (n*(n-1)//2)
    if count > max_representations:
        raise ValueError("Structural enumeration exceeds diagnostic limit")
    permutations = itertools.permutations(range(n)) if distribution.order_mode == "random" else [tuple(range(n))]
    orders, graphs = [], []
    for permutation in permutations:
        edges = [(permutation[i], permutation[j]) for i in range(n) for j in range(i+1, n)]
        for bits in itertools.product((False, True), repeat=len(edges)):
            graph = torch.zeros(n, n, dtype=torch.bool)
            for (i, j), bit in zip(edges, bits):
                graph[i, j] = bit
            orders.append(permutation)
            graphs.append(graph)
    return Structures(torch.tensor(orders, dtype=torch.long), torch.stack(graphs)).to(distribution.graph_prior.probabilities.device)
