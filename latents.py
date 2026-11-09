"""Fixed priors. Learnable conditioning belongs to the policy."""
from abc import ABC, abstractmethod
import itertools
import math
import random
import torch


class LatentDistribution(ABC):
    kind = "none"
    enumerable = False
    is_permutation = False

    @property
    def metadata(self):
        return {"type": self.kind, "enumerable": self.enumerable}

    @abstractmethod
    def sample(self, batch_size, device):
        pass

    def enumerate(self):
        raise ValueError(f"{self.kind} cannot be enumerated")

    @abstractmethod
    def log_prob(self, U):
        pass

    def encode(self, U):
        return U


class NoLatent(LatentDistribution):
    enumerable = True
    num_latents = 1

    def sample(self, batch_size, device):
        return torch.zeros(batch_size, dtype=torch.long, device=device)

    def enumerate(self):
        return torch.zeros(1, dtype=torch.long)

    def log_prob(self, U):
        return torch.where(U == 0, 0.0, -torch.inf)


class CategoricalLatent(LatentDistribution):
    kind = "categorical"
    enumerable = True

    def __init__(self, num_latents=4):
        if num_latents < 1:
            raise ValueError("num_latents must be positive")
        self.num_latents = num_latents

    @property
    def metadata(self):
        return {**super().metadata, "num_latents": self.num_latents, "prior": "fixed uniform"}

    def sample(self, batch_size, device):
        return torch.randint(self.num_latents, (batch_size,), device=device)

    def enumerate(self):
        return torch.arange(self.num_latents)

    def log_prob(self, U):
        valid = (U >= 0) & (U < self.num_latents) & (U == U.long())
        return torch.where(valid, -math.log(self.num_latents), -torch.inf)


class FixedPermutationLatent(LatentDistribution):
    kind = "fixed-permutation"
    enumerable = True
    is_permutation = True

    def __init__(self, dimension, num_latents=4, seed=0):
        total = math.factorial(dimension)
        if not 1 <= num_latents <= total:
            raise ValueError("num_latents must lie in [1,n!]")
        self.dimension, self.num_latents = dimension, num_latents
        rng = random.Random(seed)
        # Bounded construction avoids rejection loops near K=n!.
        if total <= 100000 and num_latents > total // 3:
            permutations = rng.sample(list(itertools.permutations(range(dimension))), num_latents)
        else:
            seen, permutations = set(), []
            while len(permutations) < num_latents:
                permutation = tuple(rng.sample(range(dimension), dimension))
                if permutation not in seen:
                    seen.add(permutation)
                    permutations.append(permutation)
        self.permutations = torch.tensor(permutations, dtype=torch.long)

    @property
    def metadata(self):
        return {**super().metadata, "num_latents": self.num_latents, "permutations": self.permutations.tolist()}

    def sample(self, batch_size, device):
        return self.permutations.to(device)[torch.randint(self.num_latents, (batch_size,), device=device)]

    def enumerate(self):
        return self.permutations.clone()

    def log_prob(self, U):
        valid = (U[:, None] == self.permutations.to(U.device)[None]).all(-1).any(-1)
        return torch.where(valid, -math.log(self.num_latents), -torch.inf)


class RandomPermutationLatent(LatentDistribution):
    kind = "random-permutation"
    is_permutation = True

    def __init__(self, dimension):
        if dimension < 1:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def sample(self, batch_size, device):
        return torch.stack([torch.randperm(self.dimension, device=device) for _ in range(batch_size)])

    def log_prob(self, U):
        valid = (U.sort(1).values == torch.arange(self.dimension, device=U.device)).all(1)
        return torch.where(valid, -math.lgamma(self.dimension + 1), -torch.inf)

    @property
    def metadata(self):
        return {**super().metadata, "dimension": self.dimension, "prior": "uniform over n! permutations"}


class ContinuousLatent(LatentDistribution):
    kind = "continuous"

    def __init__(self, latent_dim=8):
        if latent_dim < 1:
            raise ValueError("latent_dim must be positive")
        self.latent_dim = latent_dim

    def sample(self, batch_size, device):
        return torch.randn(batch_size, self.latent_dim, device=device)

    def log_prob(self, U):
        return -0.5 * (U.square() + math.log(2 * math.pi)).sum(-1)

    @property
    def metadata(self):
        return {**super().metadata, "latent_dim": self.latent_dim, "prior": "N(0,I)"}


def make_latent(config):
    if config.latent == "none":
        return NoLatent()
    if config.latent == "categorical":
        return CategoricalLatent(config.num_latents)
    if config.latent == "fixed-permutation":
        return FixedPermutationLatent(config.n, config.num_latents, config.seed)
    if config.latent == "random-permutation":
        return RandomPermutationLatent(config.n)
    if config.latent == "continuous":
        return ContinuousLatent(config.latent_dim)
    raise ValueError(f"Unknown latent: {config.latent}")
