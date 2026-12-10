"""Third-order mixed differences of joint log-ratios on binary cubes.

For distinct variables (i, j, k) and a base solution x, the eight cube
vertices flip a subset of the three bits. Vertex order is fixed:

    000, 100, 010, 001, 110, 101, 011, 111

and the third-order mixed difference of a pseudo-Boolean function h is

    D h = sum_s (-1)^(3-|s|) h(x xor s),

with coefficients [-1, +1, +1, +1, -1, -1, -1, +1]. D vanishes for every
function of degree <= 2 in the three selected variables.
"""
from dataclasses import dataclass

import torch

from conditional_transfer.improvement_teacher import joint_log_probs


VERTEX_FLIPS = ((0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1))
MIXED_DIFFERENCE_COEFFICIENTS = (-1.,1.,1.,1.,-1.,-1.,-1.,1.)
VERTICES = len(VERTEX_FLIPS)


def mixed_difference(values):
    """Third-order mixed difference over the last axis (8 vertices), in float64."""
    if values.shape[-1]!=VERTICES:
        raise ValueError('Expected eight cube vertices on the last axis')
    coefficients = torch.tensor(MIXED_DIFFERENCE_COEFFICIENTS,dtype=torch.float64,device=values.device)
    return (values.to(torch.float64)*coefficients).sum(-1)


def sample_triples(count, n, generator):
    """Uniform three-element subsets of range(n), one per row (CPU generator)."""
    if n<3:
        raise ValueError('Cubes require n >= 3')
    # The top-3 keys of i.i.d. uniforms form a uniformly random 3-subset.
    return torch.rand(count,n,generator=generator).topk(3,dim=1).indices


def cube_vertices(bases, triples):
    """Vertices [C, 8, n] obtained by XOR-ing scattered flip patterns into each base."""
    if bases.ndim!=2 or triples.shape!=(len(bases),3):
        raise ValueError('Expected bases [C,n] and triples [C,3]')
    count,n = bases.shape
    flips = torch.tensor(VERTEX_FLIPS,dtype=bases.dtype,device=bases.device)
    patterns = torch.zeros(count,VERTICES,n,dtype=bases.dtype,device=bases.device)
    patterns.scatter_(2,triples.to(bases.device)[:,None,:].expand(-1,VERTICES,-1),flips[None].expand(count,-1,-1))
    return bases[:,None,:]^patterns


def batched_joint_log_probs(policy, solutions, chunk_size):
    """Joint log q(x) for complete solutions, evaluated in likelihood chunks."""
    return torch.cat([joint_log_probs(policy,xs) for xs in solutions.split(chunk_size)])


@dataclass
class CubeBank:
    """Round-level cubes with cached frozen-reference joint log-probabilities."""
    vertices: torch.Tensor          # [C, 8, n] long
    triples: torch.Tensor           # [C, 3] long (CPU)
    uniform: torch.Tensor           # [C] bool (CPU): base drawn uniformly
    reference_log_probs: torch.Tensor  # [C, 8] float64, no grad

    @classmethod
    @torch.no_grad()
    def build(cls, reference, size, uniform_mix, chunk_size, *, mix_rng, uniform_rng, policy_rng, triple_rng):
        """Draw bases from uniform/reference mixture; all randomness uses dedicated streams."""
        n = reference.dimension
        device = next(reference.parameters()).device
        uniform = torch.rand(size,generator=mix_rng)<uniform_mix
        count = int(uniform.sum())
        bases = torch.empty(size,n,dtype=torch.long,device=device)
        if count:
            bases[uniform.to(device)] = torch.randint(0,2,(count,n),generator=uniform_rng).to(device)
        if count<size:
            latent = next(reference.parameters()).new_empty(size-count,0)
            bases[(~uniform).to(device)] = reference.sample(latent,generator=policy_rng)
        triples = sample_triples(size,n,triple_rng)
        vertices = cube_vertices(bases,triples)
        logs = batched_joint_log_probs(reference,vertices.reshape(-1,n),chunk_size).reshape(size,VERTICES)
        return cls(vertices,triples,uniform,logs.detach().to(torch.float64))

    def __len__(self):
        return len(self.vertices)

    def mixed_differences(self, policy, indices, chunk_size):
        """D g_theta on selected cubes, with g = log q_theta - log q_s; gradients flow to policy."""
        vertices = self.vertices[indices.to(self.vertices.device)]
        live = batched_joint_log_probs(policy,vertices.reshape(-1,vertices.shape[-1]),chunk_size)
        ratio = live.to(torch.float64).reshape(len(vertices),VERTICES)-self.reference_log_probs[indices.to(
            self.reference_log_probs.device)]
        return mixed_difference(ratio)

    @torch.no_grad()
    def log_prob_mixed_differences(self, policy, chunk_size):
        """D log q on the full bank (not a ratio); comparable before and after a phase."""
        n = self.vertices.shape[-1]
        live = batched_joint_log_probs(policy,self.vertices.reshape(-1,n),chunk_size).reshape(len(self),VERTICES)
        return mixed_difference(live)


def structural_loss(differences):
    """Mean squared third-order mixed difference (unnormalized by n)."""
    return differences.square().mean()


def difference_summary(differences, prefix):
    values = differences.detach().abs()
    return {f'{prefix}_rms':values.square().mean().sqrt().item(),
            f'{prefix}_abs_max':values.max().item(),
            f'{prefix}_mean_abs':values.mean().item()}
