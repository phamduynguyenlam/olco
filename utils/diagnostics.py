"""Structural/policy diagnostics and bounded tiny-space correctness oracles."""
import itertools
import math
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .structure_utils import Structures, enumerate_structures


def flat_gradient(value, module, retain_graph=False):
    parameters = tuple(module.parameters())
    parts = torch.autograd.grad(value, parameters, retain_graph=retain_graph, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(parameters, parts)])


def search_space(dimension, alphabet_size, device="cpu"):
    return torch.tensor(list(itertools.product(range(alphabet_size), repeat=dimension)), device=device)


def exact_marginal_log_prob(policy, X, distribution, max_representations=10000):
    """Exact only when ALL permutation/DAG representations are enumerated."""
    structures = enumerate_structures(distribution, max_representations)
    scores = policy.log_prob_matrix(X, structures) + distribution.log_prob(structures)[None]
    return torch.logsumexp(scores, 1)


def exact_expected_reward(policy, distribution, benchmark, max_joint_states=65536):
    count = (math.factorial(policy.dimension) if distribution.order_mode == "random" else 1) * 2**(policy.dimension*(policy.dimension-1)//2)
    if count * benchmark.alphabet_size**benchmark.dimension > max_joint_states:
        raise ValueError("Exact diagnostic joint space exceeds limit")
    X = search_space(benchmark.dimension, benchmark.alphabet_size, next(policy.parameters()).device)
    probability = exact_marginal_log_prob(policy, X, distribution).exp()
    return (probability * benchmark.evaluate(X).detach()).sum()


@torch.no_grad()
def mc_marginal_log_prob(policy, X, distribution, num_structures=32):
    """Density-only finite-MC log-mean-exp approximation; not an unbiased PG.

    Deliberately no-grad: no score correction for learned graph-prior sampling
    is supplied here. This diagnostic is never a training estimator.
    """
    candidates = distribution.sample(num_structures, X.device)
    return policy.log_prob_matrix(X, candidates).logsumexp(1) - math.log(num_structures)


@torch.no_grad()
def population_hamming(X, alphabet_size):
    if len(X) < 2:
        return 0.0
    counts = F.one_hot(X.long(), alphabet_size).sum(0).double()
    equality = (counts * (counts-1)).sum() / (len(X)*(len(X)-1)*X.shape[1])
    return (1-equality).item()


@torch.no_grad()
def population_metrics(policy, distribution, X, structures):
    edges = structures.adjacency.sum((1, 2)).float().mean().item()
    beta = policy.beta.detach()
    logs = policy.action_logits(X, structures).log_softmax(-1)
    return {"mean_beta": beta.mean().item(), "min_beta": beta.min().item(), "max_beta": beta.max().item(),
            "mean_num_edges": edges, "mean_indegree": edges / policy.dimension,
            "expected_num_edges": distribution.expected_num_edges().item(),
            "graph_entropy": distribution.entropy().item(),
            "population_hamming": population_hamming(X, policy.alphabet_size),
            "policy_entropy": -(logs.exp()*logs).sum(-1).mean().item()}


STRUCTURAL_FIELDS = ["fe", "step", "elapsed", "proposal_structure_ess", "cross_structure_log_prob_std",
                     "diagnostic_objective_evaluations"]


@torch.no_grad()
def structural_diagnostics(policy, distribution, X, num_structures=8):
    """Likelihood reuse on observed solutions, with independent prior proposals.

    Proposal ESS is a finite-bank overlap measure; it is not evidence of zero
    mutual information or guaranteed variance reduction. No oracle is queried.
    """
    device = X.device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        candidates = distribution.sample(num_structures, device)
        scores = policy.log_prob_matrix(X, candidates)
        weights = scores.softmax(1)
        return {"proposal_structure_ess": weights.square().sum(1).reciprocal().mean().item(),
                "cross_structure_log_prob_std": scores.std(1, unbiased=False).mean().item(),
                "diagnostic_objective_evaluations": 0}


@torch.no_grad()
def diagnose_checkpoint(config):
    """Freeze a NEW-format checkpoint and compare samples from fixed structures."""
    from .checkpoints import load_checkpoint
    from .logging_utils import output_directory, resolve_device, seed_all, write_json, perf_counter, CSVLogger
    config.validate()
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    policy, payload = load_checkpoint(config.checkpoint, device)
    distribution = payload["structural_distribution"]
    policy.eval()
    seed_all(config.seed)
    initial = {k: v.clone() for k, v in policy.state_dict().items()}
    prior_initial = {k: v.clone() for k, v in distribution.state_dict().items()}
    saved_config = payload["resolved_config"]
    out = output_directory(replace(saved_config, mode="diagnose-structure", seed=config.seed, out=config.out))
    start = perf_counter()
    K, M = config.diag_structures, config.diag_samples
    bank = distribution.sample(K, device)
    samples, information, within, mean_log_prob = [], [], [], []
    for k in range(K):
        ids = torch.full((M,), k, device=device, dtype=torch.long)
        X = policy.sample(bank[ids])
        scores = policy.log_prob_matrix(X, bank)
        information.append((scores[:, k] - scores.logsumexp(1) + math.log(K)).cpu().double())
        samples.append(X.cpu())
        within.append(population_hamming(X, policy.alphabet_size))
        mean_log_prob.append(scores[:, k].mean().item())
    X = torch.stack(samples)
    counts = F.one_hot(X, policy.alphabet_size).sum(1).double().flatten(1)
    similarities = counts @ counts.T / (M*M*policy.dimension)
    mask = ~torch.eye(K, dtype=torch.bool)
    between = (1-similarities)[mask].mean().item() if K > 1 else None
    info = torch.stack(information)
    result = {"checkpoint": str(Path(config.checkpoint).resolve()), "structures": K, "samples_per_structure": M,
        "within_structure_hamming": sum(within)/K, "between_structure_hamming": between,
        "estimated_bank_information_nats": info.mean().item(),
        "bank_information_standard_error": math.sqrt(info.var(1, unbiased=True).sum().item()/(K*K*M)) if M > 1 else None,
        "information_scope": "I(C;X | fixed structure bank), uniform bank index; not full-prior mutual information",
        "distribution": distribution.metadata, "beta": policy.beta.cpu().tolist(),
        "expected_num_edges": distribution.expected_num_edges().item(), "graph_entropy": distribution.entropy().item(),
        "sampled_solutions": K*M, "diagnostic_objective_evaluations": 0, "optimization_fe": 0,
        "policy_unchanged": all(torch.equal(v, initial[k]) for k, v in policy.state_dict().items()),
        "graph_prior_unchanged": all(torch.equal(v, prior_initial[k]) for k, v in distribution.state_dict().items()),
        "elapsed": perf_counter()-start, "out": str(out)}
    logger = CSVLogger(out/"structure_diagnostics.csv", ["structure", "edges", "within_hamming", "mean_log_prob", "bank_information"])
    try:
        for k in range(K):
            logger.write({"structure": k, "edges": int(bank.adjacency[k].sum()), "within_hamming": within[k],
                          "mean_log_prob": mean_log_prob[k], "bank_information": info[k].mean().item()})
    finally:
        logger.close()
    np.savez_compressed(out/"structure_samples.npz", permutation=bank.permutation.cpu().numpy(),
        adjacency=bank.adjacency.cpu().numpy(), solutions=X.numpy(), log_likelihood_ratios=info.numpy())
    write_json(out/"structure_diagnostics.json", result)
    print(f"STRUCTURE_DONE structures={K} samples={K*M} diagnostic_objective_evaluations=0 out={out}", flush=True)
    return result
