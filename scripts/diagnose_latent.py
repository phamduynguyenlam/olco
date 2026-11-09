"""Measure specialization at a frozen checkpoint using a fixed latent bank."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trainer import load_checkpoint
from utils import CSVLogger, perf_counter, resolve_device, seed_all, write_json


def diversity(samples, alphabet_size):
    """Average normalized Hamming distance over all distinct within/cross pairs."""
    K, M, n = samples.shape
    counts = F.one_hot(samples.long(), alphabet_size).sum(1).double()
    within = 1 - (counts * (counts - 1)).sum((1, 2)) / (M * (M - 1) * n)
    similarities = counts.flatten(1) @ counts.flatten(1).T / (M * M * n)
    mask = ~torch.eye(K, dtype=torch.bool)
    between = (1 - similarities)[mask].mean().item() if K > 1 else None
    return within, between


def diagnose(checkpoint, num_latents=32, samples_per_latent=100, chunk_size=32,
             seed=0, device="auto", out=None, bootstrap_samples=500):
    if num_latents < 2 or samples_per_latent < 2 or chunk_size < 1 or bootstrap_samples < 2:
        raise ValueError("Require >=2 latents/samples/bootstrap replicates and positive chunk-size")
    device = resolve_device(device)
    torch.set_num_threads(1)
    policy, state = load_checkpoint(checkpoint, device)
    policy.eval()
    seed_all(seed)
    latent = policy.latent_distribution
    if latent.enumerable:
        candidates = latent.enumerate().to(device)
        K = min(num_latents, len(candidates))
        bank = candidates if K == len(candidates) else candidates[torch.randperm(len(candidates), device=device)[:K]]
    else:
        bank = latent.sample(num_latents, device)
        K = len(bank)
    if K < 2:
        raise ValueError("At least two distinct latent categories are needed for between-latent diversity")
    suffix = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    path = Path(out) if out else Path(checkpoint).parent / f"latent-specialization-k{K}-m{samples_per_latent}-s{seed}-{suffix}"
    path.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    draws, contributions = [], []
    with torch.no_grad():
        for k, u in enumerate(bank):
            U = u.expand(samples_per_latent, *u.shape)
            X = policy.sample(U)
            information = []
            for chunk in X.split(chunk_size):
                log_prob = policy.log_prob_matrix(chunk, bank)
                information.append(log_prob[:, k] - (log_prob.logsumexp(1) - math.log(K)))
            draws.append(X.cpu())
            contributions.append(torch.cat(information).cpu().double())
            print(f"LATENT index={k+1} total={K} samples={len(X)}", flush=True)
    X, information = torch.stack(draws), torch.stack(contributions)
    within, between = diversity(X, policy.alphabet_size)
    # Resample solutions within each fixed latent stratum. Pairwise distances
    # are dependent; never treat the M*(M-1)/2 distances as independent draws.
    generator = torch.Generator().manual_seed(seed + 1)
    bootstrapped = []
    rows = torch.arange(K)[:, None]
    for _ in range(bootstrap_samples):
        ids = torch.randint(samples_per_latent, (K, samples_per_latent), generator=generator)
        w, b = diversity(X[rows, ids], policy.alphabet_size)
        bootstrapped.append([w.mean().item(), b, b - w.mean().item(), information[rows, ids].mean().item()])
    intervals = torch.tensor(bootstrapped, dtype=torch.float64).quantile(torch.tensor([.025, .975], dtype=torch.float64), dim=0)
    mi = information.mean().item()
    mi_se = math.sqrt(information.var(1, unbiased=True).sum().item() / (K * K * samples_per_latent))
    result = {
        "checkpoint": str(Path(checkpoint).resolve()), "latent_type": latent.kind,
        "num_fixed_latents": K, "samples_per_latent": samples_per_latent, "seed": seed,
        "within_latent_diversity": within.mean().item(), "between_latent_diversity": between,
        "between_minus_within": between - within.mean().item(),
        "estimated_mi_nats": mi, "estimated_mi_bits": mi / math.log(2),
        "mi_standard_error_conditional_on_bank": mi_se,
        "within_diversity_ci95": intervals[:, 0].tolist(), "between_diversity_ci95": intervals[:, 1].tolist(),
        "between_minus_within_ci95": intervals[:, 2].tolist(), "estimated_mi_nats_ci95": intervals[:, 3].tolist(),
        "diversity_definition": "mean normalized Hamming distance, excluding self pairs within each latent",
        "mi_definition": "I(C;X | fixed_bank), C uniform on selected latent indices; marginal density exactly summed over bank",
        "mi_scope": "full fixed prior" if latent.enumerable and K == len(latent.enumerate()) else "selected finite latent bank only; not full-prior I(U;X)",
        "ci_method": "stratified solution bootstrap conditional on the fixed bank; approximate percentile 95% intervals",
        "bootstrap_samples": bootstrap_samples, "sampled_solutions": K * samples_per_latent,
        "objective_evaluations": 0, "optimizer_updates": 0, "elapsed": perf_counter() - start,
    }
    write_json(path / "latent_specialization.json", result)
    logger = CSVLogger(path / "latent_specialization.csv", ["latent_index", "within_diversity", "mean_log_likelihood_ratio"])
    try:
        for k in range(K):
            logger.write({"latent_index": k, "within_diversity": within[k].item(),
                          "mean_log_likelihood_ratio": information[k].mean().item()})
    finally:
        logger.close()
    np.savez_compressed(path / "latent_samples.npz", latents=bank.cpu().numpy(), solutions=X.numpy(),
                        log_likelihood_ratios=information.numpy())
    print("DONE " + json.dumps({key: result[key] for key in ["within_latent_diversity", "between_latent_diversity",
        "between_minus_within", "estimated_mi_nats", "estimated_mi_nats_ci95"]}) + f" out={path}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--num-latents", type=int, default=32)
    p.add_argument("--samples-per-latent", type=int, default=100)
    p.add_argument("--chunk-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--bootstrap-samples", type=int, default=500)
    p.add_argument("--out")
    args = p.parse_args()
    try:
        diagnose(**vars(args))
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
