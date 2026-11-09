"""Exhaustive reference gradients on tiny spaces, never used by the optimizer."""
import itertools
import math
from dataclasses import replace
import hashlib
from pathlib import Path
import numpy as np
import torch
from estimators import (Batch, exact_marginal, make_estimator,
                        JointPGEstimator, ExactMarginalPGEstimator)
from rewards import RewardProcessor


def search_space(dimension, alphabet_size, device="cpu"):
    return torch.tensor(list(itertools.product(range(alphabet_size), repeat=dimension)), device=device)


def flat_gradient(value, policy, retain_graph=False):
    parameters = tuple(policy.parameters())
    parts = torch.autograd.grad(value, parameters, retain_graph=retain_graph, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(parameters, parts)])


def reference_gradient(policy, benchmark, latent_distribution):
    if benchmark.alphabet_size ** benchmark.dimension > 4096:
        raise ValueError("Exact diagnostic space exceeds 4096 solutions")
    X = search_space(benchmark.dimension, benchmark.alphabet_size, next(policy.parameters()).device)
    log_prob, _ = exact_marginal(policy, X, latent_distribution)
    rewards = benchmark.evaluate(X).detach()
    return flat_gradient((log_prob.exp() * rewards).sum(), policy).detach()


DIAGNOSTIC_FIELDS = ["fe", "step", "elapsed", "grad_var", "grad_mse", "gradient_bias_squared",
                     "reference_available", "reference_objective", "latent_ess", "latent_overlap", "importance_ess",
                     "duplicate_rate", "mc_latents", "latent_evaluations", "latent_computation_budget",
                     "replicates", "diagnostic_oracle_calls", "diagnostic_reference_oracle_calls"]


def gradient_diagnostics(policy, benchmark, latent, config, baseline):
    """Independent batch-gradient replicates at the CURRENT parameters.

    Variance is the covariance trace (sum over parameter coordinates), MSE is
    mean squared Euclidean error to the raw-fitness gradient, when available.
    All oracle calls here are separate from optimization and explicitly logged.
    fork_rng ensures enabling diagnostics does not change the training samples.
    """
    device = next(policy.parameters()).device
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        can_reference = latent.enumerable and benchmark.alphabet_size ** benchmark.dimension <= 4096
        reference = reference_gradient(policy, benchmark, latent) if can_reference else None
        estimator = make_estimator(config.estimator)
        gradients, diagnostics, solutions = [], [], []
        for _ in range(config.diag_samples):
            behavior_candidates = None
            if config.estimator == "cross-is" and not latent.enumerable:
                behavior_candidates = latent.sample(config.mc_latents, device)
                U = behavior_candidates[torch.randint(len(behavior_candidates),(config.batch_size,),device=device)]
            else:
                U = latent.sample(config.batch_size, device)
            X = policy.sample(U)
            reward = benchmark.evaluate(X).detach()
            processor = RewardProcessor(config.utility, config.baseline)
            processor.value = baseline
            behavior_log_prob = None
            if config.estimator == "cross-is":
                with torch.no_grad():
                    if behavior_candidates is None:
                        behavior_log_prob = exact_marginal(policy, X, latent)[0].detach()
                    else:
                        behavior_log_prob = (policy.log_prob_matrix(X,behavior_candidates).logsumexp(1)
                                             - math.log(len(behavior_candidates))).detach()
            result = estimator.estimate(policy, Batch(X, U, processor.advantages(reward), behavior_log_prob), latent, config)
            gradients.append(-flat_gradient(result.loss, policy).detach())
            diagnostics.append(result.diagnostics)
            solutions.extend(map(tuple, X.detach().cpu().tolist()))
        G = torch.stack(gradients)
        variance = G.var(0, unbiased=True).sum().item() if len(G) > 1 else None
        mse = (G - reference).square().sum(1).mean().item() if reference is not None else None
        bias = (G.mean(0) - reference).square().sum().item() if reference is not None else None
        L = 1 if config.estimator == "joint" else config.mc_latents if config.estimator == "mc" or not latent.enumerable else latent.num_latents
        multiplier = 2 if config.estimator == "cross-is" else 1
        def average(key):
            values = [d[key] for d in diagnostics if key in d]
            return sum(values) / len(values) if values else None
        return {"grad_var": variance, "grad_mse": mse, "gradient_bias_squared": bias,
                "reference_available": can_reference, "reference_objective": "raw_fitness",
                "latent_ess": average("latent_ess"), "latent_overlap": average("latent_overlap"),
                "importance_ess": average("importance_ess"),
                "duplicate_rate": 1 - len(set(solutions)) / len(solutions),
                "mc_latents": config.mc_latents, "latent_evaluations": L,
                "latent_computation_budget": config.batch_size * L * benchmark.dimension * multiplier,
                "replicates": config.diag_samples,
                "diagnostic_oracle_calls": len(solutions),
                "diagnostic_reference_oracle_calls": benchmark.alphabet_size ** benchmark.dimension if can_reference else 0}


def paired_policy_gradients(policy, batch, latent, config):
    """Ascent gradients using the identical X, U, advantages, and parameters."""
    joint = JointPGEstimator().estimate(policy, batch, latent, config)
    joint_gradient = -flat_gradient(joint.loss, policy).detach()
    marginal = ExactMarginalPGEstimator().estimate(policy, batch, latent, config)
    marginal_gradient = -flat_gradient(marginal.loss, policy).detach()
    return joint_gradient, marginal_gradient


def _cosine(left, right):
    denominator = left.norm() * right.norm()
    return (left.dot(right) / denominator).clamp(-1, 1).item() if denominator > 0 else None


def summarize_paired_gradients(joint, marginal, seed=0, bootstrap_samples=1000):
    """Paired batch bootstrap using Gram matrices, avoiding full covariance matrices.

    A centered paired-bootstrap confidence ball gives an approximate 95% CI
    for the norm of the population mean difference, including near the null.
    The vector-mean SE norm is sqrt(trace(Cov(g_joint-g_exact))/N).
    """
    joint = torch.as_tensor(joint, dtype=torch.float64, device="cpu")
    marginal = torch.as_tensor(marginal, dtype=torch.float64, device="cpu")
    if joint.ndim != 2 or joint.shape != marginal.shape or len(joint) < 2:
        raise ValueError("Paired gradients must have identical [N,P] shapes with N >= 2")
    if not torch.isfinite(joint).all() or not torch.isfinite(marginal).all():
        raise ValueError("Nonfinite diagnostic gradients")
    N = len(joint)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    draws = torch.randint(N, (bootstrap_samples, N), generator=generator)
    counts = torch.zeros(bootstrap_samples, N, dtype=torch.float64)
    counts.scatter_add_(1, draws, torch.ones_like(draws, dtype=torch.float64))
    weights = counts / N

    def interval(values):
        low, high = torch.quantile(values, torch.tensor([.025, .975], dtype=torch.float64)).tolist()
        return [low, high]

    def statistics(gradients):
        mean = gradients.mean(0)
        centered = gradients - mean
        gram = centered @ centered.T
        squared_norms = gram.diagonal()
        variance = squared_norms.sum() / (N - 1)
        bootstrap_mean_square = ((weights @ gram) * weights).sum(1).clamp_min(0)
        bootstrap_variance = (N / (N - 1) * (weights @ squared_norms - bootstrap_mean_square)).clamp_min(0)
        return {
            "mean_gradient": mean.tolist(), "mean_gradient_norm": mean.norm().item(),
            "covariance_trace": variance.item(),
            "covariance_trace_standard_error": bootstrap_variance.std(unbiased=True).item(),
            "covariance_trace_ci95": interval(bootstrap_variance),
            "mean_gradient_standard_error_norm": math.sqrt(variance.item() / N),
        }, bootstrap_variance

    joint_stats, joint_variances = statistics(joint)
    marginal_stats, marginal_variances = statistics(marginal)
    differences = joint - marginal
    difference_mean = differences.mean(0)
    difference_norm = difference_mean.norm().item()
    centered = differences - difference_mean
    difference_gram = centered @ centered.T
    bootstrap_error_norms = ((weights @ difference_gram) * weights).sum(1).clamp_min(0).sqrt()
    radius = torch.quantile(bootstrap_error_norms, .95).item()
    per_parameter_se = centered.square().sum(0).div(N * (N - 1)).sqrt()
    valid = marginal_variances > 0
    ratio_draws = joint_variances[valid] / marginal_variances[valid]
    exact_variance = marginal_stats["covariance_trace"]
    return {
        "joint": joint_stats, "exact_marginal": marginal_stats,
        "variance_reduction_ratio": joint_stats["covariance_trace"] / exact_variance if exact_variance > 0 else None,
        "variance_reduction_ratio_definition": "joint covariance trace / exact marginal covariance trace",
        "variance_reduction_ratio_ci95": interval(ratio_draws) if len(ratio_draws) else None,
        "variance_ratio_finite_bootstrap_replicates": int(valid.sum()),
        "mean_gradient_difference": difference_mean.tolist(),
        "mean_gradient_difference_norm": difference_norm,
        "mean_gradient_difference_standard_error": per_parameter_se.tolist(),
        "mean_gradient_difference_standard_error_norm": per_parameter_se.norm().item(),
        "mean_gradient_difference_norm_ci95": [max(0.0, difference_norm - radius), difference_norm + radius],
        "mean_gradient_difference_confidence_ball_radius95": radius,
        "mean_gradient_cosine_similarity": _cosine(joint.mean(0), marginal.mean(0)),
        "uncertainty_method": "paired nonparametric batch bootstrap; centered confidence ball for mean-difference norm",
        "bootstrap_samples": bootstrap_samples,
    }


def diagnose_gradient(config):
    """Compare Joint and Exact PG at one fixed policy; never construct an optimizer."""
    from run import Config
    from trainer import load_checkpoint
    from benchmarks import make_benchmark
    from latents import make_latent
    from policy import ConditionalAutoregressivePolicy
    from utils import CSVLogger, line, output_directory, perf_counter, resolve_device, seed_all, write_json

    config.validate()
    if config.mode != "diagnose-gradient":
        raise ValueError("diagnose_gradient requires --mode diagnose-gradient")
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    seed_all(config.seed)
    payload = None
    if config.checkpoint:
        policy, payload = load_checkpoint(config.checkpoint, device)
        benchmark, latent = payload["benchmark"], payload["latent"]
        policy_config = Config(**payload["config"])
    else:
        benchmark = make_benchmark(config)
        latent = make_latent(config)
        policy_config = config
        policy = ConditionalAutoregressivePolicy(benchmark.dimension, benchmark.alphabet_size, latent,
            config.hidden, config.layers, config.embedding_dim, config.dropout).to(device)
    if not latent.enumerable:
        raise ValueError("diagnose-gradient requires enumerable finite latents for Exact Marginal PG")
    baseline = config.diag_baseline
    if baseline is None:
        baseline = float(payload.get("baseline", 0.0)) if payload and config.baseline != "none" else 0.0
    if not math.isfinite(baseline):
        raise ValueError("Fixed diagnostic baseline must be finite")
    # Autograd stays enabled to measure scores; parameter VALUES stay fixed.
    policy.eval()
    initial_state = {name: value.detach().clone() for name, value in policy.state_dict().items()}
    parameter_layout, offset = [], 0
    for name, parameter in policy.named_parameters():
        parameter_layout.append({"name": name, "shape": list(parameter.shape), "offset": offset, "size": parameter.numel()})
        offset += parameter.numel()
    directory_config = replace(policy_config, mode=config.mode, estimator="joint-vs-exact", out=config.out)
    out = output_directory(directory_config)
    start = perf_counter()
    line("DIAG_CONFIG", {"latent": latent.kind, "instance": benchmark.instance_id, "parameters": offset,
        "batches": config.diag_batches, "batch_size": config.diag_batch_size, "baseline": baseline,
        "diag_seed": config.diag_seed, "optimization_fe": 0, "out": str(out)})
    seed_all(config.diag_seed)
    joint_gradients, marginal_gradients, rows = [], [], []
    interval = max(config.log_every, config.diag_batches // 10)
    for index in range(config.diag_batches):
        U = latent.sample(config.diag_batch_size, device)
        X = policy.sample(U)
        values = benchmark.evaluate(X).detach()
        batch = Batch(X, U, (values - baseline).detach())
        joint, marginal = paired_policy_gradients(policy, batch, latent, config)
        joint, marginal = joint.cpu().double(), marginal.cpu().double()
        joint_gradients.append(joint)
        marginal_gradients.append(marginal)
        rows.append({"batch": index + 1, "batch_size": len(X), "baseline": baseline,
            "mean_reward": values.mean().item(), "joint_gradient_norm": joint.norm().item(),
            "exact_marginal_gradient_norm": marginal.norm().item(),
            "paired_gradient_difference_norm": (joint - marginal).norm().item(),
            "paired_gradient_cosine_similarity": _cosine(joint, marginal),
            "paired_diagnostic_objective_evaluations": (index + 1) * len(X), "optimization_fe": 0})
        if (index + 1) % interval == 0 or index + 1 == config.diag_batches:
            line("DIAG", {"batches": index + 1, "diagnostic_evaluations": (index + 1) * len(X),
                          "optimization_fe": 0, "elapsed": perf_counter() - start})
    joint_gradients, marginal_gradients = torch.stack(joint_gradients), torch.stack(marginal_gradients)

    # Separate stream and batches: no reference data is reused for the paired estimates.
    reference_seed = (config.diag_seed + 1) % (2**32)
    seed_all(reference_seed)
    states = benchmark.alphabet_size ** benchmark.dimension
    support_size = len(latent.enumerate())
    if states <= 4096 and states * support_size <= 65536:
        reference = reference_gradient(policy, benchmark, latent).cpu().double()
        reference_info = {"method": "exhaustive", "objective_evaluations": states,
            "batches": 0, "mean_gradient_standard_error_norm": 0.0, "mean_gradient_variance_trace": 0.0,
            "note": "Finite expected raw-fitness sum differentiated at the frozen parameters (native numerical precision)"}
    else:
        reference, second_moment = torch.zeros(offset, dtype=torch.float64), torch.zeros(offset, dtype=torch.float64)
        estimator = ExactMarginalPGEstimator()
        for index in range(config.reference_batches):
            U = latent.sample(config.diag_batch_size, device)
            X = policy.sample(U)
            values = benchmark.evaluate(X).detach()
            result = estimator.estimate(policy, Batch(X, U, (values - baseline).detach()), latent, config)
            gradient = -flat_gradient(result.loss, policy).detach().cpu().double()
            delta = gradient - reference
            reference += delta / (index + 1)
            second_moment += delta * (gradient - reference)
            if (index + 1) % max(1, config.reference_batches // 10) == 0 or index + 1 == config.reference_batches:
                line("REFERENCE", {"batches": index + 1, "diagnostic_evaluations": (index + 1) * len(X),
                                   "optimization_fe": 0, "elapsed": perf_counter() - start})
        mean_variance = second_moment.sum().item() / ((config.reference_batches - 1) * config.reference_batches)
        reference_info = {"method": "independent_monte_carlo_exact_marginal", "seed": reference_seed,
            "batches": config.reference_batches, "objective_evaluations": config.reference_batches * config.diag_batch_size,
            "mean_gradient_standard_error_norm": math.sqrt(max(0.0, mean_variance)),
            "mean_gradient_variance_trace": mean_variance,
            "note": "Estimated reference, not exact; MSE to this reference includes its independently estimated sampling error"}
    if not torch.isfinite(reference).all():
        raise ValueError("Nonfinite reference gradient")
    summary = summarize_paired_gradients(joint_gradients, marginal_gradients, seed=config.diag_seed)
    reference_info["mean_gradient"] = reference.tolist()
    for name, gradients in (("joint", joint_gradients), ("exact_marginal", marginal_gradients)):
        squared_errors = (gradients - reference).square().sum(1)
        summary[name]["gradient_mse_to_reference"] = squared_errors.mean().item()
        summary[name]["gradient_mse_standard_error_conditional_on_reference"] = squared_errors.std(unbiased=True).item() / math.sqrt(len(gradients))
        summary[name]["gradient_mse_reference_noise_corrected"] = squared_errors.mean().item() - reference_info["mean_gradient_variance_trace"]
        for row, value in zip(rows, squared_errors.tolist()):
            row[name + "_squared_error_to_reference"] = value
    unchanged = all(torch.equal(value, initial_state[name]) for name, value in policy.state_dict().items())
    if not unchanged:
        raise RuntimeError("Policy parameters changed during frozen diagnostics")
    paired_evaluations = config.diag_batches * config.diag_batch_size
    summary.update(mode=config.mode, objective="expected raw native objective value", gradient_direction="ascent",
        config=config.to_dict(), policy_config=policy_config.to_dict(), latent_metadata=latent.metadata,
        instance_id=benchmark.instance_id, instance_metadata=benchmark.instance_metadata,
        parameters=offset, parameter_layout=parameter_layout, fixed_baseline=baseline,
        policy_parameters_unchanged=unchanged, checkpoint_optimizer_state_modified=False,
        checkpoint_sha256=hashlib.sha256(Path(config.checkpoint).read_bytes()).hexdigest() if config.checkpoint else None,
        optimization_fe=0, checkpoint_optimization_fe=payload["counter"].queries if payload and "counter" in payload else 0,
        paired_objective_evaluations=paired_evaluations, reference_objective_evaluations=reference_info["objective_evaluations"],
        diagnostic_objective_evaluations=paired_evaluations + reference_info["objective_evaluations"],
        reference=reference_info, elapsed=perf_counter() - start, out=str(out))
    logger = CSVLogger(out / "gradient_diagnostics.csv", list(rows[0]))
    try:
        for row in rows:
            logger.write(row)
    finally:
        logger.close()
    if config.save_gradients:
        np.savez_compressed(out / "gradient_vectors.npz", joint=joint_gradients.numpy(),
                            exact_marginal=marginal_gradients.numpy(), reference=reference.numpy())
    write_json(out / "gradient_diagnostics.json", summary)
    line("DIAG_DONE", {"joint_variance": summary["joint"]["covariance_trace"],
        "exact_variance": summary["exact_marginal"]["covariance_trace"],
        "variance_ratio": summary["variance_reduction_ratio"],
        "mean_difference_norm": summary["mean_gradient_difference_norm"],
        "cosine": summary["mean_gradient_cosine_similarity"],
        "diagnostic_evaluations": summary["diagnostic_objective_evaluations"], "optimization_fe": 0,
        "elapsed": summary["elapsed"], "out": str(out)})
    return summary
