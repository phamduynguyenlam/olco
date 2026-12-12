# Anchor-conditioned improvement kernel

Code: [conditional_transfer/kernel.py](../conditional_transfer/kernel.py). Enabled with
`--algorithm sequential-ct-nll --kernel-mode distill|evaluate`. It requires the pairwise
classifier teacher, `--latent-dim 0`, natural generation order, no cross-training and a binary
problem (QUBO, NK, BoT).

## Kernel

For target bit `j`, with anchor `x` and the frozen policy `q` as the shared base:

```
logit K(x'_j = 1 | x'_<j, x) = logit q(x'_j = 1 | x'_<j)          (frozen)
                              + gamma * (2 x_j - 1)                 (copy bias)
                              + LoRA term                            (--kernel-train archive)
```

The bit probability is mixed with the uniform distribution by `--ppo-uniform-mix`, as for `q`.

- **Copy bias `gamma`.** Starts at `log((n - D_K) / D_K)`. After every kernel draw it is updated
  as `gamma += 0.5 * log((mean Hamming(x', x) + 0.5) / (D_K + 0.5))` and clamped to `[-10, 20]`,
  so the mean draw distance tracks `D_K` (`--kernel-distance`; 0 = the classifier's D, else
  `max(1, round(0.02 n))`).
- **Conditional LoRA.** The adapter adds `B_j A (2x - 1)` to the pre-activation of the first
  per-variable layer of `q`. `A` is `r x n` and shared over variables; `B_j` is `hidden x r`
  per variable. `r` is `--kernel-rank`, 8 by default (about 21k parameters at n=128 with
  hidden 20). `B` starts at zero, so the untrained kernel is exactly `q` times the copy bias.
- **Training.** Each population, after the policy update, every newly evaluated solution is
  compared with the archive. Each directed pair `(x, x')` with `f(x') != f(x)` and
  `Hamming >= 1` (no distance upper bound) is stored from the worse to the better solution (at most 200,000 pairs,
  uniformly subsampled). The adapter is then trained for
  `--kernel-steps` Adam steps (reset each population, `--kernel-lr`, gradient norm cap
  `--grad-clip`). Each step minimizes the per-variable mean NLL `-log K(x' | x) / n` on
  `--kernel-batch-size` pairs, drawn uniformly from those with `f(x') - f(x) > tau` (the
  classifier margin) regardless of distance. The base policy is frozen; only the adapter learns.
  With `--kernel-train none` there is no adapter and no pair archive.

## Modes

**distill.** The population is sampled from `q_b`, evaluated and trained by PPO, exactly as in
sequential-ct-nll. In the NLL phase:

With `--kernel-skip-ppo`, the policy skips PPO entirely, including classifier warmup. Once the
classifier is ready, it updates only through the kernel teacher NLL and its frozen-policy KL.
If `--kernel-train archive` is set, the LoRA adapter still receives its separate verified-pair
NLL update after the policy update. The existing `--ppo-epochs` setting does not apply to this mode.

1. For each evaluated anchor `x_a`, draw `--kernel-candidates` (default 32) candidates from
   `K(. | x_a)` built on the post-PPO policy.
2. Weight each candidate by the classifier-score transform `s(x', x_a)`, normalized within the
   anchor's own candidates. Because the candidates are drawn from `K` itself, this samples the
   teacher `T(x' | x_a) ∝ K(x' | x_a) s(x', x_a)`.
3. Run the NLL phase on these endpoints, with the usual KL to the frozen post-PPO policy.

No kernel candidate is evaluated. The teacher audit uses the same panel.

**evaluate.** Until the classifier has been fitted, the population comes entirely from `q_b`.
After that, each population of `B` rows is built as follows:

1. Draw `--kernel-q-rows` rows (default 5) from `q_b`, with the usual deduplication.
2. Take the next `B - kernel-q-rows` rows from the top archive elites, one row per elite. For
   each elite, draw `--kernel-candidates` candidates from `K`, built on `q_b`.
3. Sample one candidate per elite from the normalized score transform. Only candidates that are
   neither archived nor already in the batch can be picked.
4. If an elite has no such candidate, a fresh unevaluated `q_b` draw fills its row and counts
   as a behavior row.

All `B` rows are evaluated. The update fits the classifier and runs PPO on the behavior rows
(`--kernel-ppo-rows behavior`) or on every row (`all`; ratios to the frozen `q_b`, so kernel rows
are off-policy). There is no NLL phase and no teacher audit.

## Diagnostics

`metrics.csv` adds:

- `kernel_gamma`, `kernel_target_distance`, `kernel_candidate_distance_mean`,
  `kernel_candidate_unique_fraction`.
- With an adapter: `kernel_pairs`, `kernel_pairs_eligible`,
  `kernel_train_steps`, `kernel_nll_before`, `kernel_nll_after`, `kernel_adapter_norm`.
- In evaluate mode: `kernel_rows`, `kernel_fallback_rows`, `kernel_ppo_rows`,
  `kernel_selected_score_mean`, `kernel_selected_distance_mean`, `kernel_improvement_rate` and
  `kernel_batch_best_from_kernel`. `kernel_improvement_rate` is the fraction of kernel rows whose
  true fitness beats their anchor by more than `tau`.

RNG streams: 61 kernel draws and selection, 62 pair subsampling, 63 adapter batches, 64
fallback behavior draws.
