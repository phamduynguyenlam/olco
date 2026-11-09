# Online latent-conditioned policy learning

README.md is intentionally empty at the repository owner's request. This file
keeps reproducible commands and the experimental conventions available.

Implementation modules live directly in the project root: `run.py` contains
configuration and argparse, `trainer.py` owns the online loop, and `utils.py`
provides logging, seeds, timing, checkpoints, and evaluation counters.
Problem implementations live in `benchmarks/`; tests and results remain in
`tests/` and `runs/`. Previously saved local checkpoints still load through
`trainer.load_checkpoint` after the layout change.

Install the local package and test dependencies with Python 3.10 or newer:

```text
python -m pip install -e ".[dev]"
python -m pytest -q
python run.py --help
python run.py
```

Every `run.py` invocation creates a fresh randomly initialized network and Adam
optimizer. Training is online for one instance; there is no pretraining, replay
dataset, preference model, pretrained weight, PPO objective, or KL penalty.
`auto` selects CUDA when available. Explicit `--device cpu` is supported.
The default is a single optimizer update per fresh population, raw rewards,
a moving average baseline computed exclusively from previous batches, no
dropout, and no reward caching.

## Examples

These commands work as single lines on Windows and Linux. Explicit output
directories must be new. Omit `--out` for a unique named directory in `runs/`.

```text
python run.py --problem qubo --n 32 --latent none --estimator joint --budget 4096 --seed 0
python run.py --problem nk --n 16 --epistasis 2 --latent categorical --num-latents 4 --estimator exact --budget 4096 --instance-seed 123 --seed 0
python run.py --problem nk3 --n 16 --epistasis 2 --latent fixed-permutation --num-latents 4 --estimator exact --budget 4096
python run.py --problem qubo --n 16 --latent random-permutation --estimator mc --mc-latents 32 --budget 4096
python run.py --problem nk3 --n 16 --epistasis 2 --latent continuous --latent-dim 8 --estimator mc --mc-latents 32 --budget 4096
python run.py --problem qubo --n 16 --latent categorical --num-latents 4 --estimator cross-is --updates-per-batch 3 --budget 4096
python run.py --problem nk3 --n 16 --epistasis 2 --latent continuous --latent-dim 8 --estimator cross-is --mc-latents 16 --updates-per-batch 2 --budget 4096
python run.py --problem qubo --n 4 --latent categorical --estimator exact --budget 128 --batch-size 16 --diag-every 1 --diag-samples 16
python scripts/sweep_phase1.py --n 8 --epistasis 2 --budget 128 --seeds 0 1 --instances 0 1 --latent-counts 2 4 --latent-dims 2 4 --mc-latents 1 8
python scripts/sweep_phase1.py --dry-run
python plot.py runs --out figures --bootstrap-samples 1000
```

For fair paired comparisons, hold the problem, dimension, epistasis, instance
source, instance ID, instance seed, architecture, training seed, batch size,
utility, caching setting, and budget fixed across estimators. The sweep script
does this automatically. It varies latent count/dimension and L separately.
It runs each experiment through `run.py` and stops on a failed child process.
`--dry-run` prints commands without creating directories or training.
The same architecture and initialization are used across estimators for a
given latent configuration. Parameter counts are recorded; categorical
embedding tables grow with K, so comparisons across K also change capacity.

## Priors and likelihoods

The policy predicts categorical variables with a shared MLP. Inputs include
one-hot visible solution values, a visibility mask, the next variable identity,
and learned conditioning. Unassigned values are masked before the MLP.
`log_prob` reconstructs each sequence under its actual generation order.
Permutation latents change the order of assignment, as well as conditioning.
Categorical/continuous/no-latent policies use the natural variable ordering.
Dropout is rejected because independent dropout masks would invalidate the
likelihoods used for the on-policy estimator comparison.

| Latent | Prior | Joint | Exact | MC | Cross-IS |
| --- | --- | --- | --- | --- | --- |
| none | one constant | yes | yes | yes | yes |
| categorical | fixed uniform K; learned embeddings | yes | yes | yes | yes |
| fixed-permutation | fixed uniform K distinct orders | yes | yes | yes | yes |
| random-permutation | uniform random order | yes | rejected | yes | yes, finite proposal bank |
| continuous | standard normal in d dimensions | yes | rejected | yes | yes, finite proposal bank |

The random-permutation space is never enumerated. L is independent of population
size, finite latent count, and continuous latent dimension.

Joint PG uses the sampled generation latent. Exact marginal PG differentiates
`logsumexp(log_prior + conditional_log_probability)` over the finite prior.
MC marginal PG draws independent prior proposals and differentiates a
log-mean-exp approximation. Its finite-L gradient is generally biased and is
not automatically Rao-Blackwellized. Posterior proposal weights from MC are
approximations, not exact latent posterior probabilities.

Cross-IS uses full-solution ratios, without self-normalization. For finite
enumerable priors, its frozen proposal is the exact old prior mixture and its
target is the exact current mixture. The detached ratio `qbar_new/qbar_old`
multiplies the gradient of `log(qbar_new)`. This equals the sum over all target
latents weighted by `p(u) q_new(x|u)/qbar_old(x)`.

For nonenumerable priors, each fresh Cross-IS batch first draws an L-element
proposal bank from the unchanged prior. Generation draws uniformly from that
bank. Conditional on the bank, the behavior marginal is an exactly evaluable
finite mixture of the frozen old policy. Target latents are sampled separately
from the true fixed prior on each update. If `m_new(x)` is their log-mean-exp
density, the gradient uses `m_new(x)/q_behavior(x) * grad log m_new(x)`. The
normalization cancels, leaving the MC average of full target density scores
divided by the exact behavior mixture. Taking the expectation over the
independent target latents recovers the true prior-mixture gradient. This
proposal design avoids substituting a noisy denominator for the true behavior
density. It changes within-population dependence relative to joint/MC sampling;
log this distinction when interpreting estimator comparisons.

Without clipping, Cross-IS is unbiased at fixed target parameters for raw
rewards and an action-independent baseline, including finite target L with the
proposal-bank design. `--importance-clip` caps the complete marginal ratio
and introduces bias. Multiple updates are accepted only for Cross-IS and reuse
the frozen old behavior marginal, never a chosen latent's conditional density.

`normalized` and `rank` utilities use batch-dependent transformations. They
are ablations of the objective and do not estimate the same raw-fitness
gradient. Rank utilities use midranks for ties. Rewards, baseline values,
actions, stored behavior likelihoods, and diagnostic weights are detached.

## Benchmarks and budgets

QUBO always maximizes `-(2x-1)^T Q (2x-1)`, including generated symmetric
matrices. NK and NK3 maximize mean table contributions. NK3 has alphabet size
3; its epistasis K is independent of that alphabet size. Table indices use
base-D digits in most-significant-first neighborhood order, matching RL-EDA.

Generated instances use a local NumPy RNG seeded by `instance_seed` plus a
stable SHA-256-derived offset from `instance`. Their identity does not depend
on optimizer seed. Checkpoints include the benchmark data, and `config.json`
records instance identity, source, and file digest where applicable.

Local formats supported:

- QUBO: readable `PUBOI_TERMS_V1` `.txt` coefficient lists, `.npy` symmetric matrix, JSON matrix or `{"Q": matrix}`, and RL-EDA
  PUBOi `{"problem": {"n": ..., "terms": [{"w": ..., "ids": [...]}]}}`.
  PUBOi conversion matches RL-EDA's `WalshExpansion.to_symmetric_Q`: singleton
  coefficients go on the diagonal, pair coefficients split in half across
  the symmetric off-diagonal, constants are ignored, and repeated identical
  terms are accumulated. Higher-order terms are rejected.
- NK/NK3: `.npz` with `neighbors` and `tables`, or RL-EDA text: header `n K [D]`,
  followed by n*(K+1) integer neighbor indices and n*D^(K+1) table values.
  Header D defaults to 2. Neighbors must include the locus and be distinct.

The repository includes **180 reference QUBO instances** as TXT files in
`instances/QUBO/`, converted losslessly from the RL-EDA directory at commit
`eabe59991cc974290e03cbdbcb69e6f4a17ba2f0`. Sizes are n=64,128,256; each size has
types t=0..5 and instance IDs 1..10. `catalog.csv` indexes all files and records
original and converted checksums; `SOURCES.txt` records provenance and format.
Each TXT includes source metadata and one coefficient row per upstream term:

```text
PUBOI_TERMS_V1
n 64
terms 2
2 2 1 6
-3 2 5 50
```

This is a format illustration, not an extra benchmark instance. Each row is
`weight degree zero_based_indices...`; `2 2 1 6` means the upstream pair
coefficient is 2, so the evaluator constructs `Q[1,6]=Q[6,1]=1`.
Terms of degree 0 and 1 are also retained, with the same matrix-conversion
behavior as RL-EDA. Metadata such as upstream `objective=min` and `bound` are
preserved verbatim; reward evaluation remains the native maximization convention
above. All imported matrices were checked against the upstream conversion and
evaluated on 16 random solutions each.

Select these local reference instances explicitly (the default `generated`
source still produces Gaussian matrices):

```text
python run.py --problem qubo --n 64 --instance-source rl-eda --epistasis 0 --instance 1 --latent categorical --num-latents 16 --estimator exact --budget 10000 --batch-size 32 --lr 0.001 --seed 0 --device cuda
python run.py --problem qubo --n 128 --instance-source file --instance-path instances/QUBO/puboi_evo_n_128_t_3_i_5.txt --budget 10000
```

For QUBO, `--instance-source rl-eda` defaults to the bundled `instances/QUBO/`
directory. `--epistasis` selects the file's type t, rather than NK interactions.
Reference IDs begin at **1**, so `--instance 0` is rejected instead of silently
remapped. Explicit directory loading prefers `.txt` over `.json` when both
exist. To reproduce conversion from a local checkout of the pinned RL-EDA repo:

```text
python scripts/import_rl_eda_qubo.py --source-dir PATH_TO_RL_EDA/source_code/instances/QUBO --commit eabe59991cc974290e03cbdbcb69e6f4a17ba2f0 --out instances/QUBO
```

The importer retains every term and metadata value, validates TXT round trips,
checks matrix and score equivalence, and refuses to overwrite different files.

```text
python run.py --problem qubo --n 64 --epistasis 0 --instance 1 --instance-source rl-eda --instance-path PATH_TO_INSTANCES --budget 4096
python run.py --problem nk --n 64 --epistasis 1 --instance 0 --instance-source rl-eda --instance-path PATH_TO_INSTANCES --budget 4096
python run.py --problem nk3 --n 64 --epistasis 1 --instance-source file --instance-path tests/fixtures/nk_64_1_3_0.txt --budget 128
```

`PATH_TO_INSTANCES` can be the RL-EDA instances root or the directory containing
the individual file. No external dataset is downloaded implicitly. The small
reference fixtures in `tests/fixtures/` are pinned to the source commit listed
in `SOURCES.txt`. Source conventions are linked in `NOTICE.txt`.

The stopping budget counts **attempted queries**, including duplicate samples
and cache hits. Caching defaults off; then actual objective evaluations equal
FE. With caching on, the same query budget applies and actual objective
evaluations can be lower. Logs distinguish queries, actual evaluations, unique
solutions, and duplicates. The final population is truncated to the remaining
query budget. Sampling duplicates always consumes queries, preventing infinite
loops even after search-space exhaustion.

## Logs, checkpoints, diagnostics, and figures

### Frozen paired gradient comparison

Use `--mode diagnose-gradient` to compare Joint PG and Exact Marginal PG at
**one fixed policy**. The default mode remains `train`.

```text
python run.py --mode diagnose-gradient --problem qubo --n 64 --latent categorical --num-latents 4 --diag-batches 200 --diag-batch-size 32 --reference-batches 2000 --diag-seed 0 --device cuda --out runs/qubo64-paired-gradients
python run.py --mode diagnose-gradient --checkpoint runs/MY_RUN/checkpoint.pt --diag-batches 200 --diag-batch-size 32 --reference-batches 2000 --diag-seed 1 --save-gradients --out runs/checkpoint-paired-gradients
python run.py --mode diagnose-gradient --problem nk3 --n 4 --epistasis 1 --latent fixed-permutation --num-latents 4 --diag-batches 200 --diag-batch-size 32 --diag-baseline 0.5 --device cpu
```

With a checkpoint, the saved network weights, architecture, prior (including
the actual fixed permutation set), and benchmark instance take precedence over
fresh-policy CLI settings. The diagnostic mode never constructs an optimizer,
loads optimizer state into an optimizer, updates parameters, or rewrites the
checkpoint. Without a checkpoint, `--seed` controls fresh policy initialization;
`--diag-seed` independently controls diagnostic sampling. Policies run in eval
mode, with autograd enabled solely to extract score gradients. Parameter values
are checked to remain bitwise unchanged.

Each of `--diag-batches` (default 200) independent populations has
`--diag-batch-size` (default 32) latent-solution pairs. Each solution's raw native
reward is evaluated once and reused in both estimators. Both gradients use
exactly the same batch and fixed scalar baseline. `--diag-baseline` explicitly
sets that scalar; by default it is the saved checkpoint baseline or zero for a
fresh network. `--baseline none` selects zero unless `--diag-baseline` is set.
No running EMA is updated during the comparison. Normalized/rank utilities
are rejected to preserve an unbiased comparison for the fixed raw-fitness
objective. Continuous and random-permutation priors are rejected because their
latent sets cannot be exactly marginalized. No-latent, categorical, and
fixed-permutation priors are supported.

The reference is exhaustive when the search space has at most 4096 solutions
and at most 65536 solution-latent combinations. Otherwise,
`--reference-batches` additional independent populations (default 2000) provide
an Exact Marginal PG Monte Carlo reference. These use a separate RNG stream
with seed `(diag_seed + 1) mod 2**32`. The output reports the reference mean's
standard-error norm and variance trace. A Monte Carlo reference is an estimate;
increase reference batches until its reported uncertainty is suitably small.
The exhaustive reference is evaluated at native numerical precision.

Outputs in a new directory are:

- `gradient_diagnostics.json`: both mean-gradient vectors; sample covariance
  traces and bootstrap standard errors/95% intervals; variance reduction ratio
  (Joint trace / Exact trace); norm and cosine similarity of the mean gradients;
  paired mean-difference vector and coordinate standard errors; MSE to the
  reference; reference uncertainty; parameter ordering; frozen policy metadata;
  baseline; checkpoint digest; and evaluation counts.
- `gradient_diagnostics.csv`: one row per paired population, including reward
  mean, fixed baseline, both gradient norms, their paired difference norm and
  cosine similarity, squared errors to the reference, and cumulative paired
  diagnostic evaluations.
- `gradient_vectors.npz`, when `--save-gradients` is supplied: `joint` and
  `exact_marginal` arrays shaped `[diag_batches, parameters]`, plus `reference`.
  Parameter names, shapes, and offsets are listed in the JSON.

Uncertainty uses 1000 paired nonparametric batch bootstrap replicates. The same
resampled population indices are used for both estimators and for the variance
ratio. The mean-difference norm interval uses a centered bootstrap confidence
ball, rather than a percentile interval that could exclude zero simply because
norms are positive. These are approximate finite-sample intervals. The vector
mean's standard-error norm is `sqrt(trace(Cov(g_joint - g_exact))/diag_batches)`.
Undefined cosine similarities or variance ratios (zero norms/variance) are
reported as null. MSE to an MC reference contains reference sampling noise;
an additional `gradient_mse_reference_noise_corrected` subtracts the estimated
reference mean variance and can be negative in finite samples. The reported
MSE standard error is conditional on the independently estimated reference.

`optimization_fe` is always zero in this mode. Paired population evaluations,
reference evaluations, and their total are reported separately, with caching
disabled. Prior checkpoint optimization FE is reported separately and left
untouched. Diagnostic counts are unrelated to the training `--budget`.

### Training outputs

For a fixed-checkpoint latent specialization check (no optimization or objective
queries), run:

```text
python scripts/diagnose_latent.py --checkpoint runs/MY_RUN/checkpoint.pt --num-latents 32 --samples-per-latent 100 --device cuda
```

This reports normalized within- and between-latent Hamming diversity, their
difference, and Monte Carlo mutual information for the uniform mixture of the
selected fixed latent bank. For finite priors with fewer than 32 categories,
all available categories are used; categories are selected without replacement.
For continuous priors, the bank MI is `I(C;X | bank)`, where C selects one of
the chosen latent values, rather than the full-prior `I(U;X)`. The mixture
likelihood for that bank is exactly summed. Approximate 95% intervals use a
solution bootstrap stratified by latent, conditional on the bank; they do not
capture variation across different bank draws. Use multiple `--seed` values to
check sensitivity to bank selection. `--chunk-size` controls likelihood memory,
and `--bootstrap-samples` defaults to 500.

Outputs are `latent_specialization.json`, per-latent `latent_specialization.csv`,
and `latent_samples.npz` containing the actual bank, generated solutions, and
sample log-likelihood ratios. A unique default directory is created inside the
checkpoint's run folder. Explicit `--out` paths must be new.

Every run writes `config.json`, `metrics.csv`, `summary.json`, and
`checkpoint.pt`. Diagnostics additionally write `diagnostics.csv`.
Metrics are recorded after **every batch** with the cumulative FE count;
`log_every` controls terminal output only. Best solutions retain the native
maximization score. Terminal output is one-line `key=value`, without progress
bars. Checkpoints contain policy and optimizer states, latent prior, instance,
budget counters/cache, baseline, RNG states, step, and incumbent. A trusted
local checkpoint can be reconstructed for evaluation as follows; training
always starts fresh through `run.py`:

```python
from trainer import load_checkpoint
policy, state = load_checkpoint("runs/MY_RUN/checkpoint.pt", device="cpu")
U = policy.latent_distribution.sample(64, "cpu")
X = policy.sample(U)
scores = state["benchmark"].evaluate(X)
```

Diagnostic intervals are in batches. Measurements are taken at pre-update
parameters with independent populations. They never populate the optimizer's
`.grad` fields, and RNG state is restored afterward. Gradient variance is the
covariance trace across `diag_samples` independent batch-gradient replicates.
MSE is mean squared Euclidean error to the exact raw-fitness gradient when
the prior is enumerable and the search space has at most 4096 solutions.
Otherwise MSE/reference fields are missing; no approximate reference is
silently presented as exact. Raw-reference MSE for utility ablations includes
the changed objective. The squared error of the mean replicate gradient is
also logged as `gradient_bias_squared`; it includes finite-replicate noise
and is not a noise-corrected population bias estimate.

Diagnostic and reference oracle accesses are counted separately in the
diagnostics CSV and excluded from optimization FE. `latent_computation_budget`
counts conditional variable predictions per gradient replicate (B*L*n,
including a second likelihood pass for Cross-IS behavior evaluation). Sampling
work and the exact-reference calculation are excluded from that axis.
Posterior ESS, posterior overlap, importance ESS, and duplicate rate are
reported where applicable. Cross-IS diagnostics measure the freshly sampled
behavior at the current pre-update parameters, rather than later reused-batch
updates. Importance ESS is computed from the applied weights after clipping.

Plotting reads actual logs recursively. It writes PDF and 300 dpi PNG figures
for best/mean fitness versus FE, best fitness versus time, gradient MSE versus
latent computation, variance versus FE, final fitness versus latent count or
dimension, and ESS/overlap traces when the corresponding logs exist. Missing
diagnostics yield no invented curves. Problem sizes, objective/budget and
training settings are separated into groups. Within each group, seeds are
averaged within instances, then instances receive equal weight; 95% intervals
use a hierarchical bootstrap of instances and seeds. Repeated runs sharing
instance and seed are averaged first. One run has no uncertainty band.
Learning curves use a shared observed range and last-observation carry-forward.
The MSE-versus-computation figure averages logged diagnostic snapshots at each
observed computation budget, so matching training stages is the caller's
responsibility. `manifest.json` lists the source runs and group settings.

## Validation

The test suite exhaustively enumerates binary spaces through n=8 and ternary
spaces at n=4. It checks conditional normalization, sample frequencies,
permutation visibility/teacher forcing, exact mixtures, posterior score
identities, raw expected-fitness gradient expectations, Rao-Blackwell covariance,
MC convergence, full-solution off-policy gradients, proposal-bank correction,
reward/behavior detachment, actual reference instance files, deterministic
training, partial batches, caching duplicates, checkpoint reload, logging,
diagnostic isolation, plotting, and all compatible latent/estimator pairs on
QUBO/NK/NK3. CUDA smoke tests run when hardware is available.
