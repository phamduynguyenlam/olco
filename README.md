# OLCO: Online Latent Dependency Structures

Online black-box combinatorial optimization with a **random permutation,
sparse latent DAG, and bounded dense residual policy**. Every training run
starts with a new policy, graph prior, and Adam optimizer(s) for one instance.
There is no pretraining and no access to objective gradients or benchmark
interaction graphs.

Install from this source checkout with Python 3.10+:

```text
python -m pip install -e ".[dev]"
python -m pytest -q
python main_olco.py --help
python main_olco.py
```

PyTorch, NumPy, pandas, and matplotlib are runtime dependencies; pytest is a
development dependency. CPU and CUDA are supported (`--device auto` chooses
CUDA when available). Bundled benchmark data live in this source checkout.

## Code layout and logs

```text
main_olco.py                    CLI and configuration
eda_strategies/Abstract_EDA.py  Sampling/update interface
eda_strategies/FactoryStrategyEA.py
eda_strategies/OLCO.py          Generator, graph prior, and optimizer state
environment/runner.py          Online objective evaluation loop
environment/{qubo,nk,loaders}.py
utils/olco_utils.py             Sparse/dense neural policy
utils/structure_utils.py        Permutations and DAG distributions
utils/{estimators,rewards,diagnostics,logging_utils,checkpoints}.py
instances/                     Unmodified benchmark data
scripts/                       Sweeps, plotting, and baseline adapters
runs/                          Research results
```

`run.py`, `trainer.py`, and the former root modules are small compatibility
facades. The algorithm, defaults, FE convention, and `CONFIG / TRAIN / DONE`
terminal format are unchanged. Runs write `config.json`/`.txt`,
`metrics.csv`/`.txt` (every population), `summary.json`/`.txt` on completion,
and `checkpoint.pt`. `--log-every` controls only terminal output.

The independent RL-EDA clone in `baseline/RL-EDA` uses the same terminal format
when instrumented with:

```text
python scripts/patch_rl_eda_io.py
```

This repeatable patch preserves the upstream learning operations and legacy
100-FE result TXT. Next to that TXT, a directory with the same filename stem
holds `config.json`/`.txt`, `metrics.csv`/`.txt`, `training.log`,
`per_run_metrics.csv` (each instance/restart every population), and final
`summary.json`/`.txt`. New metrics use maximizing fitness; the legacy QUBO/NK
TXT has reversed signs. `fe` counts evaluations per instance/restart;
`total_objective_evaluations` counts all runs in the batched baseline.
The clone is ignored by the parent repository; the tracked patch and logging
adapter reproduce its local changes after cloning again.

## Model and objectives

For each candidate independently, sample an order sigma uniformly from all
permutations and then a DAG with independent Bernoulli edges only where the
source precedes the destination. Adjacency is indexed `G[source,destination]`.
The graph prior is fixed or learned; it is never initialized from QUBO Q,
NK neighbors, or another objective interaction graph. A fixed natural order
is available as an explicit ablation.

For variable j, the sparse branch receives only parent values, an explicit
parent visibility mask, and j's embedding. The dense branch receives only
previously assigned values, a prefix visibility mask, and j's embedding:

```text
s_j = sparse_MLP(parent_values, parent_mask, j)
d_j = residual_bound * tanh(dense_MLP(prefix_values, prefix_mask, j))
beta_j = sigmoid(a_j)                 # initialized to 0.1
logits_j = s_j + beta_j * d_j
q(X_j | prefix, G, sigma) = softmax(logits_j)
```

Both branches predict the **same** categorical decision before it is sampled.
Each variable is assigned once. Values 0 and missing values have separate
representations. Binary QUBO/NK and ternary NK3 share the same implementation.
The two branches have separate embeddings and parameter groups. Beta is a
trainable vector indexed by variable identity, rather than generation position.
The residual is bounded to reduce beta/residual scale degeneracy.

The raw expected-fitness objective and optional regularizers are:

```text
J(theta,phi) = E_sigma,G~rho_phi,X~q_theta [ f(X) ]
J_reg = J - beta_penalty * sum(beta)
          - graph_sparsity_coef * E[number_of_edges]
          + graph_entropy_coef * E_sigma[H(rho_phi(G|sigma))]
```

`--optimizer reinforce` uses `-mean(A * sum(action_log_probs))`, where raw
advantages subtract an EMA of **previous** populations. A learned graph prior
gets its own score-function loss `-mean(A * log rho_phi(G|sigma))`, once per
fresh population. Edge count and graph entropy regularizers use exact
expectations over Bernoulli edges and the order prior, so their gradients reach
graph logits directly. No straight-through graph estimator is used.

`--optimizer ppo` is the default generator updater. It snapshots the old policy
before rollout, freezes old selected-action log probabilities, and reuses the
same solutions, permutations, DAGs, and teacher-forced contexts across epochs:

```text
r_k = exp(current_action_log_prob_k - old_action_log_prob_k)
surrogate_k = min(r_k*A, clip(r_k, 1-epsilon, 1+epsilon)*A)
```

The default averages over candidates and decisions; `--ppo-reduction sum`
instead sums decisions before averaging candidates. This is a **per-decision
PPO surrogate**, not exact full-solution importance sampling. The graph prior
still receives only one separate fresh-population REINFORCE update, evaluated
with rollout advantages before generator updates. Normalized/rank utilities
are alternative surrogates, not unbiased raw-fitness estimators. All
regularizer coefficients default to zero and can be enabled independently.

## Example commands

QUBO reference instance with hybrid learned beta and fixed sparse prior:

```text
python main_olco.py --problem qubo --n 64 --instance-source rl-eda --epistasis 5 --instance 1 --policy-mode hybrid --beta-mode learned --optimizer ppo --budget 10000 --device cuda
```

Learned graph prior, including optional sparsity and entropy regularization:

```text
python main_olco.py --problem qubo --n 64 --instance-source rl-eda --epistasis 5 --instance 1 --graph-mode learned --graph-edge-prob 0.05 --graph-lr 0.001 --graph-sparsity-coef 0.001 --graph-entropy-coef 0.001 --beta-penalty 0.001 --budget 10000
```

NK3, sparse-only, and dense-only:

```text
python main_olco.py --problem nk3 --n 16 --epistasis 2 --graph-mode learned --budget 1024
python main_olco.py --problem qubo --n 64 --policy-mode sparse-only --optimizer reinforce --budget 1024
python main_olco.py --problem qubo --n 64 --policy-mode dense-only --graph-mode fixed --budget 1024
```

Paired full ablation sweep on the paper's QUBO n=128, type t=5 group:

```text
python scripts/sweep_phase1.py --problems qubo --n 128 --epistasis 5 --instance-source rl-eda --instances 1 2 3 4 5 6 7 8 9 10 --seeds 0 1 2 3 4 5 6 7 8 9 --optimizers ppo reinforce --budget 10000 --batch-size 10 --device cuda
```

This is 1000 independent runs (five ablations, two updaters, ten instances,
ten seeds). Add `--dry-run` to inspect commands without training. Use
`--graph-edge-probs 0.01 0.05 0.2` for sparsity sweeps and
`--order-modes random fixed` for an order ablation. This implementation is a
new algorithm, not a reproduction of RL-EDA's networks or GRPO/KL objective.

## Ablations and APIs

| Policy | Sparse parents | Dense prefix | Beta | Graph learning |
| --- | --- | --- | --- | --- |
| dense-only | unused | bounded standalone logits | unused | fixed only |
| sparse-only | yes | absent | zero | fixed or learned |
| hybrid, beta fixed | yes | yes | constant buffer | fixed or learned |
| hybrid, beta zero | yes | zero contribution/gradient | zero | fixed or learned |
| hybrid, beta learned | yes | yes | learned per variable | fixed or learned |

Dense-only and sparse-only omit unused neural modules. Fixed beta cannot update.
For non-hybrid modes the beta flags are ignored and effective beta is logged as
zero; dense-only does not multiply its standalone logits by beta. Sparsity is
an **information restriction**: the shared MLP still uses dense masked input
arrays; this is not a sparse-kernel acceleration claim.

- `latents.Structures(permutation, adjacency)`: batched representations with
  validation, indexing, and device transfer.
- `StructuralLatentDistribution.sample(B, device)`, `.log_prob(structures)`,
  `.state_dict()`, `.metadata`; its `graph_prior` exposes `.sample(B, orders)`,
  `.log_prob(graphs, orders)`, `.entropy(orders)`, and `.expected_num_edges(orders)`.
- `DAGResidualPolicy.sample(structures)`, `.action_log_probs(X, structures)`
  in generation order, `.log_prob(X, structures)`, and
  `.log_prob_matrix(X, alternative_structures, chunk_size=...)` returning `[B,L]`.
  `.parameter_groups()` and `.parameter_counts()` separate sparse/dense/beta.
- `trainer.train(config)` owns evaluation accounting and all updates.
  `trainer.load_checkpoint(path, device)` reconstructs policy and graph prior.

## Evaluation, outputs, and diagnostics

FE is the number of **attempted queries**, including repeats and cache hits.
Without caching, `fe == objective_evaluations`. Optional `--cache` reduces actual
oracle calls while keeping the same attempted-query stopping convention.
Unique solutions and duplicates are logged separately. The final partial
population is handled exactly, and duplicate sampling cannot prevent stopping.
PPO epochs, likelihood reuse, and structural diagnostics consume **zero FE**.

Every new run directory contains `config.json`, per-population `metrics.csv`,
`checkpoint.pt`, and `summary.json`; `--diag-every N` also writes
`diagnostics.csv`. Directories are never silently overwritten. Checkpoints
include beta, both neural branches, graph prior, both optimizer states where
applicable, benchmark object/identity, evaluation counter/cache, baseline,
incumbent, iteration/update counters, and Python/NumPy/CPU/CUDA RNG states.
Loading returns optimizer states but does not resume training automatically.

Metrics include each beta gate, beta summaries, branch and graph gradient norms,
edge count/indegree, graph entropy, population Hamming diversity, conditional
policy entropy, policy/graph losses, PPO KL/clip fraction, reward, incumbent,
FE, actual evaluations, duplicates, and elapsed time. Gradient norms are before
clipping (generator branch norms are averaged over that population's updates).
PPO KL/clip fraction are recomputed on the rollout after generator updates.

```text
python plot.py runs/MY_SWEEP --out figures/MY_SWEEP
python main_olco.py --mode diagnose-structure --checkpoint runs/MY_RUN/checkpoint.pt --diag-structures 8 --diag-samples 100
python scripts/diagnose_latent.py --checkpoint runs/MY_RUN/checkpoint.pt --num-structures 32 --samples-per-structure 100 --device cuda
```

Plots use actual CSV data, with hierarchical instance/seed bootstrap intervals,
and include fitness, beta, sparsity, Hamming diversity, PPO KL and gradient
norms. Historical logs are kept and explicitly skipped by the new plotter when
their schema is incompatible. Frozen structural diagnostics report within- and
between-structure Hamming diversity and finite-bank information. The latter is
`I(bank_index; X | bank)`, not the full-prior mutual information. Proposal ESS
alone does not establish latent collapse.

Exact structure marginalization is provided only as a **bounded tiny-space
correctness oracle** in `diagnostics.py`; it includes the probability of each
permutation/DAG representation. Multiple permutations representing the same
DAG are not collapsed or incorrectly counted as equally probable DAGs.
`mc_marginal_log_prob` is a no-grad finite-MC density diagnostic with independent
prior proposals. Its log-mean-exp is generally biased; no marginal-MC or
solution-level off-policy estimator is enabled in training. This avoids
claiming missing graph-prior score gradients or automatic variance reduction.

## Benchmarks and migration

Benchmark code and all 180 imported RL-EDA QUBO instances are retained:

- QUBO maximizes `-(2x-1)^T Q (2x-1)` without normalization.
- NK and NK3 maximize mean lookup-table contributions; NK3 has alphabet size
  three independently of epistasis K.
- Generated instances use an instance seed independent of optimizer seed;
  local JSON/NPY/TXT QUBO and TXT/NPZ NK formats remain supported.
- Reference QUBO IDs are 1..10, sizes 64/128/256, types 0..5 selected with
  `--epistasis`; `--instance-source rl-eda` resolves bundled `instances/QUBO/`.
  `instances/QUBO/SOURCES.txt` and `catalog.csv` retain provenance and checksums.

This refactor replaces the previous algorithm. Legacy latent/estimator flags
and gradient-comparison mode are removed. Old checkpoints fail with an explicit
architecture error; use the earlier code revision to inspect them. Historical
run files and datasets are not rewritten. The former VSD/CSIRO attribution is
retained in `LICENSE.txt` (Apache 2.0).

Detailed implementation/experiment conventions are in [docs/usage.md](docs/usage.md),
and all CLI flags and defaults are in [docs/cli.md](docs/cli.md).
