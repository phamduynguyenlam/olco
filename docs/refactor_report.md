> Historical report. Run the commands only at the revision used for the experiment. Current commands are in the [usage guide](usage.md).

> Historical document: the main OLCO DAG-latent implementation was removed on 2026-11-20. These results/design notes are preserved; use the corresponding historical Git revision for executable code. Current usage: [continuous pilot](continuous_pilot.md).

> Historical report for shared-v1. The current default is PV-DAG v2; see [the current report](pvdag_v2_report.md).

# DAG-residual refactor verification report

Implementation branch: `refactor/latent-dag-residual`. This replaces the former
latent-conditioned algorithm rather than adding a parallel legacy trainer.

## A. Code changes

Replaced `latents.py`, `policy.py`, `estimators.py`, `trainer.py`, `run.py`,
`diagnostics.py`, `plot.py`, `scripts/sweep_phase1.py`, and
`scripts/diagnose_latent.py`. Updated common output/checkpoint helpers in
`utils.py`. Reused `rewards.py` unchanged. Replaced dependent graph/policy,
estimator, training and diagnostics tests; the former standalone latent test
was superseded by structural diagnostic/no-oracle tests. Benchmark tests remain.
Updated README, usage/CLI docs, and package metadata (`olco 0.2.0`). Restored
missing LICENSE.txt from the preserved original Git snapshot.

Core APIs: `Structures`, `BernoulliDAGPrior`, `StructuralLatentDistribution`,
`DAGResidualPolicy`, `RolloutBatch`, `ReinforceEstimator`, `PPOEstimator`,
`train`, and `load_checkpoint`. Per-action likelihoods are in generation order;
cross-structure likelihood matrices support differentiable chunked evaluation.

## B. Correctness

Each candidate independently samples a uniform permutation and eligible
Bernoulli edges. Adjacency source/destination axes and explicit rank masks
prevent cycles and future edges. The graph distribution scores joint
representations, including permutation mass; equivalent DAGs under different
orders are not accidentally identified as one equiprobable latent.

Sparse logits depend only on parents and their visibility. Dense residual
logits are bounded by c*tanh and depend only on the prefix. The shared-variable
MLPs use separate embeddings, and per-variable beta=sigmoid(a) starts at .1.
Learned beta receives policy gradients, fixed beta is a buffer, and beta=0 has
zero dense gradient contribution.

Raw REINFORCE differentiates expected fitness using detached rewards and a
previous-population baseline. The graph gets one separate score-function update
per population. Sparsity and entropy penalties differentiate exact expected
edge/entropy expressions. PPO uses frozen old selected-action likelihoods and
the original rollout contexts throughout its minibatches/epochs. Per-variable
PPO is a surrogate and is not called exact full-solution importance sampling.
Finite-MC likelihood evaluation is diagnostic-only; exact marginalization is
limited to tiny enumerated spaces and never enters the optimizer.

## C. Verification

- Final suite: **110 passed**, including CPU and available CUDA tests.
- Tests preserve normalization and sample/log-probability consistency through
  n=8 binary and n=4 ternary, test hidden-variable leakage, exact theta/phi
  expected gradients at n=3, and differentiate beta/edge/entropy penalties.
- Integration covers all five required ablations plus hybrid beta=0, both
  updaters, QUBO/NK/NK3, partial final populations, duplicate/cache accounting,
  deterministic runs, checkpoint reconstruction, no-oracle frozen diagnostics,
  plotting and sweep CLI. Old checkpoint architecture errors are explicit.
- Smoke: 25 CUDA training experiments below, plus a five-run actual CPU sweep
  through subprocess CLI (11 FE each). Every run reached its exact query budget.
- Full 1000-run paper-group ablation plan validated with dry-run only.
- Editable package installation succeeded. Actual smoke logs produced 21 PDF
  and 21 PNG plots; frozen checkpoint diagnostics generated 32 solutions with
  zero objective queries. Artifacts are local under the paths below.
- SHA-256 verification: all 190 benchmark implementation/data/fixture files
  from the pre-refactor preservation manifest remain byte-for-byte unchanged.
  Historical run outputs were not rewritten.

During verification, teacher-forcing validation was moved before target gather
so malformed permutations raise a clear ValueError before an indexing error.
The missing declared license file was restored, and stale legacy imports/CLI
flags/docs were removed. The algorithm unit suite passed before integration;
no unresolved training/test failures remain.

Actual smoke results (short-run execution checks, **not** a performance claim):

| Problem | n | Updater | Ablation | FE | Best observed | Mean beta | Graph updates |
|---|---:|---|---|---:|---:|---:|---:|
| qubo | 64 | reinforce | dense-only | 32 | 89.9828 | 0 | 0 |
| qubo | 64 | reinforce | sparse-only | 32 | 105.92 | 0 | 0 |
| qubo | 64 | reinforce | hybrid-fixed-beta | 32 | 144.222 | 0.1 | 0 |
| qubo | 64 | reinforce | hybrid-learned-beta | 32 | 144.222 | 0.100034 | 0 |
| qubo | 64 | reinforce | hybrid-learned-graph | 32 | 144.222 | 0.100034 | 4 |
| qubo | 64 | ppo | dense-only | 32 | 92.5055 | 0 | 0 |
| qubo | 64 | ppo | sparse-only | 32 | 117.113 | 0 | 0 |
| qubo | 64 | ppo | hybrid-fixed-beta | 32 | 118.96 | 0.1 | 0 |
| qubo | 64 | ppo | hybrid-learned-beta | 32 | 118.96 | 0.100092 | 0 |
| qubo | 64 | ppo | hybrid-learned-graph | 32 | 118.96 | 0.100092 | 4 |
| nk | 64 | reinforce | dense-only | 32 | 0.563941 | 0 | 0 |
| nk | 64 | reinforce | sparse-only | 32 | 0.564209 | 0 | 0 |
| nk | 64 | reinforce | hybrid-fixed-beta | 32 | 0.559404 | 0.1 | 0 |
| nk | 64 | reinforce | hybrid-learned-beta | 32 | 0.559404 | 0.100041 | 0 |
| nk | 64 | reinforce | hybrid-learned-graph | 32 | 0.559404 | 0.100041 | 4 |
| nk | 64 | ppo | dense-only | 32 | 0.563217 | 0 | 0 |
| nk | 64 | ppo | sparse-only | 32 | 0.56997 | 0 | 0 |
| nk | 64 | ppo | hybrid-fixed-beta | 32 | 0.574574 | 0.1 | 0 |
| nk | 64 | ppo | hybrid-learned-beta | 32 | 0.574574 | 0.100055 | 0 |
| nk | 64 | ppo | hybrid-learned-graph | 32 | 0.574574 | 0.100055 | 4 |
| qubo | 4 | ppo | hybrid-learned-graph | 8 | 7.73028 | 0.100253 | 2 |
| nk3 | 8 | ppo | hybrid-learned-graph | 8 | 0.701617 | 0.100034 | 2 |
| qubo | 64 | ppo | hybrid-learned-graph | 8 | 85 | 0.100034 | 2 |
| qubo | 128 | ppo | hybrid-learned-graph | 8 | 174 | 0.100028 | 2 |
| qubo | 256 | ppo | hybrid-learned-graph | 8 | 244 | 0.0999857 | 2 |

Smoke logs: `runs\dag-refactor-smoke-20261109-205224-3e2f6b`

CPU sweep: `runs/dag-sweep-20261109-205627-2b4b6e`

Figures: `runs\dag-refactor-smoke-20261109-205224-3e2f6b\qubo64-figures`

Environment: Windows, Python 3.13.5, PyTorch 2.6.0+cu124. CUDA GPU: NVIDIA GeForce RTX 3050 Laptop GPU.

## D. Usage

The six required commands (QUBO learned beta, QUBO learned graph, NK3,
sparse-only, dense-only and paired full sweep) are in the README examples.
Every flag and default is generated into docs/cli.md. See docs/usage.md for
objective, masking, budget and checkpoint semantics.

## E. Research readiness and limitations

Fresh per-instance training, independent per-candidate structures, trainable
beta and graph logits, native per-FE logging, fixed-context PPO, conditional
exact likelihoods and alternative-structure likelihood reuse are implemented.
QUBO n=64/128/256 runs have been executed. The shared masked MLP and graph
representation are dense in storage/computation; sparsity constrains
information, not sparse-kernel runtime. Learned graph logits require O(n^2)
parameters. These smoke runs do not establish improvement over RL-EDA or solve
premature convergence; a complete paired statistical benchmark remains needed.
No full-prior marginal-MC optimizer, solution-level IS update, graph recovery
guarantee, legacy-checkpoint migration, or automatic training resume is claimed.
Linux execution was not exercised on this Windows host; source/CLI paths and
subprocess commands use cross-platform Python APIs.
