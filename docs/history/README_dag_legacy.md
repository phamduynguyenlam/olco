# OLCO: PV-DAG v2

Online black-box combinatorial optimization with a **per-variable dense backbone
and gated sparse DAG correction**. `python run.py` now selects `pervar-dag`.
Every problem instance starts with fresh networks and optimizers; there is no
pretraining, objective differentiation, or access to objective interaction graphs.

Per-variable PPO now defaults to **posterior cross-training**: each evaluated
solution is reused under latent permutation/DAG representations sampled by MH
from the frozen behavior posterior. `--cross-training none` reproduces training
on the generation structures. `shared-v1`, `pervar-legacy`, and REINFORCE default
to no cross-training; use `--cross-training posterior` explicitly to opt in to
posterior PPO on a legacy architecture. MH adds likelihood work, not objective FE.

`--cross-training prior` is an independent structural-prior ablation: each PPO
epoch draws a new uniform permutation and a new sparse DAG from the population's
frozen prior, then recomputes behavior action probabilities on those contexts.
The ratio denominator uses cached generation-context selected-action
probabilities, aligned by variable into the new permutation. KL likewise uses
the full frozen generation distributions against current training distributions.
It requires PPO and `--order-mode random`. `auto` still resolves to posterior.

| Mode | Training permutation | Training DAG | Posterior-consistent |
|---|---|---|---|
| `none` | Generation permutation | Generation DAG | Yes |
| `posterior` | Posterior MH | Posterior MH | Yes |
| `prior` | Independent uniform | Frozen conditional DAG prior | No |

Prior mode is intentionally off the generation joint distribution. Its
cross-context action ratio does not correct that mismatch; no joint importance weights
are added. It resembles RL-EDA's independent random-order training while
retaining OLCO's PPO objective and sparse DAGs, rather than RL-EDA's default
full causal masks. See [docs/cli.md](docs/cli.md) for metrics and a command.

PPO includes exact conditional KL regularization with `--ppo-kl-coef 1.0`:
`loss = PPO_loss + 1.0 * mean_context KL(q_old || q_current)` (plus any explicitly
configured gate penalty). In prior mode this is cross-context
`KL(q_old(.|h_generation) || q_current(.|h_training))`; none/posterior keep their
training-context old reference. Set `--ppo-kl-coef 0` to
disable the KL penalty; use `--cross-training none` for the original contexts.

`--reward raw` (default) retains the existing utility/baseline pipeline.
`--reward rank` uses RL-EDA's ascending-rank weights from -1 to +1 and disables
the EMA baseline. Objective scores and reported fitness remain in their original
units. This changes the advantage weights; PPO clipping and KL are retained.

## Installation and layout

```text
python -m pip install -e ".[dev]"
python run.py --help
python -m pytest -q
```

Python 3.10+, PyTorch, NumPy, pandas, matplotlib; pytest for development.
CPU and CUDA are supported. `main_olco.py` owns configuration; `run.py` is the
compatible entry point. `eda_strategies/OLCO.py` owns sampling and updates;
`environment/runner.py` owns objective evaluations, logging, and checkpoints.
Benchmark definitions/loaders are in `environment/`. Old root imports and
`benchmarks/` remain compatibility facades for trusted historical checkpoints.

## Policy architectures

| `--policy-arch` | Neural networks | Hybrid logits | Default role |
|---|---|---|---|
| `pervar-dag` | Independent MLP weights per target variable | `dense + gamma * sparse_bound * tanh(raw_sparse)` | PV-DAG v2 main |
| `shared-v1` | Original shared MLPs and variable embeddings | `raw_sparse + beta * residual_bound * tanh(raw_dense)` | Faithful historical baseline |
| `pervar-legacy` | Independent MLP weights per target variable | Same combiner as shared-v1 | Parameter-sharing ablation |

For each candidate independently, draw a uniform random permutation and an
acyclic Bernoulli graph. `G[source,destination]` can be one only if source occurs
earlier in the permutation. Default: fixed prior, edge probability 0.05.
Learned graph priors remain available with the existing graph policy gradient.

For target j, the dense MLP sees **all previously assigned variables**; the sparse
MLP sees **only graph parents**. Binary inputs are masked spins: observed zero
is -1, observed one is +1, missing is 0. NK3 uses masked one-hot inputs.
PV-DAG has no embedding. Defaults: dense width 20, sparse width 8, two Tanh hidden
layers, sparse bound 2, per-variable sigmoid gamma initialized to 0.5.
Dense output logits have no final bound. Bounding is applied to the sparse
correction only, before adding logits and applying softmax.

`VariableWiseLinear` stores `[target,input,output]` weights and `[target,output]`
biases. Teacher forcing computes every target in one batched operation per
layer in natural variable order, then gathers logits into generation order.
Sampling selects weights using actual variable IDs, never generation positions.

All architectures support `hybrid`, `dense-only`, and `sparse-only`. Unused
branches and trainable gates are not instantiated. In PV-DAG, standalone sparse
logits are unbounded. Shared-v1 and pervar-legacy preserve the old mode semantics,
including the bounded dense-only output.

### Capacity and matched encoding

For n=128, D=2, hybrid, with default widths/depths:

| Policy | Dense | Sparse | Gate | Total |
|---|---:|---:|---:|---:|
| shared-v1 (64/64, 2 layers, embedding 16) | 32,002 | 32,002 | 128 | 64,132 |
| pervar-legacy (matched-v1, same widths/depths/encoding) | 3,836,160 | 3,836,160 | 128 | 7,672,448 |
| pervar-dag (20/8, 2 layers, masked spins) | 389,376 | 143,616 | 128 | 533,120 |
| pervar-dag dense-only | 389,376 | 0 | 0 | 389,376 |
| pervar-dag sparse-only | 0 | 143,616 | 0 | 143,616 |

Graph-prior parameters are reported separately. `pervar-legacy` defaults to
`--legacy-encoding matched-v1`: the exact old masked one-hot + visibility mask +
target embedding features. `--hidden`, `--layers`, `--embedding-dim`, beta flags,
and `--residual-bound` retain their old meanings for both legacy combiners.
`--legacy-encoding masked` changes the representation and is **not** a pure
parameter-sharing ablation. Independent target networks increase capacity even
with matched widths. Comparing the main v2 against v1 also changes encoding,
widths, combiner, and initial gate; use the ablations to investigate each effect.

## Learning and evaluation budget

PPO conditional action ratios/clipping, REINFORCE, reward utilities/baselines,
and graph gradients are unchanged. Old action probabilities and sampled
structures are frozen for every PPO epoch on a population. Generator Adam state
resets once per population by default, retaining policy weights and sharing
moments across that population's epochs/minibatches. `--adam-state persistent`
selects the previous behavior. The graph optimizer is unchanged.
`--ppo-epochs` defaults to 4 as before; this refactor does not equate epochs with
upstream RL-EDA training steps or claim equal compute.

Gamma uses `--gamma-penalty` (default zero); beta uses `--beta-penalty`.
A mismatched nonzero penalty is rejected. Dense-only requires a fixed graph
prior. Raw REINFORCE is expected-fitness PG; normalized/rank utilities and
per-decision PPO are alternative surrogates, not exact marginal PG.

FE counts attempted objective queries, including duplicates/cache hits. Actual
objective evaluations and duplicate counts are also logged. Each query is counted
once; likelihood/graph-contribution diagnostics add **zero** objective queries.

## Run on the RL-EDA PUBOi instances

Main model, QUBO128 type t=5, instance 1:

```powershell
python run.py --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --policy-arch pervar-dag --policy-mode hybrid --dense-hidden 20 --sparse-hidden 8 --gamma-mode learned --gamma-init 0.5 --graph-mode fixed --optimizer ppo --budget 10000 --batch-size 10 --seed 0 --device cuda
```

To run the original baseline, replace `--policy-arch pervar-dag` with
`--policy-arch shared-v1` and let the default naming create a new directory. For the per-variable
legacy-combiner ablation, use `--policy-arch pervar-legacy`. For independent dense
or sparse policies, use `--policy-arch pervar-dag --policy-mode dense-only` or
`--policy-mode sparse-only`. Names are generated automatically unless --out is explicitly supplied.

Paired architecture sweep on the same instance and seeds, preserving PPO settings:

```powershell
python scripts/sweep_phase1.py --problems qubo --n 128 --epistasis 5 --instance-source rl-eda --instances 1 --seeds 0 1 2 --ablations shared-v1-hybrid pervar-legacy-hybrid pervar-dag-hybrid pervar-dag-dense-only pervar-dag-sparse-only --budget 10000 --batch-size 10 --ppo-epochs 4 --ppo-minibatch-size 10 --device cuda
```

This creates 15 fresh runs. Add `--dry-run` to inspect commands. Add
`pervar-dag-learned-graph` for the existing learned-prior ablation. Historical
ablation names (`hybrid-learned-graph`, etc.) still select shared-v1.
Sweeps export `fe_checkpoints.csv` at 500/1000/2000/5000/10000 FE when available,
using observed rows only; raw metrics always record every population.
Instance IDs are 1..10. PUBOi sizes 64/128/256 and types 0..5 are bundled as TXT.
Do not compare generated Gaussian QUBO runs with PUBOi RL-EDA results.

## Outputs, diagnostics, and checkpoints

Automatic directories use `algorithm_problem_start-time`, for example:

```text
runs/olco-pervar-dag_qubo128-t5-puboi-i1-s0_20261110-190154-123456/
```

The name records the architecture, problem size/type/source, instance and seed.
Dense/sparse-only, learned-graph and REINFORCE variants add algorithm suffixes.
Timestamps use Asia/Saigon (UTC+07:00). Config/summary/checkpoint metadata also
record `started_at` and `time_zone`. Sweep parents use `olco-sweep_...`; each
child gets its own timestamp immediately before launch. RL-EDA uses the same
convention with `rl-eda_...`. Explicit `--out` remains an exact path override.
Existing directories are not renamed.

Terminal format remains `CONFIG / TRAIN / DONE`. Every run writes:

- `config.json` / `config.txt`: settings, architecture ID, input encoding,
  combiner, gate type, effective widths/depth, policy and graph parameter counts.
- `metrics.csv`: every population and all metrics at full stored precision.
- `metrics.txt`: the same CONFIG/TRAIN/DONE lines as the terminal, including
  field order, float formatting, and `--log-every` interval; flushed immediately.
- `summary.json` / `summary.txt`: final result and best solution.
- `checkpoint.pt`: strict versioned model, prior, optimizer, FE, baseline and RNG state.

PV-DAG metrics include gamma values/gradient norms, centered dense/sparse logit
standard deviations, actual correction strength and hybrid-to-dense conditional
KL (`delta_graph`). `correction_to_dense_ratio` is the mean centered correction
norm divided by the mean centered dense norm plus epsilon. Old beta columns are
retained and left NA for PV-DAG. No fake beta values are reported.

Architectures are versioned as `dag-residual-v1`, `dag-pervar-legacy-v2`, and
`dag-pervar-dense-v2`. Old v1 checkpoints without `policy_arch` infer shared-v1
and load strictly. No weights are heuristically migrated and no historical
checkpoint is rewritten. Pre-DAG latent-policy checkpoints remain unsupported.

```text
python run.py --mode diagnose-structure --checkpoint runs/MY_RUN/checkpoint.pt --diag-structures 16 --diag-samples 100 --device cpu
python plot.py runs/MY_SWEEP --out figures/my-sweep
python scripts/export_run_text.py runs/MY_SWEEP
```

Frozen diagnostics compare a finite bank of structures without training or
objective calls. Bank information is not full-prior mutual information;
proposal ESS is not proof of specialization or a variance-reduction guarantee.
Plotting supports all three architectures and historical shared-v1 logs.

## RL-EDA baseline

The separate [continuous latent AR pilot](docs/continuous_pilot.md) runs through
`python run.py --policy-arch continuous-ar --optimizer rl-eda` and compares
generation-latent training with prior and population-likelihood-filtered banks.

Population order-bank ablations (`independent`, `random-bank`, `sinkhorn`,
`hungarian`, `entropy-lp`) are
documented in [RL-EDA pairing](docs/rl_eda_pairing.md). The IO adapter also installs
the reproducible pairing changes into the baseline source tree.

The upstream baseline source and research logs live in `baseline/RL-EDA` as
ordinary files in this repository, without a nested Git repository. Upstream
provenance is recorded in `baseline/RL-EDA/UPSTREAM.md`. Reapply the standalone
output/logging adapter when needed with:

```text
python scripts/patch_rl_eda_io.py
```

The adapter provides CONFIG/TRAIN/DONE logs, per-generation metrics and
`per_run_metrics.csv` for every instance/restart. Legacy 100-FE TXT keeps its
original sign convention; new metrics maximize fitness. Baseline `fe` is per
instance/restart, and `total_objective_evaluations` includes all batched runs.
The baseline directory is not ignored; code, instances and research logs can be
committed with the parent repository. Reproducible adapter patches are retained.

Validation/smoke outputs are temporary and cleaned after verification. Research
runs, instances and checkpoints are retained. See [usage](docs/usage.md),
[CLI](docs/cli.md), and [PV-DAG v2 report](docs/pvdag_v2_report.md).
