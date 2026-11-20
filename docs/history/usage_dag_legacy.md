# PV-DAG v2 usage and correctness conventions

## Main interfaces

Reward selection: `--reward raw` keeps the previous utility/EMA pipeline;
`--reward rank` uses the RL-EDA ascending-rank weights in [-1,1] without a
baseline. Keep `--utility raw` for the latter. Rank ties use sort order and a
singleton population receives -1, matching the upstream convention. Logged
objective scores remain raw. PPO clipping, KL and Adam lifecycle are unchanged.

`run.py` delegates to `main_olco.py`; `Config.policy_arch` defaults to `pervar-dag`.
PPO defaults to posterior latent reuse; see [posterior_relabeling.md](posterior_relabeling.md)
for MH kernels, ablations, diagnostics, and a three-instance command.
`--cross-training none` keeps the original generation contexts; legacy policy
architectures and REINFORCE select none automatically.
`FactoryStrategyEA` constructs `OLCO`. `sample_solutions()` retains behavior
contexts. Generator Adam resets per population (`--adam-state reset`), keeping
policy weights and all within-population epoch/minibatch state. Use
`--adam-state persistent` for the previous behavior; graph Adam is unchanged.
The rollout retains full old categorical probabilities; `updateDistribution()` adds exact
conditional `KL(q_old || q_current)` regularization to PPO, with coefficient
`--ppo-kl-coef 1.0`. KL is averaged over candidates and decisions, and old
behavior parameters stay frozen throughout all PPO epochs. Prior mode uses full
generation reference distributions aligned to the training variable order for
cross-context KL; posterior mode recomputes old training-context distributions.
Both compare against current distributions on the training contexts. Set the
coefficient to zero to disable KL. Optional graph updates are unchanged.
`environment/runner.py` counts objective queries, records diagnostics, and writes
versioned checkpoints.

Real policies are in `utils/shared_dag_policy.py` and
`utils/per_variable_policy.py`; `utils/olco_utils.py` is the public factory.
Old `policy.DAGResidualPolicy` and `utils.olco_utils.DAGResidualPolicy` imports
remain aliases for the faithful shared architecture. `trainer.py`, `latents.py`,
`estimators.py`, and `benchmarks/` remain compatibility facades.

## Formulation and target IDs

For each candidate, sample a uniform permutation sigma and a Bernoulli DAG
conditioned on that order. `adjacency[source,destination]` is true only for
forward edges. The dense prefix for natural target j contains sources i with
`ranks[i] < ranks[j]`. Parent masks are the transpose of adjacency intersected
with the prefix mask. All three architectures use exactly this convention.

A binary visible zero encodes -1 and visible one +1; missing inputs are zero.
NK3 uses visible one-hot categories and all-zero missing features. Per-variable
linear weights have shape `[n,in,out]` and separate biases `[n,out]`; their
initialization bound is `1/sqrt(in)`, never based on the target dimension n.
Teacher forcing uses batched target-wise operations for each layer. There is no
Python loop over target networks. Sampling necessarily proceeds along the order
and selects target-specific parameters using variable ID. Teacher-forced output
is gathered from natural target order into generation order only at the end.

PV-DAG hybrid logits are:

```text
dense(prefix) + sigmoid(gamma_logits[j]) * sparse_bound * tanh(raw_sparse(parents))
```

Dense logits have no final activation. A standalone sparse policy uses raw sparse
logits; a standalone dense policy uses raw dense logits. Neither instantiates
unused networks or trainable gate parameters. Dense-only with learned graph is
rejected, because the graph is unused.

`pervar-legacy` uses `raw_sparse + beta * residual_bound * tanh(raw_dense)`.
By default it retains the v1 one-hot + visibility + target embedding features,
width 64 and two hidden layers. Matched features/widths/depths isolate sharing,
with an unavoidable increase in independent parameters; they do not match total
capacity. `--legacy-encoding masked` is a separate encoding ablation. The main
PV-DAG model changes encoding, widths, combiner and gate initialization together;
its performance alone cannot attribute benefits to one change.

## Training rules retained

REINFORCE uses joint conditional log probability. PPO uses per-decision ratios
with detached old action probabilities, clipping, frozen rollout structures,
minibatching and the configured epochs/reduction. It is not solution-level PPO
or exact marginal optimization. The graph prior uses the original separate
score-function gradient. No new reward transformations, graph regularization,
cross-structure training, or objective-informed sampling are introduced.

Baselines depend on earlier populations only. Normalized/rank utilities are
optional surrogates. Beta penalty applies to legacy beta gates; gamma penalty
applies to PV-DAG gamma gates. Both default to zero. A wrong-architecture nonzero
penalty is rejected instead of silently regularizing another gate.

FE is attempted queries including duplicate/cache-hit samples. Actual objective
evaluations, duplicate rate, generator and graph updates are separately logged.
PPO epochs and diagnostic likelihood calls do not consume objective FE. A partial
final population consumes exactly the remaining budget.

## Example commands

The following are independent fresh runs; output names are generated automatically.

```powershell
# Main PV-DAG v2
python run.py --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --policy-arch pervar-dag --policy-mode hybrid --dense-hidden 20 --sparse-hidden 8 --pervar-layers 2 --gamma-mode learned --gamma-init 0.5 --graph-mode fixed --optimizer ppo --budget 10000 --batch-size 10 --seed 0 --device cuda

# Faithful shared-v1
python run.py --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --policy-arch shared-v1 --policy-mode hybrid --graph-mode fixed --optimizer ppo --budget 10000 --batch-size 10 --seed 0 --device cuda

# Matched-encoding per-variable legacy combiner
python run.py --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --policy-arch pervar-legacy --legacy-encoding matched-v1 --policy-mode hybrid --graph-mode fixed --optimizer ppo --budget 10000 --batch-size 10 --seed 0 --device cuda

# Unbounded independent dense backbone
python run.py --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --policy-arch pervar-dag --policy-mode dense-only --graph-mode fixed --optimizer ppo --budget 10000 --batch-size 10 --seed 0 --device cuda

# NK3 generated objective; not used for PUBOi comparisons
python run.py --problem nk3 --n 16 --epistasis 2 --policy-arch pervar-dag --optimizer reinforce --budget 1024 --device cpu
```

Keep PPO epochs, minibatch size, utility, baseline, learning rates and FE fixed
across architecture comparisons. Defaults remain 4 PPO epochs and lr=0.001.
Changing to 50 epochs is an explicit experiment choice, not a consequence of
selecting per-variable networks.

## Paired sweep and FE checkpoints

```powershell
python scripts/sweep_phase1.py --problems qubo --n 128 --epistasis 5 --instance-source rl-eda --instances 1 --seeds 0 1 2 --ablations shared-v1-hybrid pervar-legacy-hybrid pervar-dag-hybrid pervar-dag-dense-only pervar-dag-sparse-only --budget 10000 --batch-size 10 --ppo-epochs 4 --ppo-minibatch-size 10 --device cuda
```

This is 5 methods x 3 seeds = 15 runs. Add `--dry-run` to inspect first. The
sixth available new ablation, `pervar-dag-learned-graph`, uses the existing graph
optimizer. Historical ablation aliases retain their shared-v1 semantics.
All methods use matched instance IDs/seeds. The script does not change PPO
settings by architecture. Generated output directories contain the ablation ID.

`fe_checkpoints.csv` selects observed rows at or before the requested FE targets
(500/1000/2000/5000/10000 by default), only once the target has been reached.
Both requested FE and actual observed FE are recorded. No missing checkpoints or
interpolated best scores are fabricated, and these exports consume no FE.
QUBO IDs are 1..10. `epistasis` selects PUBOi type t (0..5), not a Gaussian
instance generator parameter. Historical instances and score scaling are intact.

## Logs, gates, and graph contribution

Output naming is shared by OLCO, sweep children and RL-EDA:
`algorithm_problem_YYYYMMDD-HHMMSS-microseconds`. All timestamps are local
Asia/Saigon time (UTC+07:00). A default example is
`olco-pervar-dag_qubo128-t5-puboi-i1-s0_20261110-190154-123456`.
Problem labels include size, QUBO type t / NK K, source, instance and seed.
Sweep children are timestamped individually at launch, not all at planning.
Explicit `--out` preserves a custom exact path; omit it for automatic names.
Historical and active experiment folders are retained at their original paths.

`metrics.txt` mirrors the CONFIG/TRAIN/DONE console lines, with exactly the same
fields, precision, order and `--log-every` interval. `metrics.csv` keeps every
population and all metrics regardless of the terminal interval. RL-EDA also
writes the same lines to `metrics.txt` and `training.log`.
For completed older runs, `export_run_text.py` reconstructs the terminal format
from saved CSV/config/summary data (or copies an existing terminal capture).
Existing terminal mirrors are preserved. Incomplete older runs export to
`metrics_snapshot.txt` so an active table writer cannot be overwritten.
`config`/`summary` JSON and TXT report architecture ID, parameter counts, encoding,
combiner and effective widths/depth. Graph parameters are separate from neural
parameters. `metrics.csv` retains old fields, including beta columns.
PV-DAG beta values are NA. Gamma columns are NA for legacy combiners and inactive
gamma gates; gradient norms of absent groups are zero.

The new metrics use centered logits: subtract the mean over categories before
measuring standard deviation/norm. `sparse_logit_std` describes raw sparse logits;
`sparse_correction_std` describes the actual gated bounded correction.
`correction_to_dense_ratio` is mean L2 norm of centered correction divided by mean
L2 norm of centered dense logits plus 1e-12. `delta_graph` is the mean conditional
KL(hybrid || dense) over evaluated solutions/contexts. These are neural likelihood
diagnostics, not new objective evaluations or evidence of causal graph recovery.
Non-applicable branch metrics are NA; dense-only has zero correction ratio/KL.

```text
python plot.py runs/MY_SWEEP --out figures/MY_SWEEP
python scripts/export_run_text.py runs/MY_SWEEP
```

Plotting distinguishes architecture, mode, gate, prior, optimizer, widths/depth,
encoding, and gate initialization in its method labels and grouping; it supports
old v1 config logs lacking new fields. Equal FE does not imply equal wall time,
parameter count, number of FLOPs, or statistical significance.

## Checkpoint versions and frozen diagnostics

| Policy | Architecture ID |
|---|---|
| shared-v1 | dag-residual-v1 |
| pervar-legacy | dag-pervar-legacy-v2 |
| pervar-dag | dag-pervar-dense-v2 |

The loader infers shared-v1 when an old dag-residual-v1 checkpoint has no
policy_arch. It reconstructs widths/gates, strictly loads the policy and prior,
and exposes the saved optimizer/FE/baseline/RNG payload. A conflicting ID or
missing/unexpected state key fails explicitly. It never rewrites the original
checkpoint and never broadcasts shared weights into new targets implicitly.
Training still starts fresh; checkpoint loading is for trusted diagnostics.
Pre-DAG latent-policy artifacts remain incompatible with these architectures.

```text
python run.py --mode diagnose-structure --checkpoint runs/MY_RUN/checkpoint.pt --diag-structures 16 --diag-samples 100 --device cpu
```

Frozen diagnostics sample a finite bank of structures with no optimizer steps or
objective evaluations. Bank information is not full-prior mutual information.
Diagnostics report both architecture metadata and the applicable beta/gamma gate.
Validation/smoke artifacts are cleaned automatically after inspection. Research
results and historical checkpoints are preserved.
