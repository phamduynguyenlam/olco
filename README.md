# OLCO: continuous latent autoregressive optimization

Online black-box binary combinatorial optimization with a shared masked MLP,
fixed variable order and one Gaussian latent vector per solution. `python run.py`
now defaults to `continuous-ar` and the full-batch `rl-eda` bit-ratio surrogate.
Every run starts with fresh model weights and optimizers. Objective gradients
are never used.

## Quick start

```powershell
python -m pip install -e ".[dev,ot]"
python run.py --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --latent-dim 16 --cross-training prior --latent-pairing hungarian --latent-pairing-cost alignment --kl-reference training --probability-floor 0 --ppo-epochs 50 --device cuda:0 --log-every 1 --seed 0
```

The research convention is **50 real Adam steps per population**. The historical
CLI `--ppo-epochs` name is retained; its default remains 4, so set 50 explicitly
for benchmark comparisons. Adam moments reset once per population. The loss has
unclipped per-bit ratios with the old generation denominator and configurable
generation/training KL reference. Effective reward weights are RL-EDA signed
ranks. Latent dimension defaults to 16.

## Experiments

- `--cross-training none`: keep the generation latent for training.
- `--cross-training prior`: Gaussian training bank, first B of M candidates.
- `--cross-training low-pop-likelihood`: retain B candidates with smallest R.
- `--latent-pairing random|hungarian|lookahead`: assignment after bank selection.
- `--latent-pairing-cost logprob|alignment`: reverse-NLL or projected gradient alignment.
- `--kl-reference generation|training`, `--probability-floor 0|0.001` are independent ablations.

Lookahead evaluates full-policy virtual Adam steps with an in-sample SNIS
best-of-two proxy; linear and nonlinear selectors share proposals and gates.
It adds compute, not objective FE, and has no guarantee of better true fitness.
See [the complete continuous pilot guide](docs/continuous_pilot.md),
[usage](docs/usage.md) and [CLI](docs/cli.md).

## Layout

- `main_olco.py`, `run.py`: continuous-only configuration and entry point.
- `eda_strategies/ContinuousOLCO.py`: generation, training banks and real updates.
- `utils/masked_network.py`, `utils/continuous_policy.py`: shared causal MLP and latent conditioner.
- `utils/estimators.py`: unchanged continuous RL-EDA surrogate.
- `utils/continuous_pairing.py`, `continuous_alignment.py`, `continuous_lookahead.py`, `virtual_adam.py`: matchers.
- `environment/continuous_runner.py`: evaluation budgets, logging and checkpoints.
- `scripts/sweep_continuous.py`: paired sweeps; children timestamp themselves at start.
- `plot.py`: continuous learning curves, with separate groups for incompatible settings.
- `baseline/RL-EDA/`: upstream baseline and its pairing extensions, retained as controls.
- `bellman_batch/`: separate Bellman experiments, retained.

Run directories use `utils/run_naming.py`, including source/instance/seed and
Asia/Saigon timestamps with microseconds. CSV records every population;
metrics.txt mirrors terminal CONFIG/TRAIN/DONE at the configured log interval.

## Checkpoints and removed DAG code

The main OLCO DAG-latent implementations were removed on 2026-11-20. Shared-v1,
pervar-legacy, pervar-dag, posterior structural relabeling and structural diagnostic
CLI modes are no longer executable in this checkout. DAG checkpoints are
rejected clearly; use their historical Git revision to reconstruct them.

Continuous checkpoint architecture remains `continuous-ar-v1`. Parameter names
and initialization are preserved. The loader accepts old continuous checkpoints,
ignoring only known removed DAG config fields and converting the historical
raw reward label to its actual effective rank convention. Unknown config fields
still raise errors. No old checkpoints or research result directories are changed.

Historical descriptions are preserved in [the archived README](docs/history/README_dag_legacy.md),
[PV-DAG report](docs/pvdag_v2_report.md), [refactor report](docs/refactor_report.md)
and [posterior description](docs/posterior_relabeling.md).

## RL-EDA baseline

The baseline code, instances and result logs remain ordinary tracked files under
`baseline/RL-EDA`. Apply its existing standalone IO/pairing adapter if needed:

```powershell
python scripts/patch_rl_eda_io.py
```

See [baseline provenance](baseline/RL-EDA/UPSTREAM.md) and
[RL-EDA permutation pairing](docs/rl_eda_pairing.md). Baseline and Bellman code,
research logs, checkpoints and comparison reports were preserved during DAG removal.

## Validation

```powershell
python -m pytest tests bellman_batch/tests -q
```

Tests cover continuous probability consistency, loss/gradients, private banks,
matching/virtual Adam, budgets/checkpoints/logs, plotting and baseline helpers.
Smoke outputs are temporary and cleaned according to AGENTS.md.
