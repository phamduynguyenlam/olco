# OLCO: same-generation conditional transfer

`python run.py` runs black-box optimization with one masked MLP per variable
and a conditional teacher from previously evaluated elites. It supports
binary and mixed-categorical benchmarks. The default is latent dimension 0,
hidden width 64, two layers, and fixed PPO/transfer coefficients of 1. With
`--latent-dim 16`, training reuses each fresh anchor's generation latent.

OLCO and RL-EDA use the shared [benchmark catalog](problems/README.md).
Choose the problem shape and `--instance` to select a bundled instance.
The `benchmarks/` package contains the objective evaluators, loaders and
catalog resolution. `problems/` contains instance data, and `environment/`
contains OLCO's training loop.

```powershell
python -m pip install -e ".[dev]"
python run.py --device cuda:0 --seed 0
```

Conditional transfer defaults to teacher NLL. Relative transfer instead
fits the change in joint log-likelihood preference to the fitness gap,
scaled by recent fitness dispersion. Set `--transfer-loss relative` to
select it. Both modes use a pool of up to 512 unique past solutions and a
teacher supported on its top 128. Signed ranks on that elite view and a
softmax temperature of 0.5 determine the prior weights before each anchor's
strict improvement filter.
See [the formulation and migration guide](docs/relative_transfer.md).

`--training-objective pairwise` runs a separate policy-improvement loop
using only squared regression on joint log-ratio differences. See the
[pairwise objective and run commands](docs/pairwise_training.md).

Use `--actor-objective teacher-nll` or `teacher-ppo` for the two
classifier-driven actors. Teacher NLL resamples endpoints each Adam step
from a shared behavior or uniform pool. Teacher PPO uses an
importance-corrected proposal. Both use categorical KL on fresh rollout
prefixes. See the [teacher objective and benchmark commands](docs/teacher_actors.md).

Use `--training-objective expert-ppo` for
[parallel PPO with statistical and neural experts](docs/expert_ppo.md).

For NLL, `--transfer-teacher classifier` adds a threshold classifier and
proposes teacher endpoints beyond the elite archive. The default remains
`empirical`. See [the classifier-guided teacher](docs/classifier_teacher.md).

See the [CLI guide](docs/cli.md) for fresh-only and transfer-only controls and
the [usage guide](docs/usage.md) for running and plotting experiments.
Archived experiments and checkpoints from removed algorithms require their
historical revision. The previous continuous and diffusion runners are
available at revision `9c24b37`.

## RL-EDA baseline

Baseline code and its result logs are under `baseline/RL-EDA`. Apply its
standalone IO/pairing adapter if needed:

```powershell
python scripts/patch_rl_eda_io.py
```

See [baseline provenance](baseline/RL-EDA/UPSTREAM.md) and
[RL-EDA permutation pairing](docs/rl_eda_pairing.md). Baseline and Bellman code,
research logs, checkpoints and comparison reports were preserved during DAG removal.

See [history conditioning](docs/history_context.md) for paired RL-EDA and teacher-NLL commands.

## Validation

```powershell
python -m pytest tests bellman_batch/tests -q
```

Tests cover continuous probability consistency, loss/gradients, private banks,
matching/virtual Adam, budgets/checkpoints/logs, plotting and baseline helpers.
Smoke outputs are temporary and cleaned according to AGENTS.md.
