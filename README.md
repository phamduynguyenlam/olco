# OLCO: same-generation conditional transfer

`python run.py` runs black-box optimization with one masked MLP per variable
and a conditional teacher from previously evaluated elites. It supports
binary and mixed-categorical benchmarks. Training uses the same latent that
generated each fresh anchor. The default is 16 latent dimensions, hidden
width 64, two layers, and fixed PPO/transfer coefficients of 1.

OLCO and RL-EDA use the shared [benchmark catalog](problems/README.md).
Choose the problem shape and `--instance` to select a bundled instance.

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

Cross-latent, posterior and pairing experiments use
`python -m legacy.latent.run`. Masked diffusion uses
`python -m legacy.diffusion.run`. The shared backbone and benchmark loaders
are under `utils/` and `environment/`.

## RL-EDA baseline

Baseline code and its result logs are under `baseline/RL-EDA`. Apply its
standalone IO/pairing adapter if needed:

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
