# Continuous OLCO usage

Run commands from the repository root. Use `run.py` for conditional transfer
and `python -m legacy.latent.run` for the historical continuous methods.
Choose an instance from the [shared benchmark catalog](../problems/README.md).

## One research run

```powershell
python -m legacy.latent.run --problem qubo --n 128 --epistasis 5 --instance 1 --cross-training prior --latent-pairing hungarian --latent-pairing-cost alignment --kl-reference training --probability-floor 0 --budget 10000 --batch-size 10 --latent-dim 16 --ppo-epochs 50 --device cuda:0 --log-every 1 --seed 0
```

The benchmark uses 50 updates per population. `none` cross-training keeps
generation pairs. Prior/filter can use random, Hungarian
or lookahead matching. Full details and all controls are in
[continuous_pilot.md](continuous_pilot.md).

## Paired continuous sweep

Dry-run prints commands without creating output directories or launching runs:

```powershell
python scripts/sweep_continuous.py --instances 1 --seeds 0 1 2 --cross-training-modes prior low-pop-likelihood --latent-pairings random hungarian --latent-pairing-cost alignment --kl-reference training --n 128 --epistasis 5 --budget 10000 --batch-size 10 --ppo-epochs 50 --device cuda:0 --dry-run
```

Remove --dry-run to execute sequentially. Omit --out for multi-run sweeps;
each child uses an automatic name timestamped immediately before its own run.
Single-run --out remains an exact override and rejects an existing directory.

## Plots and exports

```powershell
python plot.py runs --out figures/continuous-comparison
python scripts/export_run_text.py runs/MY_RUN
```

Plots read only continuous logs, retain source paths in their manifest and keep
incompatible problem/model/training settings in separate groups. Historical
DAG CSVs stay on disk but are skipped. Text export preserves live terminal mirrors.

## Loading a checkpoint

```python
from utils.checkpoints import load_checkpoint
policy, payload = load_checkpoint("runs/MY_RUN/checkpoint.pt", device="cpu")
```

Training always starts fresh. Old continuous checkpoint keys remain valid;
known retired configuration fields are migrated, not the model weights. DAG
checkpoints need a historical revision; no implicit conversion is performed.

Earlier DAG instructions remain in [history](history/usage_dag_legacy.md).
