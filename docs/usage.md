# OLCO usage

Run commands from the repository root. OLCO and RL-EDA share the
[benchmark catalog](../problems/README.md).

```powershell
python -u run.py --problem qubo --n 128 --epistasis 5 --instance 1 --device cuda:0 --seed 0
python -u run.py --problem nk --n 128 --epistasis 4 --instance 1 --transfer-loss relative --device cuda:0 --seed 0
```

The first command uses NLL. Both commands reuse the latent that generated each
anchor. Add `--latent-dim 0` to disable latent conditioning, `--replay-coef 0`
for fresh PPO only, or `--fresh-ppo-coef 0` for teacher updates only. See the
[CLI guide](cli.md) and [teacher details](continuous_replay.md).

The training runner writes CONFIG/TRAIN/DONE to the terminal and to
`metrics.txt`, and records every population in `metrics.csv`. The automatic
run name encodes the method, problem, instance, seed and start time. An
explicit `--out` chooses the exact directory.

```powershell
python plot.py runs --out figures/continuous-comparison
python scripts/export_run_text.py runs/MY_RUN
```

Historical runs remain available for analysis. To rerun a removed algorithm or
open its checkpoint, use the recorded historical revision. See the
[RL-EDA adapter](rl_eda_pairing.md) and [Bellman runner](../bellman_batch/README.md)
for independent baselines.
