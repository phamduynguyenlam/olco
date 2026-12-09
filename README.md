# OLCO

OLCO runs online black-box combinatorial optimization with one masked
autoregressive MLP per variable. The runtime has two algorithms:

- **Replay CT-NLL** fits fresh PPO and empirical conditional replay NLL
  with prefix KL. The default replay preset uses hidden 20, one layer
  and no latent. Optional generation latents are available for replay.
- **Teacher NLL** fits the joint NLL of endpoints drawn from a frozen
  classifier-weighted panel, with prefix KL. The classifier can use either
  a fitness threshold or a pair of encodings.

```powershell
python -m pip install -e ".[dev]"
python -u run.py --algorithm replay-ct-nll --device cuda:0 --seed 0
```

See the [CLI](docs/cli.md), [replay formulation](docs/continuous_replay.md)
and [classifier teacher](docs/teacher_actors.md). OLCO and the standalone
[RL-EDA baseline](baseline/RL-EDA/UPSTREAM.md) share the
[benchmark catalog](problems/README.md). NAS setup is described
[in the NAS-Bench-101 guide](docs/nasbench101.md).

New checkpoints use schema 2. To resume a checkpoint before it reaches its
budget, run `python -u run.py --resume PATH --device cuda:0`. Resume writes a
new run directory, and the original run files remain available. Open a
pre-refactor checkpoint at the Git revision that produced it.

```powershell
python -m pytest -q
```
