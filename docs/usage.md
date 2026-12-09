# Running OLCO

Start commands from the repository root. Use the [CLI guide](cli.md) for
parameters, the [benchmark catalog](../problems/README.md) to select instances
and the [NAS guide](nasbench101.md) to install the index.

```powershell
python -u run.py --algorithm replay-ct-nll --problem qubo --n 128 --epistasis 5 --instance 1 --device cuda:0 --seed 0
python -u run.py --algorithm teacher-nll --classifier-type threshold --problem qubo --n 128 --epistasis 5 --instance 1 --device cuda:0 --seed 0
python -u run.py --algorithm teacher-nll --classifier-type pairwise --problem nk --n 128 --epistasis 5 --instance 1 --device cuda:0 --seed 0
```

`metrics.csv` records every population and `metrics.txt` mirrors the terminal
at the configured log interval. Resume checkpoints save the optimizer,
buffer or classifier state, oracle state and all required random streams.

Historical experimental commands require the Git revision that produced
their logs. The standalone [RL-EDA adapter](rl_eda_pairing.md) remains
available.
