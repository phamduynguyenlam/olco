# NAS-Bench-101

Install the local 108-epoch CIFAR-10 lookup index from the repository root.
The setup downloads the official TFRecord, verifies its SHA-256, and builds a
SQLite table. The data stay local under `instances/NASBench101`. The runner
only requires the resulting SQLite file.

```powershell
python -m pip install ".[nasbench101]"
python scripts/install_nasbench101.py
```

The encoding follows BB-DOB. The first 21 variables are binary upper-triangle
edges in row order. The last 5 are ternary operation IDs in the order 1×1
convolution, 3×3 convolution, and 3×3 max pooling. The continuous AR policy
masks each variable's categorical support before sampling, scoring, and mixing
with uniform exploration. The same support applies to fresh PPO and replay.

A graph with more than 9 encoded edges or with no path from input to output
gets fitness 0 and costs one FE. For other graphs, the evaluator prunes nodes
outside input-to-output paths and looks up the isomorphism-invariant hash.
The objective is mean validation accuracy across the 3 official repeats.
The BB-DOB wrapper queries a randomly chosen repeat and reports validation
error. Keep this difference in mind when comparing curves. Logs record the
invalid count for each population and its cumulative rate.

Example for conditional transfer with generation latents and fixed replay
coefficient 1. The replay temperature is 0.01 on the accuracy scale [0,1].

```powershell
python -u run.py --problem nasbench101 --n 26 --objective continuous-posterior-ppo-replay --fresh-latent generation --replay-variant conditional-transfer --transfer-weight fixed --fresh-ppo-coef 1 --replay-coef 1 --replay-temperature 0.01 --ppo-uniform-mix 0.005 --budget 10000 --device cuda:0 --seed 0
```

Set `--fresh-ppo-coef 0` to train solely with conditional teacher NLL. Use
`--instance-path` to select an index installed outside the default path.
Use `--device cpu` for CPU training. This benchmark entry point supports
continuous posterior PPO with linear latent conditioning.

[Official dataset and SHA-256](https://github.com/google-research/nasbench#download-the-dataset) ·
[BB-DOB encoding and scoring](https://github.com/e5120/BB-DOB/blob/main/bbdob/nas_bench_101.py)
