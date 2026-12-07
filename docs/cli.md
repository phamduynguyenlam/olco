# OLCO CLI

Run from the repository root. `python run.py --help` lists the supported
options and defaults. The entry point runs same-generation conditional
transfer.

| Options | Behavior |
| --- | --- |
| `--problem`, `--n`, `--epistasis`, `--instance` | Select QUBO, NK, NK3, BoT or NAS-Bench-101 from the [catalog](../problems/README.md). |
| `--instance-path`, `--instance-seed` | Override the catalog path or seed generation for unbundled shapes. |
| `--latent-dim`, `--hidden`, `--layers`, `--embedding-dim` | Fixed-order AR with an independent MLP per variable. Defaults are latent dimension 0, two hidden layers of width 64 and a 16-dimensional embedding. Use `--latent-dim 16` for latent conditioning. |
| `--transfer-loss nll` or `relative` | Select the auxiliary loss. NLL is the default. |
| `--transfer-teacher empirical` or `classifier` | Empirical is the default. Hybrid classifier mode adds sampled NLL to PPO and supports fixed or gradient-balanced weighting. |
| `--classifier-hidden`, `--classifier-steps`, `--classifier-batch-size`, `--classifier-lr`, `--classifier-warmup-fe` | Classifier defaults are 128, 50, 128, 0.001 and 200 past FE. |
| `--teacher-prior`, `--teacher-candidates` | Sampled classifier teachers use a shared pool of 128 draws per round with behavior or uniform prior. Teacher-PPO uses 64 candidates per anchor and its separate `--teacher-uniform-prob` mixture. |
| `--replay-pool-size`, `--replay-capacity`, `--replay-selection`, `--replay-topk` | Pool 512, view 128, selection `top`. The top-core size applies to `diverse`. |
| `--transfer-teacher-normalization`, `--replay-temperature` | Empirical teacher only. Signed ranks at 0.5 by default. Historical alternatives use explicit `elite-zscore` or `raw` and their corresponding temperature. |
| `--transfer-delta`, `--transfer-samples` | Strict raw-fitness improvement margin (default 0). Sampled classifier teachers require a positive number of draws per anchor per Adam step (default 2). Empirical transfer supports 0 for exact expectation. |
| `--fresh-ppo-coef`, `--replay-coef`, `--transfer-weight` | Default 1 / 1 fixed. Use `--replay-coef 0` for fresh-only or `--fresh-ppo-coef 0` for transfer-only. |
| `--transfer-eta`, `--transfer-scale-mode`, `--transfer-scale-window`, `--transfer-scale` | Relative target coefficient and scale. The default scale is recent raw-fitness dispersion. |
| `--reward`, `--utility-scale` | Signed rank by default. Raw reward uses leave-one-out advantages divided by the chosen scale. |
| `--surrogate-clipping`, `--ppo-clip`, `--ppo-kl-coef`, `--ppo-entropy-coef`, `--ppo-uniform-mix` | Clipping enabled at 0.2, KL 1, entropy 0. Uniform mix defaults to 0.01 for both NLL and relative. Both PPO references use the behavior policy at the original generation context. |
| `--budget`, `--batch-size`, `--ppo-epochs`, `--lr`, `--grad-clip` | 10,000 FE, population 10, 50 full-batch Adam steps with state reset per population, LR 0.001, gradient norm cap 10. |
| `--seed`, `--device`, `--log-every`, `--save-every`, `--out` | Training seed, compute device and output settings. |

OLCO selects the policy, objective and replay variant internally. For historical
algorithm commands, use the repository revision that ran the experiment. The
previous continuous and diffusion runners are available at revision
`9c24b37`. RL-EDA and Bellman have their own entry points.
