# Same-generation conditional transfer

The policy freezes one behavior snapshot per population. Each fresh sample
gets its own Gaussian latent at generation when the latent dimension is
positive. Its teacher and the fresh anchor use this same latent for every
update. At dimension zero the model draws no Gaussian vector. The archive
admits evaluated solutions after the update. Both losses use the same teacher
conditioned on strictly improving over each anchor.

Let (s) be the population standard deviation of the most recent 512
attempted fitness evaluations, including the current batch and duplicates.
When it is too small, reuse the last usable value or the fallback 1. The
relative target is (t_{im}=\eta(f(x_m)-f(y_i))/s). The score is

```text
D[i,m] = (live_joint(x[m], z[i]) - behavior_joint(x[m], z[i]))
       - (live_joint(y[i], z[i]) - behavior_joint(y[i], z[i]))
relative = mean_i(sum_m(w[i,m] * (D[i,m] - target[i,m])**2))
```

Joint log probabilities sum over variables in float64. Relative uses raw
MSE. NLL uses negative joint log probability divided by the number of
variables. The frozen teacher weights either weight the exact expectation
or define independent draws with replacement. Use `--transfer-samples 0`
for exact scoring. Relative fits preference changes, while NLL implements
the teacher-to-policy forward-KL projection. The ideal tilt
(q_{new}\propto q_b\exp(\eta f/s)) motivates the REBEL-style difference
regression. Finite panels do not guarantee improvement.
[REBEL](https://arxiv.org/abs/2404.16767)

Use `--transfer-loss relative` to select this loss. Relative defaults to recent
dispersion. `--transfer-scale-mode fixed --transfer-scale VALUE` uses a
positive constant. NLL remains the default transfer loss. The defaults are
16 latent dimensions, hidden width 64, two layers, and fixed PPO/transfer
coefficients of 1. Use `--latent-dim 0` for unconditional transfer.

Teacher weights use elite-view z-scores with population standard deviation
and denominator floor 1e-8. The default temperature is 1 for every benchmark.
The strict improvement threshold and the relative target still use raw fitness
gaps. For earlier NLL runs, use `--transfer-teacher-normalization raw` and the
temperature recorded in the original config.
The new independent latent RNG streams can change trajectories for old seeds.

| Previous location | Current responsibility |
|---|---|
| `eda_strategies/ContinuousOLCO.py` | `conditional_transfer/strategy.py` for same-generation populations, `legacy/latent/strategy.py` for latent reassignment |
| `utils/conditional_transfer.py` | `conditional_transfer/teacher.py` for frozen panels, `utils/loss.py` for tensor losses |
| `utils/posterior_ppo.py` | `legacy/posterior_ppo.py` for MH; `conditional_transfer/trainer.py` for same-generation updates |
| `utils/diffusion_policy.py`, `eda_strategies/DiffusionOLCO.py` | `legacy/diffusion/` |
| `run.py` dispatcher | Same-generation CLI; older algorithms use `python -m legacy.latent.run` or `python -m legacy.diffusion.run` |

New relative checkpoints require the saved recent-fitness window. Historical
same-generation NLL checkpoints retain the NLL objective. Historical
cross-latent conditional-transfer checkpoints require their original revision.
