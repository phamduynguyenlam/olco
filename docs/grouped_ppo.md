# Sequential grouped PPO

`--training-objective grouped-ppo` trains the existing independent
variable MLPs using one evaluated population per round. The policy samples
in natural variable order. It scores the same generation contexts
throughout the update, so a factor can still condition on variables from
other groups. Group assignment changes which factors update together.

Each round draws a balanced random partition into `--ppo-groups`
disjoint groups (default 4), using a dedicated seed-derived RNG.
The trainer visits the groups sequentially. Each variable receives
`--ppo-epochs` Adam steps per round. Parameters and Adam moments stay
attached to their variable across regrouping, and only the active group
receives an optimizer step. Generation still costs one FE per complete
solution. Signed ranks come from the complete evaluated population.

For group \(G_k\), define

\[
R_{ik}=\prod_{j\in G_k}\frac{\pi_{\theta_j}(x_{ij}\mid h_{ij})}
                                  {\pi_{b,j}(x_{ij}\mid h_{ij})},
\qquad
W_{ik}=\prod_{\ell<k}R_{i\ell}^{\mathrm{final}}.
\]

The corrected surrogate without clipping is
\(-B^{-1}\sum_i\operatorname{stopgrad}(W_{ik})R_{ik}A_i\).
The group likelihood ratio uses the product of autoregressive factors.
For the default clipping setting, standard signed-advantage PPO clipping
applies to \(R_{ik}\). The preceding-group weights use the final policy of
each earlier block and are detached, without weight caps or
self-normalization. The KL and entropy coefficients default to zero here.
Explicit coefficients add local per-variable KL and entropy terms on the
same generation contexts.

| `--group-ppo-mode` | Ratio | Preceding weights |
| --- | --- | --- |
| `per-bit` | Average of per-variable PPO terms | One |
| `group-ratio` | Product of group likelihood ratios | One |
| `corrected` (default) | Product of group likelihood ratios | Product of final ratios from earlier groups |

Logs record FE, wall-clock, total optimizer steps (`generator_updates`)
and cumulative optimizer steps per variable (`grouped_updates_per_variable`).
`grouped_details` includes the variable assignment, final conditional
KL sum, clip fraction, log-ratio maxima and preceding-weight ESS for
each group. Group checkpoints retain per-variable Adam state. The method
estimates a clipped surrogate using batch ranks, so the likelihood-ratio
identity alone gives no guarantee of improved fitness.

## QUBO128 test commands

```powershell
$common = @(
    '--problem', 'qubo', '--n', '128', '--epistasis', '5', '--instance', '1',
    '--training-objective', 'grouped-ppo', '--latent-dim', '0',
    '--hidden', '20', '--layers', '1', '--budget', '5000',
    '--batch-size', '10', '--ppo-epochs', '50', '--device', 'cuda:0'
)
python -u run.py @common --ppo-groups 1 --group-ppo-mode per-bit --seed 0
python -u run.py @common --ppo-groups 4 --group-ppo-mode per-bit --seed 0
python -u run.py @common --ppo-groups 4 --group-ppo-mode group-ratio --seed 0
python -u run.py @common --ppo-groups 4 --group-ppo-mode corrected --seed 0
```

The one-group control updates all variables together with the same
persistent Adam and per-variable ratios. The upstream RL-EDA benchmark
is a separate reference. It also changes the generator's permutation
and uses its own optimizer schedule.
