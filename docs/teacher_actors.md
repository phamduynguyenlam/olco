# Classifier-driven teacher actors

Use `--actor-objective teacher-nll` or `teacher-ppo` with
`--transfer-teacher classifier --latent-dim 0`. The default `hybrid`
keeps the existing conditional-transfer path. The pairwise objective is
available separately.

For each round, freeze the behavior policy and the fresh anchors after
evaluation. Fit the threshold classifier using supervised BCE on the
existing history, then freeze it for the actor update. Write
\(c(x,y)=\varepsilon_c+(1-\varepsilon_c)\sigma(g_\phi(x,f(y)+\tau))\),
where \(\tau\) is `--transfer-delta` and \(\varepsilon_c\) is
`--teacher-prob-floor` (positive, default \(10^{-4}\)). Both actors use
this probability for every solution, including solutions in the history.
Only the evaluated fresh batch is added to the classifier history, after
the actor update.

The round objective is

\[
J(\theta)=\frac{1}{B}\sum_i \log \mathbb{E}_{q_\theta}[c(x,y_i)].
\]

Each anchor has its own frozen panel of `--teacher-candidates` draws from
\(p_0=(1-\varepsilon_u)q_b+\varepsilon_u U\), where \(U\) is uniform over
whole solutions and \(\varepsilon_u\) is `--teacher-uniform-prob`.
The panel weights are proportional to \(q_b(x)c(x,y_i)/p_0(x)\).
The normalizer \(\widehat Z_i\) is the arithmetic mean of those
unnormalized weights. Both endpoints \(\varepsilon_u=0,1\) are supported.
Repeated draws keep their multiplicity. A finite-panel \(\widehat Z_i\)
can exceed one, and no anchor is filtered by `--teacher-min-mass`.

- **Teacher NLL** minimizes joint negative log-likelihood under the panel
  teacher, with equal weight per anchor. `--transfer-samples 0` uses the
  full weighted panel. A positive value gives the number of draws per anchor
  from the panel teacher, with equal weight per draw. There is no per-variable
  averaging.
- **Teacher PPO** uses the independent behavior draws \(u_j\) and frozen
  advantage \(A_j=B^{-1}\sum_i c(u_j,y_i)/\widehat Z_i-1\). Its actor
  term is \(-S^{-1}\sum_j \rho_j A_j\), where
  \(\rho_j=q_\theta(u_j)/q_b(u_j)\) is the joint ratio.
  With `--surrogate-clipping on`, use the standard signed-advantage PPO
  clipping rule. With exact expectations its unclipped actor gradient
  at \(q_\theta=q_b\) matches \(-\nabla J\). Estimated normalizers,
  finite panels, clipping and later updates away from the snapshot introduce
  approximation.

Both actors add \(\lambda\) times a Monte Carlo estimate of
\(D_{\mathrm{KL}}(q_\theta\|q_b)\). On the independent behavior panel,
it averages \(e^d d-\operatorname{expm1}(d)\) with
\(d=\log q_\theta(u)-\log q_b(u)\). The implementation uses float64
joint log-probability sums, a Taylor expansion near zero and no log-ratio
clamp. The fixed panels use extra inference and likelihood scoring without
benchmark evaluations. With high-dimensional joint ratios, report wall time,
normalizer and weight ESS, advantage spread, and joint ratio maxima alongside
best-so-far by FE. The logs expose both NLL and PPO diagnostics, while
`teacher_actor_loss_total` reports the selected actor loss plus KL.

Before the classifier is ready, use `--teacher-warmup-actor fresh-ppo`
(default, using the existing fresh PPO) or `skip`. The active teacher
objectives use neither legacy reward/rank PPO nor entropy bonuses.
The round-boundary checkpoint stores classifier parameters, its persistent
optimizer and normalization, evaluated history and RNG state. The actor
mode must match on restore.

## QUBO128 benchmark

Run from the repo root in PowerShell. Use the same settings and seed for
both actor modes.

```powershell
$common = @(
    '--transfer-teacher', 'classifier', '--latent-dim', '0',
    '--teacher-uniform-prob', '0', '--teacher-candidates', '64',
    '--teacher-actor-samples', '256', '--teacher-prob-floor', '0.0001',
    '--teacher-warmup-actor', 'fresh-ppo', '--transfer-samples', '0',
    '--classifier-warmup-fe', '200',
    '--problem', 'qubo', '--n', '128', '--epistasis', '5', '--instance', '1',
    '--hidden', '64', '--layers', '2', '--batch-size', '10', '--budget', '10000',
    '--ppo-epochs', '50', '--lr', '0.001', '--ppo-kl-coef', '1',
    '--ppo-entropy-coef', '0', '--ppo-uniform-mix', '0.01', '--grad-clip', '10',
    '--device', 'cuda:0'
)
python -u run.py @common --actor-objective teacher-nll --seed 0
python -u run.py @common --actor-objective teacher-ppo --surrogate-clipping on --ppo-clip 0.2 --seed 0
```

For a mixture-proposal comparison, change `--teacher-uniform-prob` from
`0` to `0.1` for both runs.

## Random generation and training orders

Add `--teacher-order random` to the teacher-NLL command. Each fresh
solution, proposal draw and KL sample gets a uniform generation
permutation. Bitstrings and categorical solutions retain their original
variable coordinates. Every Adam step draws a new independent uniform
training permutation per distinct teacher endpoint and computes its NLL
under that order. The panel weights stay fixed. The before/after NLL
diagnostics share an additional fixed set of orders.

Importance correction operates on the pair `(order, solution)`. For a
given order, the proposal remains a mixture of the frozen conditional
policy and a uniform solution. The common uniform order probability
cancels in the ratio. KL compares live and frozen joint log-likelihoods
using each KL sample's original order. This estimates the mean of KL
over orders, or equivalently the KL on the augmented pair distribution.
The formula does not require the conditional policies to agree on a
single order-independent joint distribution. Warmup fresh PPO also uses
each sample's original generation order. The random-order option is
available for teacher-NLL.
