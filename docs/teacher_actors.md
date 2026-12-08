# Teacher actors

Use `--actor-objective teacher-nll` or `teacher-ppo` with
`--transfer-teacher classifier --latent-dim 0`. The default `hybrid`
keeps the existing conditional-transfer path. The pairwise objective is
available separately.

## Variational NLL

`--actor-objective variational-nll --transfer-teacher classifier` uses fresh
PPO during warmup. In each later round it fits the pairwise classifier on past
evaluations and freezes the classifier, the margin and one batch of behavior
anchors. Each refresh draws a shared candidate panel from a whole-solution
mixture of a frozen snapshot of the current generator and the encoding
uniform. Candidate draws retain multiplicity.

For each anchor, the sampling logits are
`log_uniform - log_proposal + beta * classifier_probability`.
Each Adam step samples endpoints from every row with replacement and trains the
joint NLL. The uniform prior remains the target across refreshes.
Self-normalization over a finite proposal panel introduces finite-sample bias.
Once the inner loop ends, only a fresh batch from the updated generator is
evaluated. The evaluated fitness becomes history for later rounds.

Defaults for this actor are beta 10, 128 candidates, two endpoints per anchor,
proposal uniform probability 0.1, four refreshes, five Adam steps per refresh,
and learning rate 0.0001. The configuration and the seed/population-derived
random streams are reproducible from population-boundary checkpoints.

With `--teacher-prior behavior`, the frozen round behavior is the target
prior. The default proposal for that target is also behavior, so each
anchor's weights are simply the softmax of beta times the raw sigmoid
classifier scores. A new panel is drawn at each refresh from the same
frozen policy. With `--variational-proposal snapshot-mixture`, the target
stays frozen and the weights include `log_behavior - log_proposal`.

## Acquisition PPO

All classifier teachers default to `--classifier-margin-schedule warmup-range`.
The margin decreases linearly from 10% to 2% of the fitness range over
the first `--classifier-warmup-fe` solver evaluations. That range is frozen
after warmup. Invalid NAS architectures are excluded from the range.
Progress uses solver FE before the current round. Fixed-margin controls use
`--classifier-margin-schedule fixed --transfer-delta 0`.
The schedule skips an anchor if every candidate is below 0.5 classifier
probability. Acquisition PPO uses a uniform panel index for that anchor, and
verified hybrid fills its evaluation slot with a fresh behavior draw.
Rank-based threshold classifiers take the maximum of the quantile threshold
and the scheduled raw-fitness threshold.

Classifier actors report `teacher_audit_accuracy` on selected pairs. In
acquisition PPO, the audited fitness is the unevaluated anchor paired with
the solver-evaluated endpoint. For synthetic threshold teachers, the audit
draws one endpoint per anchor from the frozen teacher panel. Verified hybrid
uses its existing evaluated pairs. Predictions threshold the raw classifier
probability at 0.5. Also log the observed improvement rate and the count of
additional oracle calls. The audit uses a separate benchmark object and an
independent NAS repeat RNG, and its observations never enter solver history,
policy updates, or best-so-far. Actual total oracle evaluations equal solver
objective evaluations plus `teacher_audit_oracle_evaluations_total`.

Select `--actor-objective acquisition-ppo --transfer-teacher classifier` with
fixed order and no latent. The pairwise classifier sees two solutions and
the raw-fitness margin `--transfer-delta`. It trains on past evaluated pairs
with label \(1[f(x)\ge f(y)+\tau]\). Both endpoints of a training pair come
from training keys, and both endpoints of a validation pair come from
held-out keys. Classifier weights and Adam state carry across populations.

After the fresh-PPO warmup, draw one unevaluated behavior anchor per
evaluation and one independent shared behavior panel of `--teacher-candidates`
entries. Each eligible anchor selects an index with weight
`exp(beta * classifier_probability)` by default, with beta 100 from
`--teacher-score-power`. The panel is drawn from the behavior prior, so no
additional prior factor is applied to its indices. Use
`--teacher-score-transform power` for the original floored power weights.
The logs report raw probability quantiles over all panel pairs and quantiles
of the maximum score per anchor. Duplicate panel entries remain
separate indices. Only the selected endpoints use evaluations, including
when the same endpoint is selected multiple times.

For direct sampling, select `--acquisition-sampler rejection`. Each block of
behavior proposals is shared across pending anchors. An anchor accepts its
first proposal with a successful draw at probability
`exp(beta * (c - 1))`. A separate pilot block estimates the mean acceptance
probability under behavior. The PPO weight for an accepted endpoint is that
estimate divided by its acceptance probability. The pilot is independent of
the rejection draws. After `--acquisition-max-blocks` (default 8), pending
anchors get fresh behavior draws with unit weight. The log separates exact
teacher draws from these budget-capping fallbacks.

The endpoint reward is its signed empirical midrank against all evaluations
from earlier populations. For the selected endpoint, the actor uses the
joint likelihood ratio and a fixed correction weight. Panel resampling
uses \(1/(M g_{iJ_i})\). The loss averages the weighted surrogate over the selected
draws. PPO clipping applies to the likelihood ratio when enabled.
The behavior-to-live KL sums action probabilities on the prefixes of the
unevaluated anchors, with a sum over variables and a mean over anchors.
The classifier, rewards, behavior likelihoods and index weights stay fixed
during the actor updates. The checkpoint retains classifier weights,
optimizer and evaluation history at the population boundary.

## Empirical archive teacher for PPO

Select `--actor-objective teacher-ppo --transfer-teacher empirical`. This
mode uses the elite view from previously evaluated rounds. At the default
`--transfer-teacher-normalization elite-zscore`, the prior is the softmax of
elite z-scores divided by `--replay-temperature`. The default fixed margin
keeps entries with fitness strictly greater than anchor fitness plus
`--transfer-delta`. Normalize inside each eligible row and average over
anchors with at least one eligible teacher. When no anchor has a teacher,
`--teacher-warmup-actor` selects fresh PPO or skipping the update.

Let \(t\) be this mixture and \(q_b\) the frozen behavior. Teacher-PPO uses
the joint ratio \(q_\theta(x)/q_b(x)\). On the support of \(t\), the signed
coefficient is exactly \(t(x)-q_b(x)\). Outside that support, estimate the
remaining negative behavior term using `--teacher-actor-samples` draws from
\(q_b\), each weighted by \(-1/S\) if it falls outside the support. The PPO
clip is applied to the joint ratio with those signed coefficients. The
fresh-prefix behavior-to-live KL is the same as for classifier teacher-PPO.
Teacher NLL is logged as a diagnostic. Behavior draws use zero additional
fitness evaluations. Classifier and proposal settings do not control the
archive teacher.

## Classifier-driven teachers

For each round, freeze the behavior policy and the fresh anchors after
evaluation. Fit the threshold classifier using supervised BCE on the
existing history, then freeze it for the actor update. Write
\(c(x,y)=\varepsilon_c+(1-\varepsilon_c)\sigma(g_\phi(x,f(y)+\tau))\),
where \(\tau\) is `--transfer-delta` and \(\varepsilon_c\) is
`--teacher-prob-floor` (positive, default \(10^{-4}\)). Both actors use
this probability for every solution, including solutions in the history.
Only the evaluated fresh batch is added to the classifier history, after
the actor update.

For sampled classifier NLL, `--teacher-score-power` raises the smoothed
classifier score to the power \(\beta\) before normalizing each anchor's
candidate weights. The default \(\beta=1\) preserves the original weights.
Larger values concentrate draws on higher-scoring candidates. This applies
to teacher-NLL and hybrid PPO + teacher-NLL, including verified endpoint
selection. This exponent affects endpoint selection only.

### Classifier signal and diagnostics

`--classifier-signal fitness` is the default and uses the raw fitness
margin. Select `--classifier-signal rank` to use midrank percentiles in
the last `--classifier-rank-window` evaluated attempts (default 512),
including repeated evaluations. The current batch enters this reference
after the actor update. With anchor percentile \(p\), the threshold is
the larger of the anchor fitness and the inverse empirical CDF at
\(p+\min(\rho_0,\kappa(1-p))\). The defaults are
`--classifier-rank-rho 0.05 --classifier-rank-kappa 0.5`. The inverse
CDF returns the smallest observed fitness whose cumulative fraction meets
the requested percentile, with the sample minimum at percentile zero.
The label uses strict fitness exceedance. With an empty reference or an
anchor above the reference maximum, the threshold is the anchor fitness.
Rank mode samples classifier pairs using the same frozen fresh-anchor
thresholds as the teacher and requires `--transfer-delta 0`.

The logs include train and validation accuracy using classifier
probability \(\ge 0.5\) as the positive prediction. Training statistics
average the minibatches used for updates. Validation uses held-out
solution keys. For teacher-NLL, `teacher_selected_novel_fraction` is
`teacher_selected_novel_count / teacher_train_endpoints` over Adam draws,
counting repeated draws with multiplicity. A draw is novel when its
solution key is absent from the archive of all evaluations before the
round. `teacher_archive_unique` is the size of that archive.

## Sampled teacher NLL

Choose `--teacher-prior behavior` (default) or `--teacher-prior uniform`.
For fixed-order likelihoods, the corresponding round objective is

\[
J_r^p(\theta)=
\mathbb E_{Y\sim q_b}\log\mathbb E_{X\sim p_r}
\left[c_r(X,Y)\frac{q_\theta(X)}{q_b(X)}\right]-\lambda R(\theta).
\]

With \(p_r=q_b\) the reward term recovers log improvement. With \(p_r=U\)
it defines a different objective. The ratio is part of the theoretical
objective. The sampled NLL update uses only the live likelihood.

Draw one shared pool of `--teacher-candidates` solutions per round (default
128), directly from the selected prior. Uniform draws respect each variable's
action cardinality. Score every anchor–candidate pair. Each anchor has
weights proportional to \(c_r(x,y_i)\) across the original pool draws,
including repeated solutions. Each Adam step draws `--transfer-samples`
endpoints per anchor with replacement (default 2, positive integer) and
minimizes the unweighted mean joint NLL on those draws. The pool and weights
stay fixed throughout the round. The before/after diagnostic uses a separate
RNG and one fixed batch of up to two endpoints per anchor.

## Teacher PPO

For PPO, each anchor has its own frozen panel of `--teacher-candidates` draws
(default 64) from
\(p_0=(1-\varepsilon_u)q_b+\varepsilon_u U\), where \(U\) is uniform over
whole solutions and \(\varepsilon_u\) is `--teacher-uniform-prob`.
The panel weights are proportional to \(q_b(x)c(x,y_i)/p_0(x)\).
The normalizer \(\widehat Z_i\) is the arithmetic mean of those
unnormalized weights. Both endpoints \(\varepsilon_u=0,1\) are supported.
Repeated draws keep their multiplicity. A finite-panel \(\widehat Z_i\)
can exceed one.

The independent behavior draws \(u_j\) use frozen advantage
\(A_j=B^{-1}\sum_i c(u_j,y_i)/\widehat Z_i-1\). The actor term is
\(-S^{-1}\sum_j \rho_j A_j\), where
\(\rho_j=q_\theta(u_j)/q_b(u_j)\) is the joint ratio.
With `--surrogate-clipping on`, use the standard signed-advantage PPO
clipping rule. With exact expectations its unclipped actor gradient at
\(q_\theta=q_b\) matches the negative gradient of log improvement.
Estimated normalizers, finite panels, clipping and later updates introduce
approximation.

## Shared regularizer

Both actors add \(\lambda\) times KL in the direction behavior to live.
For each fresh rollout, cache the behavior categorical log-probabilities
and recompute the live distribution at the same prefixes every Adam step:

\[
\widehat K=\frac1B\sum_{i=1}^B\sum_{j=1}^n\sum_a
\pi_b(a\mid h_{ij})[\log\pi_b(a\mid h_{ij})-\log\pi_\theta(a\mid h_{ij})].
\]

The action sum is exact at each sampled prefix. The reduction sums variables
and averages only over fresh solutions. Its expectation over fresh rollouts
is the joint KL in the same direction by the chain rule. Masked actions
contribute zero. `teacher_fresh_prefix_kl_before` and
`teacher_fresh_prefix_kl_after` report this quantity, and
`teacher_actor_loss_total` reports the selected actor loss plus the KL penalty.

Only teacher-PPO draws the additional independent behavior panel
(`--teacher-actor-samples`, default 256), and it uses that panel for the
policy-gradient term and its diagnostics. Candidate and actor panels use inference without benchmark
evaluations. Compare wall time, best-so-far by FE and teacher weight ESS.
For teacher-PPO also inspect advantage spread and joint ratio maxima.

Before the classifier is ready, use `--teacher-warmup-actor fresh-ppo`
(default, using the existing fresh PPO) or `skip`. The active teacher
objectives use neither legacy reward/rank PPO nor entropy bonuses.
The round-boundary checkpoint stores classifier parameters, its persistent
optimizer and normalization, evaluated history and RNG state. The actor
mode and objective version must match on restore. Sampled teacher-NLL is
v3. Its checkpoint also records the selected prior. Older teacher-NLL
checkpoints require their original implementation.

## QUBO128 benchmark

Run from the repo root in PowerShell. Use the same settings and seed for
both actor modes.

```powershell
$common = @(
    '--transfer-teacher', 'classifier', '--latent-dim', '0',
    '--teacher-prob-floor', '0.0001',
    '--teacher-warmup-actor', 'fresh-ppo',
    '--classifier-warmup-fe', '200',
    '--problem', 'qubo', '--n', '128', '--epistasis', '5', '--instance', '1',
    '--hidden', '64', '--layers', '2', '--batch-size', '10', '--budget', '10000',
    '--ppo-epochs', '50', '--lr', '0.001', '--ppo-kl-coef', '1',
    '--ppo-entropy-coef', '0', '--ppo-uniform-mix', '0.01', '--grad-clip', '10',
    '--device', 'cuda:0'
)
python -u run.py @common --actor-objective teacher-nll --teacher-prior behavior --teacher-candidates 128 --transfer-samples 2 --seed 0
python -u run.py @common --actor-objective teacher-nll --teacher-prior uniform --teacher-candidates 128 --transfer-samples 2 --seed 0
python -u run.py @common --actor-objective teacher-ppo --teacher-uniform-prob 0 --teacher-candidates 64 --transfer-samples 0 --teacher-actor-samples 256 --surrogate-clipping on --ppo-clip 0.2 --seed 0
```

For a PPO mixture-proposal comparison, change `--teacher-uniform-prob`
from `0` to `0.1` in the PPO command.

## Random generation and training orders

Add `--teacher-order random` to the teacher-NLL command. Each fresh
solution and behavior-prior pool draw gets a uniform generation
permutation. Bitstrings and categorical solutions retain their original
variable coordinates. Every Adam step draws a new independent uniform
training permutation per sampled endpoint occurrence and computes its NLL
under that order. The panel weights stay fixed. The before/after NLL
diagnostics share an additional fixed set of orders.

The NLL averages conditional log-likelihood over training orders. KL
compares categorical distributions at the fresh
prefixes under each solution's original generation order. Its expectation
is the KL on the augmented `(order, solution)` distribution, with the
same uniform distribution over orders for both policies. The KL of the
order-marginalized solution distributions is a different quantity.
Warmup fresh PPO also uses
each sample's original generation order. The random-order option is
available for teacher-NLL.
