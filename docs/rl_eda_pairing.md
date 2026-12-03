# RL-EDA population-to-order pairing prototype

## Soft Sinkhorn context-weighted cross-training

`--train-pairing sinkhorn-soft` retains the full entropic transport plan instead
of Hungarian rounding. It uses the same bank RNG, filter, snapshot cost, epsilon,
iterations and refresh schedule as `sinkhorn`. Supports vanilla binary QUBO/NK,
including batched instances/restarts, and all scalar costs (`nll` keeps its
existing **mean log probability** sign). Entropy LP remains a separate algorithm.

For each run, Gamma has row/column masses 1/B. Normalize each row to obtain
alpha, with row sums 1. The implemented loss is

```text
L = sum[r,i,k,m] alpha[r,i,m] *
    (-w[r,i] * p_live_train[r,i,k,m](x[r,i,k]) / d_old_gen[r,i,k]
     + beta * KL(p_old_gen[r,i,k] || p_live_train[r,i,k,m])) / (R*B*n)
```

KL is averaged **per pair**, not KL to a probability mixture. There is no extra
division by the bank size, no joint-solution ratio, no PPO clipping, and no
gradient through alpha/cost/snapshot. This population-dependent coupling is a
surrogate, not an unbiased importance-sampling estimator. One-hot alpha recovers
the corresponding hard loss and gradient.

`--soft-coupling-chunk-size 1` controls bank columns per backward chunk. Each
epoch zeros gradients once, backpropagates and releases each chunk, then makes
one Adam step. Increasing the chunk size retains more graphs but gives the same
gradient up to floating point roundoff. Soft training processes B*B pairs per
epoch (versus B hard pairs), adding compute but **zero extra FE**.

`--pairing-refresh population` holds bank/alpha for all epochs. With `epoch`,
refreshes occur at 0,k,2k,... using `--pairing-every k`; cost always uses the
population-start snapshot. Float64 log-space Sinkhorn checks mass residuals
before/after row normalization, tolerance 1e-6 in Gamma units. Nonconvergence
raises an error with residual, epsilon and iterations; it does not fall back.
Alpha row/column errors are reported in alpha units (B times Gamma units).

CSV/text logs add expected transport cost, raw/normalized residual, alpha errors,
iterations/convergence, row entropy, effective contexts, max row weight and real
training pair count. `pairing.jsonl` stores Gamma/alpha, shapes, bank hashes and
selected columns. Assignment/columns-valid fields are null for soft mode.
Soft run names contain `sinkhorn-soft`, the cost and epsilon; a short digest
distinguishes iteration/chunk settings while avoiding long Windows paths.

After `python scripts/patch_rl_eda_io.py`, run from the baseline source directory:

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing sinkhorn --pairing-cost alignment --pairing-refresh epoch --pairing-every 5 --ot-eps 0.1 --ot-max-iters 200
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing sinkhorn-soft --pairing-cost alignment --pairing-refresh epoch --pairing-every 5 --ot-eps 0.1 --ot-max-iters 200 --soft-coupling-chunk-size 1
```

The constrained exploration variant is documented under **Entropy LP pairing**
below. It uses two score matrices and a fitness constraint, rather than a single
cost passed to Hungarian or Sinkhorn.

The source tree `baseline/RL-EDA/source_code` is edited directly and belongs to
the parent repository (no nested `.git`). The parent
repository tracks the reproducible adapter in `scripts/patch_rl_eda_pairing.py`,
standalone helper `scripts/rl_eda_pairing.py`, and unified patch
`scripts/patches/rl_eda_pairing.patch`. The existing IO adapter automatically
reapplies pairing after logging/naming; repeating it is safe:

```powershell
python scripts/patch_rl_eda_io.py
cd baseline/RL-EDA/source_code
```

The unified patch targets the upstream checkout **after** the IO adapter's
original IO/logging/naming stages. It includes the helper as utils/ot_pairing.py.
The adapter is the recommended application path because it checks code anchors
and copies helper/logger templates. A fresh checkout also needs the upstream
dependencies. Sinkhorn hard matching additionally requires SciPy; it is imported
only for sinkhorn, not for independent or random-bank.

## Commands (one line each; PowerShell compatible)

Original independent random-order RL-EDA (also the default):

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 20
```

Random matching from a fixed-per-population order bank:

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 20 --train-pairing random-bank
```

Sinkhorn matching, epsilon=0.1 for the **sign-flipped NLL** cost:

As of 2026-11-16, `--pairing-cost nll` uses `mean(log(p_observed))`, the
negative of its previous value. Minimizing this cost favors lower likelihood
contexts; Hungarian/Sinkhorn solver directions remain unchanged. Earlier run
logs retain their original sign convention. Independent sampling is unaffected.

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 20 --train-pairing sinkhorn --ot-eps 0.1 --ot-max-iters 200
```

Smoke (creates test outputs; clean them after inspection):

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 2 --nb_restarts 1 --budget 20 --lambda_ 10 --nb_train 2 --device cuda:0 --log-every 1 --train-pairing sinkhorn --ot-eps 0.1 --ot-max-iters 200
```

nb_instances_test=1 is instance 1. nb_instances_test=3 runs instances 1–3 at
10,000 FE **each**. No full research run is launched by the adapter.

## Semantics

Bank modes support vanilla (sigma,sigma) binary QUBO and NK RL-EDA: no
fixed/learned orders, known interaction graph, structural dropout, univariate
mode, parameter sharing, critic, Gibbs mode or noncausal training mask.

### Refresh each training epoch

`--pairing-refresh population` remains the default. Use `--pairing-refresh epoch`
to draw a new bank and compute a new assignment **every training epoch**:

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing sinkhorn --pairing-refresh epoch --ot-eps 0.1 --ot-max-iters 200
```

The corresponding matched-refresh random control is:

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing random-bank --pairing-refresh epoch
```

Bank RNG keys now include population, epoch and a separate bank/matching stream.
For equal seed/population/epoch, both controls get the same bank. Epoch mode
deep-copies the generator once at population start and uses that frozen snapshot
for **all cost forwards**, even while the live generator is being trained.
Each assignment is used for its epoch's single Adam step. The ratio denominator
and KL reference still use cached generation distributions throughout the whole
population. The independent mode keeps its original behavior regardless of this
refresh setting.

Epoch-refresh with B=10 and nb_train=50 requires 500 extra cost forwards per
population, versus 10 for population-refresh. This is a context-selected
conditional surrogate, not an unbiased gradient of the original independent
context objective. No search-quality or runtime improvement is guaranteed.

CSV/TRAIN add pairing_refresh and pairing_refreshes. In epoch mode,
pairing_seconds sums the epoch matching times, marginal error/iterations report
their maxima, and mean/matched costs are epoch averages. pairing.jsonl includes
pairing_epochs with every epoch's assignment, bank hash and diagnostics; it
labels the cost reference population-snapshot. The aggregate's top-level
assignment/hash describes the final epoch. Snapshot-copy overhead is outside
the matching timers. The adapter upgrades existing v1 installations and remains
idempotent; the unified patch includes both refresh modes for fresh installations.

After fitness sorting and caching generation-reference probabilities, generate
B=lambda_ full causal masks for each independent instance/restart. Their
orientation is exactly P.transpose @ triu(ones,1) @ P from OrderGenerator.
By default the bank is drawn once per population; both bank modes retain the assigned
masks throughout all nb_train epochs. Independent retains its original random
draw each epoch and executes no cost/bank work.

For each bank column broadcast that mask across the B fitness-sorted solutions
and run one batched generator forward. Apply the original probability thresholds
and compute -mean_bits(log(probability_of_observed_bit)). Costs are [runs,B,B]
with sorted solution rows. All matching work is under no_grad.

Sinkhorn processes each B-by-B matrix separately in float64 log space, with
uniform marginal mass 1/B. Stop at marginal error <=1e-6 or ot-max-iters;
nonconvergence is reported through the error rather than hidden. Hungarian
matching calls linear_sum_assignment(-plan), maximizing selected plan mass.
Using -log(plan) would be a different ablation and is not implemented.
Random-bank uses a random permutation of bank columns. Every result is checked
to be a bijection independently for each run.

Stateless, separately seeded CPU torch generators supply bank
draws and random matching. They never consume the global rollout RNG. Bank
hashes are identical across random-bank and sinkhorn for equal seed/population
and dimensions (plus epoch in epoch-refresh mode). In default population mode,
neither matching mode refreshes its assignment mid-population.
Generation denominator, generation KL reference, rank weights, Adam reset,
rollout code and FE accounting remain upstream expressions.

The direct cost-pairing comparison is **random-bank versus sinkhorn**. Comparing
either population-refresh bank mode against independent also changes
order-refresh frequency; epoch-refresh matches that frequency.
Both bank modes compute the column costs, so the random control includes that
forward-pass overhead. Pairing timing synchronizes CUDA at its boundaries.

## Diagnostics and validation

Bank-mode CONFIG/CSV/TRAIN include pairing mode, seconds, max marginal error,
max iterations, column-valid flag, mean cost and matched cost. pairing.jsonl
records each population's assignments per run, per-run errors/iterations,
selected plan mass and common bank SHA256. FE and per_run_metrics.csv retain
their existing definitions. Independent keeps its previous terminal/CSV fields.
Reapplying the IO adapter preserves these metrics and flags.

Validation covers private RNG isolation, equal banks across modes, mask column
bijections, sorted mean-NLL rows, Sinkhorn marginals, patch idempotence, and
generation-reference expressions. CUDA smoke uses two populations and two
instances: 20 FE/instance, 40 total. The independent path is compared against a
fresh upstream+IO reference on per-run fitness/means and policy loss/KL.
The unified patch is checked against that fresh reference with git apply --check.

This is a pairing prototype, not evidence of improved optimization performance.
Incremental retained banks and warm-start duals are deliberately deferred.

## Binary NK controls

The repository contains binary NK objective/loader code, but the initial checkout
has no native NK instance files. Generate reproducible random NK controls first:

```powershell
python scripts/patch_rl_eda_io.py
python scripts/generate_rl_eda_nk.py --n 256 --k 4 --instances 3 --seed 123
cd baseline/RL-EDA/source_code
```

The generator uses independent NumPy streams keyed by seed/n/k/instance, includes
each locus in its sorted K+1 neighborhood, and writes upstream-compatible tables
under instances/nk/256/4. Sidecars record seed, SHA256 and generated provenance.
Different existing files are never overwritten. These files are generated
controls, **not** the original paper dataset. Reusing the same files across modes
is required for comparison. Instance IDs for NK start at **0**, not 1.

```powershell
python -u main_rl_eda.py NK 256 4 --seed 0 --nb_instances_test 3 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing independent
python -u main_rl_eda.py NK 256 4 --seed 0 --nb_instances_test 3 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing random-bank --pairing-refresh epoch
python -u main_rl_eda.py NK 256 4 --seed 0 --nb_instances_test 3 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing sinkhorn --pairing-refresh epoch --ot-eps 0.1 --ot-max-iters 200
```

These commands evaluate instances 0–2 with 10,000 FE each. NK maximizes mean
table fitness; compare positive best/mean fields in metrics.csv/per_run_metrics.csv.
Legacy TXT uses the original sign convention. NK3 is still excluded from bank
modes because the cost helper is binary. NK smoke uses n=8,K=2, two instances,
20 FE/instance and validates lookup scores against the parent NK loader.

## Output-layer gradient alignment

Costs are separated into upstream `utils/cost.py`, installed from tracked
`scripts/rl_eda_cost.py` by the adapter (and included in the unified patch).
New options, with backward-compatible defaults:

- `--pairing-cost nll`: the previous mean observed-bit NLL.
- `--pairing-cost conditional-kl`: mean KL from old generation probabilities
  to old training-context probabilities, without rewards.
- `--pairing-cost alignment`: negative output-layer gradient dot product.
- `--train-pairing hungarian`: Hungarian directly minimizes the selected cost;
  Sinkhorn still maximizes transport-plan mass with Hungarian(-plan).
- `--pairing-every 5 --pairing-refresh epoch`: re-bank/re-pair at zero-based
  epochs 0,5,10,...; hold masks between refreshes. Default interval is 1.

Alignment freezes the generator at population start. Once per population/run,
compute G_ref = mean_i[(f_i-mean(f))*grad_output log p_old(x_i|gen_mask_i)].
The reference log likelihood sums over bits. For each candidate pair compute

    J_im = mean_bits[rank_i * p_observed_train / p_observed_gen
                    - beta * KL(p_old_gen || p_old_train)]
    C_im = -dot(G_ref, grad_output J_im).

Both output weights and bias are included; other layers are omitted. Reference
and pair gradients use the population-start snapshot even at later refreshes.
They include the original probability-threshold derivatives, signed ranks,
generation denominator and generation KL reference. No extra PPO ratio clipping
is added. A forward hook captures hidden activations and logits; analytic logit
derivatives and contractions avoid a separate backward for each of B squared
pairs. Pairing is detached and does not change the original optimizer/loss/FE.
The common population-averaging factor does not change hard assignment.
Alignment requires vanilla NeuralNet per-variable output layers, not Linear,
shared-parameter or categorical models.

This is an in-batch centered-fitness reference, not a held-out or unbiased
expected-fitness gradient estimate. All equal fitness yields zero reference.
The projection does not account for Adam preconditioning. Cost setup/reference
time is included in total run elapsed, outside the per-refresh pairing timers.
Alignment is signed and not in NLL units: start with Hungarian rather than
reusing an NLL Sinkhorn epsilon. Held-out predictive value and search improvement
still require experiments.

After applying the IO adapter, run in baseline/RL-EDA/source_code. Same bank
schedule, QUBO128/type5/instance1/seed0, 50 epochs, refresh every 5 steps:

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing random-bank --pairing-refresh epoch --pairing-every 5 --pairing-cost nll
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing hungarian --pairing-refresh epoch --pairing-every 5 --pairing-cost nll
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing hungarian --pairing-refresh epoch --pairing-every 5 --pairing-cost alignment
```

Logs record pairing_cost and refresh interval. Analytic gradients are checked
against autograd, including ratio, KL, negative ranks and threshold saturation.
CUDA smoke verifies actual upstream hooks, two runs, valid bijections and the
0,5 refresh schedule. Updated adapter and patch support fresh and existing clones.

## Upper-tail alignment

Use `--pairing-cost upper-tail-alignment` to replace only the reference signal
of alignment. For each instance/restart, retain the previous 10 evaluated
populations, **excluding the current population**. Set tau to their pooled 80th
fitness percentile and T=max(.5*(q90-q50),tail_temp_floor). Compute
`a_i=sigmoid((f_i-tau)/T)` and use centered a instead of centered raw fitness
in G_ref. Candidate pair gradients keep the same signed ranks, generation ratio
denominator and KL penalty as raw-fitness alignment. Output weights and bias,
snapshot, solver, bank RNG and refresh semantics are unchanged.

Flags: `--tail-window 10`, `--tail-quantile 0.8`, `--tail-temp-floor 1.0`.
The floor is in raw fitness units: 1 is a QUBO starting setting, not a tuned NK
temperature. The first population has no past observations and uses constant
a=.5, hence zero reference and tied costs (deterministic Hungarian tie handling).
History is appended only after freezing the current signal. Thresholds and
temperature stay fixed through all refreshes of that population. Equal fitness
within a batch produces exactly zero centered reference. The centering uses a
shift before the mean to avoid floating-point artifacts for equal values.

`pairing.jsonl` records per-run tail_threshold, tail_temperature, history length,
warm-up flag, current-batch soft score mean, current-batch fraction above the
past threshold, and tail_reference_norm, also inside each refresh record. These
use already evaluated rollout fitness and consume zero extra FE. This is not a
post-update held-out tail-probability estimate; that diagnostic would require
separate, explicitly budgeted evaluated rollouts. No such oracle probe is enabled
by default. The reference remains in-batch, may saturate, and does not measure
basin coverage or guarantee improved best-so-far.

From root, reapply `python scripts/patch_rl_eda_io.py`, then enter
baseline/RL-EDA/source_code and run:

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing hungarian --pairing-refresh epoch --pairing-every 5 --pairing-cost upper-tail-alignment --tail-window 10 --tail-quantile 0.8 --tail-temp-floor 1
```

Compare against raw `--pairing-cost alignment` and random-bank at the same bank
schedule, budget and 50 epochs. Shared seed/population/epoch still yields the
same banks. Tests cover past-only/per-run quantiles, floor, warm-up, zero-tie
reference and agreement with autograd; CUDA smoke checks rolling window counts,
fixed thresholds across epochs and unchanged FE.


## Expected-improvement alignment

Use `--pairing-cost ei-alignment` for `a_i=max(f_i-tau,0)` with the same
past-only per-run threshold (`--tail-window 10 --tail-quantile 0.8`). Only
reference scores change relative to upper-tail alignment: candidate gradients,
generation contexts, frozen population snapshot, bank RNG and matching schedule
stay the same. This cost has no temperature; `--tail-temp-floor` is unused.
The first population uses zero scores because no history exists. All-zero or
constant-score batches have zero centered reference and tied costs; there is
no fallback signal. Centered scores remain an in-batch gradient estimate.

`pairing.jsonl` records `ei_score_mean`, `ei_positive_fraction`, `ei_all_zero`
and cumulative `ei_all_zero_rate`, independently per instance/restart.
`ei_populations` is the denominator of the cumulative rate, including warm-up.
Counters advance once per evaluated population, never once per epoch refresh.
The existing `tail_threshold`, `tail_history_populations`, `tail_warmup` and
`tail_reference_norm` fields also apply. No additional oracle calls are made.

From root, apply `python scripts/patch_rl_eda_io.py`, enter
`baseline/RL-EDA/source_code`, then run the 50-epoch comparison configuration:

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing hungarian --pairing-refresh epoch --pairing-every 5 --pairing-cost ei-alignment --tail-window 10 --tail-quantile 0.8
```

Compare with `--pairing-cost upper-tail-alignment --tail-temp-floor 1` using
the same remaining arguments. Evaluate best-so-far and first FE reaching each
incumbent across seeds; the new cost does not guarantee improved search.


## Best-of-two alignment

Use `--pairing-cost best-of-two-alignment` for
`a_i=sum_{j != i} max(f_i-f_j,0)/(B-1)`. Compute `G_ref` using these scores
DIRECTLY, without subtracting their batch mean. Opponent fitness already
provides the baseline in the score-function derivation of expected best-of-two.
Under independent identically distributed rollouts from the generation policy,
`2*G_ref` estimates its output-layer gradient. The factor 2 is omitted for hard
Hungarian matching. No quantile, history, temperature or extra FE is required.
The `--tail-*` settings are unused by this cost. Fitness ties contribute zero
pairwise margin; a fully tied batch or singleton has zero reference and tied
costs, without fallback. Generation contexts, candidate ratio/KL/rank gradients,
frozen snapshot, bank RNG and refresh schedule remain unchanged.

`pairing.jsonl` records per-run `best_of_two_score_mean`,
`best_of_two_positive_fraction`, `best_of_two_all_zero` and
`best_of_two_reference_norm`, including each refresh. Scores/reference are fixed
once per population. These are in-batch diagnostics, not held-out improvement
measurements, and do not guarantee plateau escape.

From root, apply `python scripts/patch_rl_eda_io.py`, enter
`baseline/RL-EDA/source_code`, then run QUBO128/type5/instance1/seed0 with 50 epochs:

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing hungarian --pairing-refresh epoch --pairing-every 5 --pairing-cost best-of-two-alignment
```

Compare against EI and sigmoid alignment with the same remaining settings.
Tests check the numerical example, ties/singletons, row permutation invariance,
uncentered generation reference, candidate gradients against autograd and the
exact expected-best-of-two gradient on an enumerated Bernoulli problem.


## Entropy LP pairing

Run `--train-pairing entropy-lp --pairing-cost entropy-fitness` (the mode also
selects this cost automatically when `--pairing-cost` is omitted). This variant
maximizes conditional-entropy progress with predicted best-of-two fitness
progress at least that of uniform random coupling on the SAME bank.
It uses the existing output-layer approximation and zero additional FE.

At population start, use the frozen old policy and the sorted generation
contexts to construct two uncentered score-function references:

- Fitness: `a_i=mean_{j!=i} max(f_i-f_j,0)`, then `G_F=mean_i a_i grad log q_i`.
  As in best-of-two alignment, this is HALF the best-of-two gradient estimator;
  multiplying it by 2 leaves the feasible set and LP optimizer unchanged.
- Entropy: `s_i=-mean_bits log p_generation(observed_bit)`, then
  `G_H=mean_i s_i grad log q_i`. The joint log probability is used in the score
  gradient, while `s_i` includes the required division by problem dimension.
  Scores are detached; neither reference subtracts its batch mean.

Each bank column uses one forward to obtain candidate output-layer gradients
`g_im` of the original signed-rank ratio minus KL surrogate. Compute
`A_im=<G_F,g_im>` and `E_im=<G_H,g_im>`, preserving generation denominators and
KL references. Solve independently for every instance/restart using SciPy HiGHS:

```text
maximize sum Gamma_im E_im
subject to Gamma >= 0,
           Gamma 1 = Gamma.T 1 = 1/B,
           sum Gamma_im A_im >= A.mean()
```

Rows follow fitness-sorted solutions; columns follow the private-RNG order
bank. The uniform coupling `Gamma_0=1/B^2` is always feasible. Objective and
fitness constraint are rescaled independently for numerical conditioning;
there is no hand-chosen mixing coefficient or entropy regularization. The LP
dual coefficient is logged in the original score units. `--ot-eps` and
`--ot-max-iters` are unused by this solver, as are all `--tail-*` options.

The soft solution is NOT rounded by Hungarian. Decompose `B*Gamma` into a
Birkhoff mixture of whole permutations, validate reconstruction, and sample one
whole bijection per refresh using a separate private RNG stream. Return its
matched masks to the unchanged RL-EDA loss/update loop; hold it until the next
refresh. The bank stream remains identical to other modes at the same
seed/population/epoch. Constraints hold for the linear score IN EXPECTATION
over this permutation sampling, within numerical tolerance. An individual
sample can fall below the fitness baseline. No LP failure is silently replaced
with an unrelated matcher. Equal fitness yields a vacuous fitness constraint,
so entropy still determines the coupling; singletons remain supported.

`pairing.jsonl` records `generation_surprisal_mean`, both reference norms and
`entropy_lp_per_run` for each refresh. Each run record includes the uniform-bank
fitness/entropy baselines, LP expected scores, fitness slack, dual lambda,
marginal error, iteration count, soft plan, mixture weights/permutations,
selected component, reconstruction error, mixture expected scores, and sampled
fitness/entropy scores. Generic `pairing_mean_cost`/`pairing_matched_cost` are
negative entropy projections in this mode, not NLL or realized entropy.
The standard CONFIG/TRAIN/DONE format and per-population CSV schedule remain.

From root, apply the adapter and run QUBO128/type5/instance1/seed0, 10,000 FE,
50 epochs per population and refresh every 5 epochs:

```powershell
python scripts/patch_rl_eda_io.py
cd baseline/RL-EDA/source_code
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing entropy-lp --pairing-cost entropy-fitness --pairing-refresh epoch --pairing-every 5
```

Compare with best-of-two Hungarian and random-bank at the same bank refresh,
budget and 50 epochs. LP adds solver/decomposition time. All projections are
fixed-snapshot, in-batch, output-layer first-order estimates. Adam updates are
not linear in the coupling and these estimates do not guarantee realized
fitness gains, higher marginal entropy, or plateau escape. No preconditioner
or extra post-update oracle probes are introduced. Existing fitness logs and
next-population generation surprisal permit observation, not a held-out causal
validation of these predictions. Controlled post-update probes would require
separate explicit FE accounting for fitness.


## Population-likelihood bank filter

Bank selection and matching are independent options:
`--pairing-bank-filter {none,low-pop-likelihood}` (default `none`) and
`--pairing-candidates M` (default the population size B). Filtering requires
M>B; all modes require M>=B. These options apply to bank pairing modes, not
`independent`. Use M=40 and B=10 for the initial comparison.

At each refresh, draw M orders with the existing private bank RNG. Evaluate
the CURRENT fitness-sorted population under those orders using the frozen
population-start policy. Define positive mean-bit NLL, then compute

```text
log_q = -n * nll.double()
log_q_ref = logsumexp(log_q, dim=2, keepdim=True) - log(M)
R = (log_q-log_q_ref).amax(dim=1)
```

The multiplication by n occurs BEFORE logsumexp: the reference is the mixture
of whole-solution probabilities. The public matching cost named `nll` currently
has REVERSED sign (mean log probability), so candidate scoring explicitly
negates it to obtain positive NLL before this calculation. It does not change
the matching cost sign or any fitness objective.

`low-pop-likelihood` stably sorts R independently per instance/restart and
keeps exactly the B smallest columns. It minimizes the worst retained R among
candidate subsets of size B. Positive scores are valid: if all scores are
positive, still retain exactly B orders and log the positive maximum. No
population is skipped. `none` retains the first B candidate columns from the
same M-order draw. The uniform mixture baseline uses ALL M candidates in both
modes, before selection. Selected columns are gathered before the chosen
random/Hungarian/Sinkhorn/LP matcher runs. Random matching is a private-RNG
bijection of the B retained columns, each used once. NLL matching reuses the
candidate likelihood forwards. Filtering adds model scoring time, zero FE.
Generation orders, ratio/KL loss and Adam update count remain unchanged.
Old commands with none/M=B retain their original bank draws and assignments.

Each refresh in `pairing.jsonl` records:

- `pairing_candidate_bank_sha256`: hash of the full M-order candidate bank.
- `pairing_bank_selected_columns`: B retained candidate indices per run.
- `pairing_bank_max_score`: largest retained R per run, including positive values.
- `pairing_candidates_negative_score`: number of the M candidates with R<0.
- `pairing_candidate_scores`: all R values for auditing the selection.
- `pairing_bank_sha256`: hash of the retained training bank.

Candidate scores are also computed for an explicit M with filter none, making
the control directly comparable. Old non-NLL commands with implicit M=B and
filter none avoid extra likelihood forwards and use null R diagnostics.
CONFIG logs show the filter and effective M. CSV/log intervals are unchanged.

From root, apply `python scripts/patch_rl_eda_io.py` and enter
`baseline/RL-EDA/source_code`. First compare these two random matching cells
with 50 epochs and refresh every 5 epochs:

```powershell
# Top-B filtered bank, random matching
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing random-bank --pairing-refresh epoch --pairing-every 5 --pairing-cost nll --pairing-candidates 40 --pairing-bank-filter low-pop-likelihood

# First B random candidates, same random matching
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing random-bank --pairing-refresh epoch --pairing-every 5 --pairing-cost nll --pairing-candidates 40 --pairing-bank-filter none
```

For the two Hungarian cells change only `--train-pairing random-bank` to
`--train-pairing hungarian` in both commands. Keep the same reverse-NLL cost
and schedule. R diagnoses the old policy's contexts on the current population;
it is not a guarantee about next-population duplication or improved fitness.
The existing logger does not measure solution duplication; that needs a
separate diagnostic before making duplicate-rate comparisons.
## Replay preference transfer on native RL-EDA

The standalone RL-EDA runner enables preference transfer with
`--replay-coef 0.1`. The default coefficient is zero. Each instance/restart
has its own historical buffer. It keeps up to 512 distinct endpoints, takes
the best 64 by raw fitness, and fills the 128-entry elite view by Hamming
diversity. For each fresh solution, it samples at most one strictly fitter
historical endpoint from that view using softmax fitness at temperature 200.
The first population only fills the archive.

RL-EDA keeps its native fresh rank loss, generation denominator and
generation KL reference. The winner and loser share the loser's current
training mask, and the frozen old generator scores both under that mask.
The joint preference loss uses the same log-sigmoid and normalization as
continuous preference transfer. It shares the fresh backward pass and adds
zero FEs. The loss and margin in the logs come from the last training forward.

From the repository root in PowerShell:

```powershell
python scripts/patch_rl_eda_io.py
Push-Location baseline/RL-EDA/source_code
python -u main_rl_eda.py QUBO 128 5 --nb_instances_test 1 --nb_restarts 1 --budget 5000 --lambda_ 10 --nb_train 50 --nh 64 --numberHiddenLayersG 1 --beta 1 --grad-clip 10 --device cuda:0 --log-every 1 --train-pairing independent --replay-coef 0.1 --replay-pool-size 512 --replay-capacity 128 --replay-topk 64 --replay-temperature 200 --seed 0
Pop-Location
```

For the matched no-replay control, use `--replay-coef 0` with all other flags
held fixed. The runner uses Adam with learning rate 0.001 and native RL-EDA
probability floors and fresh loss.
