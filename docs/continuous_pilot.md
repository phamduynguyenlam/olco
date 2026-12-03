# Continuous latent AR pilot

Entry point: `python run.py --policy-arch continuous-ar --optimizer rl-eda`.
The RL-EDA baseline is retained as an independent experimental control; this
pilot does not change its code. The former main DAG paths have been removed; their reports remain archived. Continuous checkpoints use `continuous-ar-v1` and
round-trip through `utils.checkpoints.load_checkpoint` for the per-variable model.
Historical shared-MLP checkpoints require their original Git revision. Training does not resume
checkpoints and structural diagnostics do not apply to this pilot.

## Policy and probability convention

Binary variables follow fixed natural order. Draw one `u ~ N(0,I_d)` per
solution and use it for every bit. The bit logit is
`b_theta,j(x_<j) + W_j dot u`. The per-variable masked MLPs and target embeddings are
implemented in the extracted `MaskedConditionalNetwork` (`utils/masked_network.py`); the strict lower-triangular prefix mask
blocks the current bit and all future bits. `W` is trainable, initialized with
Gaussian standard deviation .01. Default latent dimension is 16 (changed from 4
on 2026-11-19). Commands below explicitly using `--latent-dim 4` retain the
historical four-dimensional experiment configuration.

Sampling, teacher-forced scoring and training all use the same categorical
softmax representation of a Bernoulli distribution. The default probability
floor is zero; `--probability-floor 0.001` enables the hard clamp described below.
`sample(U)` returns binary solutions; `action_logits(X,U)` returns
`[B,n,2]`; `log_prob_matrix(X,U_bank)` returns `[B,M]` JOINT log likelihood,
summing bit log probabilities. The latter chunks solution-latent pairs using
`--likelihood-chunk-size`.

## Three training latent modes

Freeze the entire old policy before each population, then draw generation
latents from the fixed Gaussian and generate solutions. Cache generation
latents, selected-bit log probabilities and full old Bernoulli distributions.
Evaluate every generated solution once through the existing EvaluationCounter.
Caching and extra objective-based diagnostics are disabled for this pilot.

- `--cross-training none`: train each solution at its generation latent.
- `--cross-training prior`: draw M Gaussian candidates, retain their first B
  columns, then randomly match those B columns one-to-one to solutions.
- `--cross-training low-pop-likelihood`: score all M candidates on the current
  evaluated population under the frozen old policy. With joint log likelihood
  `ell[i,m]`, compute `ref[i]=logsumexp_m(ell[i,m])-log(M)` and
  `R[m]=max_i(ell[i,m]-ref[i])`. Retain exactly the B smallest R values, using
  ascending candidate indices for ties, then apply the same random bijection.
  Positive maximum retained R is a valid outcome, not a failure.

Defaults: `--latent-candidates 40 --latent-refresh-every 5`. Refresh training
latents at epochs 0,5,... under the SAME old policy throughout the population.
Keep the selected assignment between refreshes. M must cover the largest actual
population; a partial final batch uses its actual B. Bank and assignment RNGs
are separate private streams keyed by seed/population/refresh epoch; they do not
consume rollout RNG. Prior and filter share candidate banks and assignments at
matching keys. Generation latents are never filtered or optimized.

## Loss and optimization

All modes use the same UNCLIPPED per-bit surrogate:

```text
log_ratio_ij = log q_live(x_ij | x_i,<j, u_i^T)
             - log q_old(x_ij | x_i,<j, u_i^G)
loss = -mean_ij(w_i * exp(log_ratio_ij))
       + beta * mean_ij KL(Bern_old_gen_ij || Bern_live_train_ij)
```

`w_i` comes from the existing RewardProcessor's RL-EDA rank branch, detached;
the effective reward is always rank and no EMA baseline is used. Ties and
singleton weights follow that processor (the singleton weight is -1).
The denominator always remains the cached GENERATION quantity in all epochs.
By default the KL reference is also generation. With `--kl-reference training`,
cache full old-policy Bernoulli distributions at the assigned TRAINING latent
on each latent refresh, retaining that cache between refreshes. The old policy
is still the population-start snapshot. The live numerator and KL comparison
use the assigned TRAINING latent in either case.
No PPO clipping, posterior MH or graph update is used. Training-bank matching
defaults to random; optional hard OT matching is described below.

`--ppo-epochs` specifies full-batch Adam steps per population; pilot commands
set it to 50. `--ppo-kl-coef` specifies beta. Adam is reset once at population
start; moments persist across all steps within that population. Updates use the full batch and mean reduction; minibatch/reduction switches are removed. The ordinary `--grad-clip` still applies.
The historical CLI default of four PPO epochs is not changed: specify 50 for
research comparisons.

The filtered training bank depends on the population being trained. These
updates are a surrogate ablation, not unbiased importance sampling. High or
low R does not guarantee exploration or better objective values after Adam.

## Logs and checkpoints

`config.json` records the architecture, exact surrogate, Gaussian prior,
probability convention, generation ratio/KL reference and effective rank reward.
`metrics.csv` records each population: best-so-far, FE and actual evaluations,
generator updates, KL, loss, gradient norm, wall-clock and
`population_unique_fraction` (distinct bitstrings divided by actual B).
EvaluationCounter's duplicate rate is cumulative across populations and is
different from this within-population fraction. Graph metrics are omitted.

For bank modes, `latents.jsonl` records every refresh: candidate-bank hash,
retained candidate columns, assignment, maximum retained R, min/max R over all
candidates, count of negative R scores, population, epoch, actual B and FE.
`metrics.txt` mirrors terminal CONFIG/TRAIN/DONE lines at `--log-every`, while
CSV keeps every population. Checkpoints preserve policy, optimizer state,
counter, benchmark, effective architecture metadata and RNG states. No trained
state or diagnostics are written into research outputs by the smoke checks.

## Pilot commands (not run automatically)

From the repository root, QUBO128/type5/PUBOi instance1/seed0, 10,000 FE per mode:

```powershell
foreach ($latentMode in 'none', 'prior', 'low-pop-likelihood') {
    python run.py --policy-arch continuous-ar --optimizer rl-eda --cross-training $latentMode --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --seed 0 --budget 10000 --batch-size 10 --latent-dim 4 --latent-candidates 40 --latent-refresh-every 5 --ppo-epochs 50 --ppo-kl-coef 1.0 --reward rank --device cuda:0 --log-every 1
}
```

Automatic run names include continuous architecture, latent dimension,
cross-training mode, optimizer, problem/source/instance/seed and UTC+07 timestamp.
Change seed and repeat all three modes for paired comparisons. The generator,
loss, update count and FE must be held fixed; bank scoring adds compute time.

## Validation

Unit tests cover masked causality, normalization, rollout/teacher-forcing
agreement, latent gradients, exact loss and gradients with generation-context
references, detached weights/targets, private bank RNG, positive-R retention,
tie handling, partial populations and Adam reset/update counts. The regression
suite rejects removed DAG checkpoints and verifies migration of retired config fields in old continuous checkpoints.

CPU smoke through `python run.py` uses n=6, budget=31, batch_size=10, M=40 and
50 epochs for all three modes, including a final singleton: each consumes 31
evaluations and performs 200 generator updates. It verifies checkpoint strict
round-trip, terminal/text mirrors, log interval and all 40 shared bank hashes.
Smoke artifacts are inspected and then removed under AGENTS.md.

## KL-reference ablation

`--kl-reference generation|training` defaults to `generation`, preserving old
continuous runs and checkpoints missing this config field. It applies only to
continuous-ar; the former main DAG/PPO paths have been removed. `training` changes
only the full-distribution KL target:

```text
generation: KL(q_old(. | x_<j,u_G) || q_live(. | x_<j,u_T))
training:   KL(q_old(. | x_<j,u_T) || q_live(. | x_<j,u_T))
ratio:      q_live(x_j | x_<j,u_T) / q_old(x_j | x_<j,u_G)   # both modes
```

Training KL uses the old snapshot, not the live network or a refreshed snapshot.
Cache it after selecting and assigning u_T at epochs 0,5,...; keep it fixed
between refreshes. With cross-training none, u_T=u_G and both choices coincide.
Training-reference KL is zero at the initial snapshot, but can be nonzero at a
later refresh because the live policy has already changed. The flag does not
alter rank weights, bank/filter/assignment RNG, FE, Adam reset or update count.
It adds one old-policy full-batch forward per refresh for bank modes, zero FE.

`config.json`, checkpoints and CONFIG logs identify both ratio and KL reference.
Every latent refresh record also includes `kl_reference`. New automatic run
names use `klt` for training KL; generation names remain compatible. No claim
is made that this ablation prevents collapse or creates unbiased importance
sampling.

From root, rerun only prior/filter for paired seeds 0 through 5:

```powershell
foreach ($runSeed in 0..5) {
    foreach ($latentMode in 'prior', 'low-pop-likelihood') {
        python run.py --policy-arch continuous-ar --optimizer rl-eda --cross-training $latentMode --kl-reference training --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --latent-dim 4 --latent-candidates 40 --latent-refresh-every 5 --ppo-epochs 50 --ppo-kl-coef 1.0 --reward rank --device cuda:0 --log-every 1 --seed $runSeed
        if ($LASTEXITCODE -ne 0) { throw "Run failed: seed=$runSeed mode=$latentMode" }
    }
}
```

This schedules 12 research runs. They are not launched by validation. CPU smoke
checks both KL choices for prior/filter, including a final singleton, fixed FE
and 50 updates/population. Unit tests check refreshed frozen KL targets, an
unchanged generation denominator, initial zero training KL, exact equivalence
for none, and loading an older continuous checkpoint without the new field.


## Probability-floor ablation

`--probability-floor 0.001` clamps the final Bernoulli probability to
`[0.001,0.999]`. It is a hard clamp using the same two Threshold operations as
RL-EDA (including zero gradient at/beyond the clamp boundaries). It is not a
smooth mixture with a uniform policy or a straight-through estimator. The
operation is applied after the backbone plus latent logit, in their shared
probability path. Sampling, recorded rollout probabilities, old-policy caches,
teacher-forced scoring, joint likelihood for R, live ratios and KL therefore
all use the floored distribution. No objective calls are added.

The default is `--probability-floor 0`: the previous logit path and policy state
keys are preserved exactly. Historical continuous checkpoints missing the flag
load with zero floor; new checkpoints reconstruct the floor from config. The
flag is continuous-only, finite and in [0,0.5). Config/checkpoint metadata and
CONFIG terminal/text logs record it. Automatic floor run names include `pf0.001`
and `klg`/`klt`, with `lowpop` as the compact filtered-mode label.

For the first comparison, keep training-reference KL as in the latest ablation
and change only the probability floor. All three modes, seed0/instance1, 50
Adam steps per population and the existing Gaussian/bank configuration:

```powershell
foreach ($latentMode in 'none', 'prior', 'low-pop-likelihood') {
    python run.py --policy-arch continuous-ar --optimizer rl-eda --cross-training $latentMode --kl-reference training --probability-floor 0.001 --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --latent-dim 4 --latent-candidates 40 --latent-refresh-every 5 --ppo-epochs 50 --ppo-kl-coef 1.0 --reward rank --device cuda:0 --log-every 1 --seed 0
}
```

Compare these against the same modes with `--probability-floor 0` and the SAME
KL reference. To ablate against the original generation-KL experiments, set
`--kl-reference generation` in both floor and no-floor configurations. Do not
attribute simultaneous floor and KL changes to the floor alone.

The clamp prevents individual conditional probabilities from approaching 0/1
beyond the chosen bounds; it does not guarantee basin escape, latent sensitivity
or large within-population diversity. Hard-clipped coordinates can have zero
gradient. Assess best-so-far, distinct-bitstring fraction, duplicate rate and
wall-clock across matched seeds rather than treating the floor as a solution
to collapse in advance.

Validation checks saturated probabilities and gradients, joint normalization,
recorded rollout/teacher-forcing agreement, exact disabled-floor behavior,
legacy/new checkpoint reconstruction and CPU smoke for all three modes with
50 updates/population and a final singleton. Temporary outputs are cleaned.


## Continuous hard OT matching

`--latent-pairing random|hungarian` controls assignment AFTER bank selection.
The default `random` preserves historical bank hashes, private randperm draws,
assignments and automatic run names. The flag applies to continuous-ar;
Hungarian requires cross-training prior or low-pop-likelihood. With none,
generation pairs are retained and Hungarian is rejected.

Candidate generation, frozen scoring and top-B/first-B selection are unchanged.
For the selected B columns, reuse the already computed JOINT log probabilities:

```text
selected_bank = candidate_bank[selected_columns]
selected_ell  = ell[:, selected_columns]
C = selected_ell / n
assignment = argmin_permutation sum_i C[i, assignment[i]]
U_train = selected_bank[assignment]
```

This is reverse NLL: minimizing log probability selects harder-to-regenerate
pairs, the opposite of minimizing positive NLL. SciPy's linear_sum_assignment
solves the hard B-by-B assignment directly, with no Sinkhorn temperature or
latent-dimension-specific tuning. No extra model forward or objective query is
needed. Install the optional solver dependency with
`python -m pip install -e ".[ot]"` if SciPy is unavailable. Singleton assignments
are handled directly. Invalid shapes and nonfinite scores raise explicit errors.
The helper is `utils/continuous_pairing.py`, independent of permutation hooks.

Solution rows are NOT sorted. Rewards, rank weights, generation denominators
and old rollout caches keep their existing row indices. The continuous
estimator is unchanged. When KL reference is training, freeze its target AFTER
the final assignment using exactly U_train; cache lifetime, snapshot, Adam reset,
gradient clipping and refresh schedule remain unchanged. Hungarian does not
consume bank RNG or rollout RNG. Bank selection and matching remain separate,
allowing the full 2x2 comparison of prior/filter and random/Hungarian.

Config, checkpoint metadata, terminal CONFIG and every latent refresh record
include `latent_pairing`. Hungarian automatic names include `hung`; historical
random names are unchanged. Existing refresh fields remain, with the explicit
convention: `assignment[i]` indexes a POSITION in `selected_columns`, not an
original candidate ID. The assigned candidate for row i is therefore
`selected_columns[assignment[i]]`.

Additional refresh diagnostics:

- `pairing_cost="logprob"`, `pairing_cost_reference="population-snapshot"`.
- `random_expected_cost=C.mean()`: expected MEAN matched cost under uniform
  random one-to-one assignment on the selected bank.
- `matched_cost=mean_i C[i,assignment[i]]`.
- `pairing_gain=random_expected_cost-matched_cost`: nonnegative within numerical
  tolerance for Hungarian. A random realization may have negative gain.
- `pairing_interaction_rms`: root mean square of
  `C-row_mean-column_mean+grand_mean`. Row/column offsets cannot change the
  optimal assignment; this diagnostic isolates pair-specific structure.

The first research comparison holds KL=training and probability_floor=0,
changing only matching within the PRIOR bank. From root:

```powershell
foreach ($runSeed in 0..5) {
    foreach ($pairing in 'random', 'hungarian') {
        python run.py --policy-arch continuous-ar --optimizer rl-eda --cross-training prior --latent-pairing $pairing --kl-reference training --probability-floor 0 --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --latent-dim 4 --latent-candidates 40 --latent-refresh-every 5 --ppo-epochs 50 --ppo-kl-coef 1.0 --reward rank --device cuda:0 --log-every 1 --seed $runSeed
        if ($LASTEXITCODE -ne 0) { throw "Failed: seed=$runSeed pairing=$pairing" }
    }
}
```

This schedules 12 runs; validation does not launch them. To start with seed 0
alone, replace `0..5` with `0`. The next stage changes only cross-training prior
to low-pop-likelihood, yielding the other two cells of the 2x2 design.
Lower matched cost is not itself evidence of improved search: the cost contains
no fitness signal. Compare best-so-far and anytime performance across paired
seeds, using gain/interaction RMS to diagnose when assignment has signal.

Validation covers known optimum and sign, bijections, B=1, nonfinite errors,
private random behavior, frozen scoring with a changed live policy, scoring
forward reuse, post-assignment training-KL targets and old checkpoints. Temporary
CPU integration smoke exercises both bank selections and both matchers, with a
partial final batch, 50 updates per population, FE/update counts, checkpoint
round-trip, diagnostics and exact terminal/text log mirrors; outputs are cleaned.


## Continuous gradient-alignment cost

`--latent-pairing-cost logprob|alignment` selects the cost independently of
prior/filter bank selection and random/Hungarian assignment. The default
logprob preserves historical behavior and automatic names. Alignment requires
one of the two training-bank modes; none keeps generation pairs and is rejected
with alignment. Default cross-training, KL, probability floor and update count
are unchanged. The original continuous estimator is unchanged.

The first alignment prototype projects gradients onto the SHARED FINAL OUTPUT
layer (both logits' weights and biases) plus the per-variable latent matrix W.
It does not include hidden-layer/embedding gradients or Adam preconditioning.
Using only already evaluated population fitness, freeze once per population:

```text
G_ref = mean_i (f_i - mean(f)) grad_out,W log q_old(x_i | u_i^G)
g_im = grad_out,W [ w_i mean_j(q_old(x_ij | u_m)/q_old(x_ij | u_i^G))
                   - beta mean_j KL(old_reference_ij || q_old(. | u_m)) ]
C_im = -dot(G_ref, g_im)
```

This uses centered RAW FITNESS for the reference, matching the earlier raw
alignment experiment. It is not the best-of-two, sigmoid-tail or EI reference.
Rank weights remain signed and detached. The candidate gradient maximizes the
same ratio-minus-KL surrogate as training, evaluated at the old snapshot, with
the cached GENERATION denominator. KL reference follows the current flag.
For training KL, old_reference is q_old at that candidate training latent, so
its KL gradient at the snapshot is mathematically zero; beta still regularizes
subsequent live-policy training steps. Generation KL can contribute nonzero
cross-context gradients. At extreme ratios, the implementation follows the
estimator's log-softmax Jacobian accumulation to retain numerical agreement
with autograd. Probability-floor thresholds and zero clipped gradients apply.

`utils/continuous_alignment.py` uses a temporary output-layer hook, analytically
forming reference gradients and pair projections; the hook is removed even if
forward fails. It computes the reference once per population, then uses one
batched forward per selected latent column at each refresh, without separate
backward calls per pair. This adds model scoring time relative to logprob,
which reuses bank likelihood directly, but adds ZERO objective FE. The old
snapshot, current-population row order, bank RNG and assignment RNG are fixed
as before. No fresh reward evaluation, sorting or latent optimization occurs.

Hungarian minimizes this C directly (no division by n again). Random assignment
can also log the alignment matrix; it keeps the same historical random training
trajectory. Gain and interaction RMS diagnostics use alignment units, not log
probabilities. Every refresh includes `alignment_reference_norm`,
`alignment_gradient_scope` and `alignment_reference_signal`; config/checkpoint
metadata include the scope/signal as well. Constant-fitness and singleton
populations have exactly zero centered reference and tied alignment costs;
there is no fallback signal. Automatic alignment names include `aln` and the
solver label. Existing logprob names are unchanged.

From root, prior bank + Hungarian alignment, training KL, no floor, instance1,
seed0, matching the previous OT protocol:

```powershell
python run.py --policy-arch continuous-ar --optimizer rl-eda --cross-training prior --latent-pairing hungarian --latent-pairing-cost alignment --kl-reference training --probability-floor 0 --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --latent-dim 4 --latent-candidates 40 --latent-refresh-every 5 --ppo-epochs 50 --ppo-kl-coef 1.0 --reward rank --device cuda:0 --log-every 1 --seed 0
```

Change only `--latent-pairing-cost logprob` for the cost control. Change only
cross-training to low-pop-likelihood for filtered banks; random assignment
remains available as a separate control. Use matching seeds, budget, refresh
and 50 updates. This in-batch centered-fitness direction is not an unbiased
held-out fitness gradient or a guarantee of better best-so-far after Adam.

Tests compare reference and every pair projection to autograd for both KL
references, with/without probability floor and saturated coordinates. They
check optimal assignments, zero/tied references, unchanged generation caches,
post-assignment KL targets and exact random-mode trajectory equivalence.
Temporary CPU smoke covers both bank selections, KL references, a singleton,
FE/update counts, metadata, checkpoints and log mirrors; outputs are removed.


## Finite-step lookahead pairing (v1)

This is optimizer-aware assignment reranking for continuous-ar + rl-eda with a
prior training bank (filter is also accepted for controlled follow-up tests).
It does NOT change the generator architecture, training loss, Gaussian prior,
reward/rank conventions or FE budget. It does not add logdet, replay/history,
extra sampling, oracle probes or an exploration bonus. It is not Hungarian
optimization of a nonlinear transport objective.

Enable `--latent-pairing lookahead --latent-pairing-cost alignment`.
The unchanged old-snapshot alignment matrix supplies the baseline Hungarian
assignment pi0. A separate private proposal RNG (stream 3, distinct from bank 1
and random matcher 2) builds a deduplicated pool: pi0, one random bijection and
up to Kc-2 baseline swap neighbors (six at the default Kc=8). Small B reduces the
actual count; B=1/2 have exhaustive coverage when the default cap permits it.
No cycles, iterative local search or hidden candidate refill is added.
The finite pool need not contain the global optimum among B! assignments.

At each refresh, AFTER real Adam has been reset at population start and BEFORE
the actual epoch update, freeze the CURRENT live policy/Adam state z_e. A single
scratch policy and correctly remapped scratch Adam are created, then restored
to the SAME z_e for every candidate. Each candidate performs H full-batch
backward/global-clipping/Adam steps of the unchanged estimator, over ALL model
parameters including hidden layers, embeddings and latent W. This is not a sum
of separately updated pairs. H defaults to 1; an explicit H=5 is supported.
The frozen generation denominator and frozen candidate KL target remain fixed
through the virtual horizon; training KL is evaluated at that candidate's final
assigned latents. No scratch state is promoted to the live model.

### In-sample outer proxy and control

The probe panel consists ONLY of the current evaluated population rows, with
raw objective rewards and ORIGINAL generation latents. Duplicate bitstrings and
reward ties keep their separate rows. With old generation joint logs cached as
sum of selected-action bit log probabilities:

```text
log_weight_s = sum_bits log q_virtual(x_s | u_s^G) - behavior_joint_log_s
p = softmax(log_weight.double())
S2 = sum_{s,t} p_s p_t max(raw_reward_s, raw_reward_t)
```

The implementation uses the equivalent sorted-reward CDF formula, including
diagonal terms for two independent draws WITH replacement. It uses float64
normalization and does not clip joint weights. It never substitutes per-bit
training ratios or training latents in the outer score. K=2 is fixed in v1.
No incumbent bonus is used: max(incumbent,reward_s,reward_t) would be constant
because all rewards in this panel are already <= incumbent.

`--lookahead-selector nonlinear` maximizes S2 after each virtual update.
`--lookahead-selector linear` instead maximizes the dot product of the FULL
parameter gradient of the SAME normalized S2 at the live policy with the
candidate's actual Adam displacement. Both selectors run the same proposals,
virtual updates and gates; the linear reference is not raw-fitness alignment.
For transparent diagnostics, BOTH scores are computed for BOTH selectors. This
also costs one additional outer-proxy gradient evaluation per nondegenerate
refresh, logged separately from virtual training backward/Adam counts.

This is a biased, adaptively selected, in-sample self-normalized empirical
plug-in proxy. It cannot see unseen rewards or certify true expected best-of-two,
incumbent improvement, latent specialization or basin escape. High ESS is only
an overlap heuristic, not evidence that the estimate is accurate.

### Gates and fallback

Defaults:

- `--lookahead-candidates 8`, `--lookahead-steps 1`, `--lookahead-bestof 2`.
- `--lookahead-ess-ratio 0.5`: require ESS=1/sum(p^2) >= max(2,ratio*N).
- `--lookahead-max-probe-kl 0.1`: conditional live||virtual KL, summed over bits
  then averaged over CURRENT behavior-panel rows. This is not exact joint KL
  under the current rollout law and is not the generation-to-training loss KL.

Reject nonfinite virtual loss/gradients/parameters/probe scores. All candidates
use the same ESS and probe-KL gates, including the baseline. B<2 and equal raw
rewards return pi0 without virtual steps, with explicit reasons. If all
candidates are invalid, return pi0 with all_invalid. If baseline is valid, change
only for a selected score gain greater than 1e-10*max(1,abs(scores)); numerical
ties prefer baseline. If baseline is invalid but another candidate is valid,
selection is allowed but score_gain/proxy_gain stay null: no reliable baseline
improvement is claimed. Nonfinite errors in the REAL update still raise normally.
With B=2 the ESS threshold is 2, so even mild nonuniform weights can reject the
whole pool; the implementation logs this instead of silently relaxing the gate.

### Logging, resource cost and compatibility

`latents.jsonl` keeps existing bank hashes/columns/assignment diagnostics and
adds a nested lookahead record with every candidate assignment, both scores,
ESS, probe KL (sum and per bit), rejection reasons, selected index, baseline
validity, fallback, score gains and actual virtual work. Additive pairing_gain
still refers to the old alignment matrix; a lookahead winner may have NEGATIVE
additive gain because it optimizes a different objective.

Lookahead-only CSV/terminal fields report per-population seconds, virtual Adam
steps, virtual backward attempts, outer-proxy gradient evaluations, actual and
valid candidate counts, refreshes/fallbacks, mean reliable score gain and peak
CUDA allocated bytes. The CUDA peak includes live+scratch tensors; CPU memory
is unavailable/null, not a misleading Python-only tensor memory estimate.
`lookahead_virtual_steps_total` is cumulative and saved in checkpoints. Real
`generator_updates` still counts exactly ppo_epochs per population, including a
partial final population. Text logs mirror terminal CONFIG/TRAIN/DONE at the
same log_every; CSV records every population.

At E=50/R=5/Kc=8/H=1, the upper bound is 80 virtual training backwards/Adam steps
plus 50 real ones, AND up to 10 outer-proxy gradient evaluations in this v1
implementation. Copying, forward scoring and synchronization add further time.
H=5 raises the virtual training bound to 400. Deduplication, tied rewards and
singletons can lower counts. Scratch memory is O(P+optimizer+activations), not
O(Kc*P), because candidates reuse/reset one scratch model sequentially.

Metadata distinguishes proposal theta0 from live->virtual evaluation, full
parameter scope, biased score, H/K settings and resource conventions. New names
include lookahead, nl/lin, H and Kc. Non-lookahead names/behavior, architecture
ID continuous-ar-v1. Permutation
baseline/patch adapters are not modified.

### Commands (not launched by implementation)

From root, begin with ONE seed, QUBO128 type5 instance1, dim16, no floor,
training-reference KL and 50 REAL updates per population:

```powershell
python run.py --policy-arch continuous-ar --optimizer rl-eda --cross-training prior --latent-pairing lookahead --latent-pairing-cost alignment --lookahead-candidates 8 --lookahead-steps 1 --lookahead-bestof 2 --lookahead-ess-ratio 0.5 --lookahead-max-probe-kl 0.1 --lookahead-selector nonlinear --kl-reference training --probability-floor 0 --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --latent-dim 16 --latent-candidates 40 --latent-refresh-every 5 --ppo-epochs 50 --ppo-kl-coef 1 --device cuda:0 --log-every 1 --seed 0
```

Control B changes ONLY `--lookahead-selector linear`. Control A removes all
lookahead-* options and changes pairing to hungarian, keeping alignment cost and
every other setting. Do not mix dim4 controls with dim16 lookahead. Only consider
paired multi-seed research runs after sanity checks; implementation does not
launch a research sweep. Compare nonlinear to LINEAR on the same candidate pool,
not just to projected alignment, before attributing gains to nonlinear response.

Stop/revisit the estimator if ESS gates reject most candidates, score differences
are numerical noise, nonlinear does not beat linear, or gains do not predict
next-population fitness/best-so-far enough to justify compute. Do not loosen
gates until everything passes and treat that as validation.

Validation includes copied-real Adam equivalence (fresh/warm state, H=1/5,
multiple groups, clipping/AMSGrad), untouched live gradients/buffers/RNG,
reference/target lifetime, direct/CDF proxy equality and gradients, ties/extreme
weights, proposal bijections/dedup, baseline/gate/nonfinite fallbacks, paired
selector virtual outputs and a toy ranking reversal. Integration tests run
both selectors and KL references with 50 real updates, partial populations,
mock-counted objective calls, checkpoints and exact CSV/text schemas. CPU CLI
smoke covers both bank modes and selectors; temporary outputs are inspected
then cleaned per AGENTS.md. Research runs are preserved.

# Batch contrastive MI specialization (fixed order only)

`--mi-coef 0.1 --cross-training none --permutation-mode fixed` adds specialization
while training on the exact generation latent. Using the B generation latents
as a finite comparison bank, compute from the frozen population-start policy
`ell[i,j] = log q_old(X[i] | U_gen[j])`, summing all bit log-probabilities first.
Then `b[i] = ell[i,i] - logsumexp(ell[i,:]) + log(B)` and train with weights
`signed_fitness_rank[i] + mi_coef*b[i]`. Fitness is ranked **before** adding MI;
bonus is neither clamped, centered nor divided by its batch standard deviation.
The unchanged unclipped per-bit RL-EDA surrogate uses these detached weights,
the original generation denominator and the existing KL regularizer. Bonus is
scored once and reused for every epoch, including the final loss measurement.

This is a batch contrastive MI bonus, not exact MI of a continuous Gaussian
latent and not a guarantee that every update increases MI. It has `b[i] <= log(B)`
and can be negative; B=1 gives zero. The bank is always the actual population,
independent of `--latent-candidates`. No new oracle calls or rollout RNG draws
are made. The likelihood matrix adds B*B teacher-forced pairs per population,
not per optimizer epoch. MI is disabled at the unchanged default `--mi-coef 0`.
Positive MI currently rejects cross-training and random generation order.

CSV, CONFIG/TRAIN terminal mirrors, metadata and run names distinguish MI runs.
Metrics include `mi_bonus_mean`, `mi_bonus_std`, `mi_bank_size`, and sampled
conditional/mixture entropy per bit. These entropy values are Monte Carlo
estimates from the current population. Rising MI with falling conditional
entropy may represent increasingly deterministic conditional policies; monitor
raw fitness and population uniqueness as well. Old checkpoints missing mi_coef
load with zero and retain parameter shapes.

Pilot from repo root (change only `--mi-coef 0` for the matched baseline):

```powershell
python run.py --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --latent-dim 16 --cross-training none --permutation-mode fixed --mi-coef 0.1 --ppo-epochs 50 --ppo-kl-coef 1 --probability-floor 0 --device cuda:0 --log-every 1 --seed 0
```

# Hybrid permutation + Gaussian pilot

`--permutation-mode independent --cross-training prior --latent-pairing random`
adds an independent uniform permutation to the 16-dimensional Gaussian latent.
Each solution is generated with one permutation and one Gaussian latent. Training
draws fresh uniform permutations for every solution at every Adam epoch, using
a private RNG stream. The Gaussian training bank retains the existing refresh
schedule (`--latent-refresh-every 5`); its RNG and random assignment match the
fixed-order prior control. The generation prior stays uniform-permutation times
standard Gaussian. This first hybrid mode supports prior/random only, without
filtering, alignment or OT.

The unclipped per-bit ratio denominator remains cached at the original generation
permutation and Gaussian latent. `--kl-reference training` caches the frozen
policy at the current *pair* (training permutation, training Gaussian latent)
every epoch; `generation` retains the original generation pair. Outputs and
cached action probabilities are indexed by variable, so changing order does not
mix the ratio or KL references of different bits. Adam still resets once per
population. The default `--permutation-mode fixed` preserves existing behavior
and old continuous checkpoint loading. Hybrid checkpoints keep the same network
weights/schema and record `permutation_mode` in their config and metadata.

Example from the repository root (PowerShell, single line), using the same
old-generation KL reference as original RL-EDA:

```powershell
python run.py --policy-arch continuous-ar --optimizer rl-eda --permutation-mode independent --cross-training prior --latent-pairing random --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --latent-dim 16 --latent-candidates 40 --latent-refresh-every 5 --ppo-epochs 50 --ppo-kl-coef 1.0 --kl-reference generation --probability-floor 0.001 --reward rank --device cuda:0 --log-every 1 --seed 0
```

## Soft Sinkhorn continuous contexts

`--latent-pairing sinkhorn-soft` supports fixed order and `prior` or
`low-pop-likelihood` banks, with costs `logprob` or `alignment`. The hybrid
independent-permutation mode retains its prior/random-only restriction.
`logprob` minimizes mean log probability, retaining the reverse-NLL sign.

Use `--ot-eps 0.1 --ot-max-iters 200 --soft-coupling-chunk-size 1`. Float64
log-space Sinkhorn uses uniform Gamma marginals 1/B; alpha is the row-normalized
plan. Both mass residuals (before/after normalization) must be <= 1e-6; otherwise
the run fails clearly. Logged alpha errors use alpha units, B times Gamma units.
The loss is `sum[i,j,m] alpha[i,m] * (-w[i]*ratio[i,j,m] + beta*pair_KL[i,j,m]) / (B*n)`.
There is no extra bank-size divisor and no KL-to-mixture substitution. Ratio
denominators always use cached generation contexts. `generation` KL broadcasts
the generation distribution; `training` caches frozen distributions for every
selected solution/context pair at refresh. Bank/alpha/reference remain fixed
until the next refresh; live predictions are recomputed every optimizer epoch.

The population-dependent soft context-weighted cross-training surrogate is not
an unbiased importance-sampling estimator. It processes B*B live pairs/epoch,
but calls the objective only for the B generated solutions. Gradient chunks
are backpropagated/released individually, followed by one clip and Adam step.
Chunk size controls bank columns held in memory, not optimizer step count.
Metadata, CSV/text and latent records include solver settings, expected cost,
mass residuals, alpha entropy/effective contexts/max weight, timings and pair
counts. Latent records store Gamma/alpha and selected indices, with no assignment.
Old continuous checkpoints still load using defaults for the new flags.

Hard vs soft examples (repo root; 50 real updates/population):

```powershell
python run.py --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --latent-dim 16 --latent-candidates 40 --cross-training prior --latent-pairing hungarian --latent-pairing-cost alignment --latent-refresh-every 5 --kl-reference training --probability-floor 0 --ppo-epochs 50 --device cuda:0 --log-every 1 --seed 0
python run.py --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --latent-dim 16 --latent-candidates 40 --cross-training prior --latent-pairing sinkhorn-soft --latent-pairing-cost alignment --latent-refresh-every 5 --kl-reference training --probability-floor 0 --ppo-epochs 50 --device cuda:0 --log-every 1 --seed 0 --ot-eps 0.1 --ot-max-iters 200 --soft-coupling-chunk-size 1
```

Continuous hard minimizes cost directly with Hungarian; soft solves entropic OT,
so this comparison includes epsilon's effect as well as soft loss weighting.
One-hot unit tests check correctness, not empirical superiority.

# Joint-ratio objective

`--objective joint-ratio` uses fixed variable order. Each training latent is an
independent Gaussian draw from the generation prior, refreshed every
`--latent-refresh-every` Adam epochs. This branch uses no latent bank, assignment,
MI bonus, or virtual optimizer steps. It reuses the continuous-ar-v1 generator.

The loss is `mean(-R * utility + beta * R * (delta + expm1(-delta)))`. Here
`R = exp(live_train_joint - frozen_gen_joint)` and
`delta = live_train_joint - frozen_train_joint`. Each joint likelihood sums the
logs of the observed bit probabilities. The KL term estimates reverse KL at the
training latent and has zero value and gradient at the frozen snapshot.
`--ppo-kl-coef` sets beta. This estimator uses the unnormalized, unclipped
importance ratio. The final training log reports its mean, maximum, effective
sample size, log range, and the estimated reverse KL on the latest training draws.

Utility is raw fitness minus the mean of all past evaluations, divided by
their population standard deviation with a floor of 1. The first population
uses baseline 0 and scale 1. The history is fixed during all epochs and updated
afterward, including for a final singleton. Checkpoints record these moments and
`objective_id=joint-ratio-reverse-kl-v1`. Joint ratios can grow sharply over
multiple updates on one population. The pilot uses Adam learning rate 0.0001.

Example pilot at 5,000 FE from the repo root:

```powershell
python run.py --objective joint-ratio --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 5000 --batch-size 10 --latent-dim 16 --latent-refresh-every 5 --ppo-epochs 50 --ppo-kl-coef 1 --lr 0.0001 --device cuda:0 --log-every 1 --seed 0
```
