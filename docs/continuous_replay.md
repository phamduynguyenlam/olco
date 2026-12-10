# Replay CT-NLL

`--algorithm sequential-ct-nll` performs two ordered phases per evaluated
population. First it takes `ppo_epochs` fresh PPO+KL steps under a frozen
generation behavior snapshot. It then snapshots the updated policy `q_new`,
samples one candidate panel from `q_new`, and takes
`--sequential-nll-epochs` NLL steps starting from the post-PPO weights (default:
20, independently of `--ppo-epochs`). During this second phase, a separate batch
of `--sequential-kl-samples` solutions (default 10) is drawn once from `q_new`;
its prefixes and categorical probabilities are frozen for the whole NLL phase.
Each step minimizes endpoint NLL plus `--ppo-kl-coef` times the mean
per-variable, per-solution
`KL(q_new(.|prefix) || q_theta(.|prefix))`. This regularization batch does not
evaluate fitness. Both phases share the same Adam state within the population.
Total updates are up to `ppo_epochs + sequential_nll_epochs`, so runtime and
update count differ from the simultaneous mode. In classifier mode, a
classifier trained only on previous rounds scores the panel using the existing
exponential weighting and fresh anchors. Its default exponential score power
is 5 (override with `--teacher-score-power`). In empirical mode, only panel
draws whose fitness is already
known in history can receive nonzero weight, with exact condition
`f(candidate)>f(anchor)+tau_r`. Unknown draws are discarded, so this mode can
skip NLL when the policy mostly generates novel solutions. Neither panel nor
fresh anchor fitness is added to classifier history until both phases finish;
only the fresh batch costs FE.

With `--latent-dim d > 0`, sequential-ct-nll uses the latent-conditioned
policy `q(x) = E_{z~N(0,I)} q(x|z)` in both phases. PPO trains each fresh
solution at its generation latent, as before, unless `--cross-training prior`
is set: then PPO trains at fresh Gaussian latents redrawn every
`--latent-refresh-every` epochs, while ratios and KL keep the frozen
generation-latent probabilities, exactly as in replay-ct-nll. Each panel candidate is drawn
from the post-PPO policy at its own fresh Gaussian latent. Prior and proposal
are both the post-PPO marginal, so the self-normalized weights depend only on
the score and no marginal density is needed. The NLL-phase KL samples prefixes
at fresh latents and compares `q_new(.|z)` with `q_theta(.|z)` at the same `z`.
`--sequential-latent` chooses the latent under which an endpoint is scored:
- `anchor` (default) trains `-log q_theta(x'|z_a)` for endpoints drawn for
  anchor `a`, so the anchor's generation latent learns the anchor-conditional
  teacher `T(.|x_a)`;
- `panel` trains `-log q_theta(x'|z')` at the latent that generated `x'`,
  i.e. distillation of the joint `(z, x')` teacher;
- `training` (requires `--cross-training prior`) uses anchor `a`'s final PPO
  cross-training latent, so both phases condition on the same training latent;
- `fresh` gives the endpoints of anchor `a` a new shared Gaussian latent,
  independent of the generation and PPO latents and redrawn every
  `--latent-refresh-every` NLL steps (works with or without cross-training).

Example: cross-latent PPO with NLL at independent latents:
`--latent-dim 16 --cross-training prior --sequential-latent fresh`.
Latent random streams are only drawn when `d > 0`, so unconditional runs keep
their trajectories. Tempering (`tau < 1`) needs the marginal density and
therefore requires `--latent-dim 0`.

`--teacher-prior-temperature tau` (sequential only, `0 < tau <= 1`, default 1)
tempers the teacher target to `p_a ∝ (q_new(x) * s_a(x))^tau`. This is the
closed-form solution of `min_q KL(q || q_new) - E_q[log s_a] - alpha * H(q)`
with `tau = 1/(1+alpha)`, so each round's improvement step carries an explicit
entropy bonus. Without it, the per-round tilt `q_new * s_a` compounds across
rounds and drives the policy to a deterministic mode. The panel is still drawn
from `q_new`, so the self-normalized importance weight per anchor is
`s_a(x)^tau * q_new(x)^(tau-1)`. In classifier mode `log s_a` is the existing
score transform (`beta * probability` by default). In empirical mode the
indicator is unchanged by the power, so only the `q_new^(tau-1)` factor
reweights the eligible known draws. This factor raises the mass of rare panel
members relative to repeated draws of the mode. The weights need one extra
joint likelihood per panel candidate and no FE. `tau=1` runs the original
code path and leaves `to_dict`, run tags and checkpoints unchanged. Every
teacher row logs `teacher_target_kl = sum_m w_m log(M w_m)`, the panel
estimate of `KL(p_a || q_new)`, next to `teacher_weight_ess`. Try
`tau` in {0.95, 0.9}, and watch ESS and `teacher_max_weight` at lower values.

`--margin-mode positive` uses the current warmup-range schedule. `zero` uses
tau=0. `negative-after-fe` uses the positive schedule up to 2,000 solver FE,
then its exact negative at each round boundary. The switch FE is configurable
with `--margin-negative-start-fe`. These three modes apply to classifier
labels, classifier teacher scoring, replay eligibility and the sequential
empirical indicator. The margin is frozen for the PPO and NLL phases of each
round and logged as `transfer_classifier_tau` or `transfer_margin`.

`--algorithm classifier-ct-nll` combines evaluated fresh PPO with sampled
classifier teacher NLL. At each population, the frozen behavior policy
generates and evaluates the fresh batch; the classifier is fitted only on
previously evaluated solutions. With the default behavior prior and proposal,
the frozen candidate panel has per-anchor weights
`softmax_m(teacher_score_power * classifier_probability[i,m])`. The default
score transform is exponential, beta is 10 and probability smoothing is zero.
Every Adam update resamples two endpoints per anchor from that fixed panel.
The total loss is fresh per-bit PPO plus coefficient 1 times endpoint joint
NLL divided by the problem dimension, plus coefficient 1 times the exact
behavior-to-live categorical KL on fresh prefixes, averaged over variables.
The KL appears once. Fresh PPO continues during classifier warmup. The
classifier only sees the current evaluated batch after the actor update.
No classifier credibility cutoff is applied to the exponential target.

At the start of a round, freeze the behavior policy and evaluate its fresh
population. Draw a fixed set of replay endpoints from previously evaluated
elites. The teacher conditions an elite prior on strict raw-fitness
improvement over each fresh anchor. The default prior is signed rank with
average ranks for ties and temperature 0.5. Hamming inverse-density and
retained-mass margin options remain available.

Each Adam step combines fresh per-variable PPO, behavior-to-live prefix KL
and replay endpoint NLL. Replay NLL and KL are averaged over variables.
Clipping is enabled at 0.2 by default. PPO actor, replay NLL and KL have
independent coefficients, and the entropy coefficient defaults to zero.

The default preset uses population 10, 50 Adam steps per population, learning
rate 0.001, categorical uniform mix 0.01, hidden 20, one layer and no latent.
The archive retains a pool of 512 unique encodings with a top-128 elite view.
Each eligible anchor draws two endpoints once per round. The current
population is inserted into the archive after updates. Repeated evaluations
continue to follow the selected benchmark's oracle semantics.

Use `--latent-dim 16 --cross-training prior --latent-refresh-every 5` for
cross-latent training. Generation always draws from the original Gaussian.
Fresh PPO and replay endpoints share each anchor's new training latent,
refreshed every five Adam steps. The ratio denominator and KL reference
remain the frozen probabilities at the generation latent. Replay endpoint
indices remain fixed through the population. The independent training RNG
is derived from the run seed and population index.

`--replay-latent-sampling uniform-batch` draws a latent index uniformly
with replacement for every replay endpoint at every Adam step. The pool is
the full current training batch, including anchors without eligible replay.
With cross-training disabled, this is the generation-latent batch. With prior
cross-training enabled, this is the refreshed Gaussian training batch.

Use `--debug` on a short replay run to log accumulated wall and CUDA
milliseconds over the Adam steps in each population. Fresh timing includes
the fresh forward and actor/KL/entropy calculation. Replay timing measures the
replay forward and NLL calculation. Backward, gradient clipping and Adam are
measured separately. The FP64 norm, norm finite check and scaling timings are
subcomponents of clipping. CUDA events resolve once after the update loop.
Final post-update diagnostics are excluded from these stage totals.

GPU utilization and SM/memory clocks are polled through nvidia-smi about every
0.5 seconds. These readings describe the whole GPU, including concurrent runs.
Telemetry can be unavailable on a device or absent in a very short update.
Profiling adds event and polling overhead. It keeps the loss and gradient
norm calculation intact and is disabled by default.

Without `--debug`, the runtime records overall `elapsed` only. Component
timers, timing-only CUDA synchronizations, CUDA profiling events and GPU
telemetry polling run only in debug mode. The former `--profile-updates`
CLI option is replaced by `--debug`; existing checkpoints migrate the setting
when loaded.


Replay now defaults to the same positive warmup-range margin as classifier
teachers: k decreases from 0.05 to 0.01, tau=max(1e-8,k*R0). Only prior-round
observations determine R0 and progress; the range is frozen after the first
200 evaluations. Equality at fitness=anchor+tau remains ineligible. The old
fixed and retained-mass schedules are explicit ablations, with a positive
floor by default. New checkpoints save margin scale and replay warmup extrema.
