# Replay CT-NLL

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

Use `--profile-updates` on a short replay run to log accumulated wall and CUDA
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
