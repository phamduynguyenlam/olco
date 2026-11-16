# Continuous latent AR pilot

Entry point: `python run.py --policy-arch continuous-ar --optimizer rl-eda`.
The RL-EDA baseline is retained as an independent experimental control; this
pilot does not change its code. Existing DAG PPO/REINFORCE paths and checkpoint
IDs keep their semantics. Continuous checkpoints use `continuous-ar-v1` and
round-trip through `utils.checkpoints.load_checkpoint`; training does not resume
checkpoints and structural diagnostics do not apply to this pilot.

## Policy and probability convention

Binary variables follow fixed natural order. Draw one `u ~ N(0,I_d)` per
solution and use it for every bit. The bit logit is
`b_theta,j(x_<j) + W_j dot u`. The shared masked MLP and target embeddings are
reused from `SparseConditionalNetwork`; the strict lower-triangular prefix mask
blocks the current bit and all future bits. `W` is trainable, initialized with
Gaussian standard deviation .01. Default latent dimension is 4.

Sampling, teacher-forced scoring and training all use the same categorical
softmax representation of a Bernoulli distribution. There is no probability
floor. `sample(U)` returns binary solutions; `action_logits(X,U)` returns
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
Both denominator and KL reference remain cached GENERATION quantities in all
epochs. The live numerator and KL comparison use the assigned TRAINING latent.
No PPO clipping, posterior MH, graph update or OT solver is used.

`--ppo-epochs` specifies full-batch Adam steps per population; pilot commands
set it to 50. `--ppo-kl-coef` specifies beta. Adam is reset once at population
start; moments persist across all steps within that population. PPO minibatch
size is unused. Mean reduction is required, and the ordinary `--grad-clip`
still applies. Existing DAG PPO keeps its previous clipping and minibatching.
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
suite also covers historical DAG checkpoint reconstruction and PPO behavior.

CPU smoke through `python run.py` uses n=6, budget=31, batch_size=10, M=40 and
50 epochs for all three modes, including a final singleton: each consumes 31
evaluations and performs 200 generator updates. It verifies checkpoint strict
round-trip, terminal/text mirrors, log interval and all 40 shared bank hashes.
Smoke artifacts are inspected and then removed under AGENTS.md.
