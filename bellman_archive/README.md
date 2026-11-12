# Empirical Batch-Source Bellman Distribution Learning (v2)

Independent online binary optimizer: `python -m bellman_archive.run`.
This version implements the revised empirical-batch source specification.
There is no archive exclusion, trie, global partition function, importance
correction, PPO, latent graph/order, value head, pretraining, or extra KL loss.

```powershell
python -m bellman_archive.run --problem qubo --n 8 --instance-source generated --instance 0 --seed 0 --budget 51 --batch-size 10 --teacher-samples 10 --hidden 16 --scale 10 --tau 1 --gamma 0.5 --device cpu
```

For the PUBOi comparison instance (scale/tau are starting settings, not tuned):

```powershell
python -m bellman_archive.run --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --seed 0 --budget 10000 --batch-size 10 --teacher-samples 10 --hidden 32 --scale 100 --tau 1 --gamma 0.5 --lr 0.001 --device cuda:0
```

Use `--gamma 0` for the reward-only ablation. There is exactly **one optimizer
step per round**, including a singleton final batch. `--updates` is retained
only as a compatibility option accepting 1; previous commands with 4 or 50 are
rejected explicitly. `--epsilon` was removed: actions now come directly from p.
Scale s and temperature tau stay fixed for the entire run. NK3 is rejected.

## State and empirical source

S_t consists of the distinct evaluated (x,f(x)) archive and normalized batch
time t/T, where T=ceil(budget/batch_size). The archive starts empty. DeepSets
mean/max pooling makes the encoder invariant to pair order. A fixed-order GRU
models the normalized autoregressive p over **all** binary vectors, including
archive points. Bounded finite bit logits ensure full support; log probabilities
are sums of conditional bit log probabilities. No enumeration is needed.

For the evaluated draws a_i, keep multiplicities and compute

    w_i = softmax_i(f(a_i)/(s*tau))
    rho_hat_t = sum_i w_i delta_{a_i}

The implementation subtracts the largest batch reward before division for
numerical stability, which leaves softmax unchanged. Scores are not clipped.
Weights are detached. This target depends on the realized batch, including
its sampling distribution and duplicate counts. It is not a corrected SNIS
estimate of the uniform-reference Gibbs distribution over the full domain.

## One round (pseudocode)

1. With parameters unchanged, draw m=min(batch_size,remaining_FE) IID actions
   with replacement from p_theta(.|S_t), under no_grad.
2. Pass all draws to EvaluationCounter(cache=True). Evaluate new vectors once;
   reuse cached rewards for repeats within this batch and earlier batches.
3. Compute detached batch weights, then append new distinct pairs to form S_{t+1}.
4. If another round remains and gamma>0, draw k=teacher_samples from
   p_theta(.|S_{t+1}) under no_grad. Do not call the objective. Otherwise gamma_t=0.
5. Evaluate BOTH likelihood terms at the parent context S_t:

       L = -(1-gamma_t) sum_i w_i log p_theta(a_i|S_t)
           - gamma_t/k sum_j log p_theta(teacher_j|S_t)

6. Take exactly one Adam step; keep teacher draws and weights detached.

Actions and teachers are fully generated before the optimizer changes theta,
so this is equivalent to freezing theta_bar for target generation without
copying the model. Teacher samples may be archive points. When m=1, w=1; the
step is self-imitation without comparative reward information, but is still
performed as specified. When the archive covers the domain, sampling continues
with cached rewards until the attempted-query budget is consumed.

## Outputs and accounting

FE counts attempted draws, including repeats. Actual objective_evaluations counts
new evaluated vectors. Teacher sampling and training cost zero FE. CSV records
every round; metrics.txt exactly mirrors CONFIG/TRAIN/DONE terminal lines at
log-every. Log fields include teacher count, source/teacher loss, weight
entropy/ESS and generator_updates. Excluded-mass/epsilon metrics were removed.
Run naming remains bellman-archive with the shared naming helper.

Version-2 checkpoints use format=bellman-archive and store model/optimizer,
config, distinct archive, counter/cache, t, best solution, RNG and frozen targets.
parent_size identifies the parent in the append-only archive. Historical v1
runs/checkpoints are preserved and are not relabeled. A resume CLI is not
implemented. Load only trusted torch checkpoints.

## Limits

This is an empirical Bellman mixture backup, **not** an exact full-space Gibbs
backup or a proven policy optimality condition. There is no guaranteed gain in
best-so-far. Repeated sampling may consume many attempted FE while reusing
rewards. Exact archive exclusion and its normalization cost are gone, but the
learned archive encoder still processes the archive and GRU likelihoods still
run sequentially over bits; wall-clock parity with RL-EDA is not established.
Float64 network arithmetic remains unchanged. Transition history grows with
run length.

Validation: `python -m pytest bellman_archive/tests tests`.
