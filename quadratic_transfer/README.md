# Quadratic-Aware Conditional Transfer (QACT)

QACT is an online black-box optimizer for binary QUBO. It extends
`--algorithm sequential-ct-nll` (`conditional_transfer/`). Its second
training phase adds two terms: a KL anchor to the post-PPO policy, and a
structural penalty. The penalty pushes the learned joint log-ratio toward a
pseudo-Boolean function of degree at most two.

QACT reuses the existing autoregressive backbone, which has one independent
MLP per variable. It also reuses the pairwise and threshold classifiers, the
teacher panels, the PPO update, the QUBO evaluator and the shared population
runner. Only the second training phase, the cube bank and the configuration
are new.

```
python -m quadratic_transfer            # QUBO128 type 5, instance 1, seed 0, 10,000 FE
```

## 1. Formulation

`q_theta(x) = prod_j q_theta(x_j | x_<j)` is the live autoregressive policy
over `x in {0,1}^n`. The latent dimension is 0, and solutions are generated
in a fixed natural order. In each round:

* `q_b` is the frozen behavior policy that samples the population.
* `q_s` is the frozen policy after PPO. It is the teacher proposal, the
  KL reference and the base distribution for the cube bank.

Define the joint log-ratio

```
g_theta(x) = log q_theta(x) - log q_s(x)
```

using the normalized joint log-probabilities of complete solutions. They are
not divided by `n`, and they are not replaced by per-action probabilities.

**Cube.** Take a base solution `x` and three distinct variables `(i,j,k)`.
Vertex `s in {0,1}^3` is `x XOR s`, with the bits of `s` placed at
`(i,j,k)`. The vertex order is fixed:

```
000, 100, 010, 001, 110, 101, 011, 111
c  = [-1, +1, +1, +1, -1, -1, -1, +1]      (c_s = (-1)^(3-|s|))
```

**Third-order mixed difference.**

```
D_{ijk} g(x) = sum_s c_s * g(x XOR s)
```

When the other variables are held fixed, `D` equals
`(b_i)(b_j)(b_k) * a_{ijk}`, with `b = +/-1`. Here `a_{ijk}` is the cubic
coefficient of `g` restricted to the selected bits, in its multilinear
expansion. So `D` is zero for every constant, linear or quadratic
pseudo-Boolean function. It is nonzero whenever `g` has an interaction term of
order three or higher that contains all three of `i`, `j` and `k`.

**Structural loss.** Average over the `C` cubes sampled in one update:

```
L_Q = (1/C) * sum_c (D_c g_theta)^2
```

This loss is not normalized by `n`. The arithmetic runs in float64, while the
model keeps its original dtype. The terms `log q_s` are cached once per round
under `torch.no_grad()`. Gradients flow only through the live likelihoods.

## 2. Why a third-order prior, and what it does not claim

Consider exponential fitness tilting with a quadratic objective
`f(x) = x^T Q x + h^T x + const`:

```
p*(x) ∝ q_s(x) * exp(beta * f(x))   =>   log p*(x) - log q_s(x) = beta * f(x) - log Z
```

For this target, the ideal log-ratio is exactly quadratic, so `D` is zero on
every cube. **This statement holds only for exponential tilting.**

The conditional-transfer objective that QACT actually trains has a different
target. That target is the post-PPO panel weighted by an improvement
indicator (`1[f(x) >= f(anchor) + tau]`, the empirical teacher) or by
`exp(beta * sigma(classifier logit))` (the classifier teacher), then averaged
over anchors. The log-ratio of that target is generally **not** quadratic:
indicators and sigmoids of a quadratic are not quadratic. The live
autoregressive family also cannot represent every quadratic log-ratio. For
the existing objective, `L_Q` is therefore only an **inductive bias**, the
assumption that the improvement direction follows the pairwise structure of
QUBO. The CT variational objective does not imply `L_Q`, and minimizing
`L_Q` does not make the NLL phase more exact.

The regularizer never reads `Q`, the graph edges, the interaction coefficients
or any other hidden objective information. It also never evaluates cube
vertices with the oracle (`quadratic_extra_oracle_evaluations` is always 0).

## 3. Training objective

Phase I is unchanged: `ppo_epochs` steps of the existing fresh per-variable
PPO update, plus `ppo_kl_coef` times the KL to `q_b` on the fresh prefixes.

Phase II runs `nll_epochs` Adam steps, starting from the post-PPO weights:

```
L_total = replay_coef * L_NLL  +  ppo_kl_coef * L_KL  +  lambda_Q * L_Q
```

* `L_NLL` is the existing sampled-endpoint NLL divided by `n`. Each step
  resamples `transfer_samples` endpoints per valid anchor from the fixed
  teacher panel.
* `L_KL` is the mean conditional forward `KL(q_s || q_theta)`, averaged over
  variables and prefixes. The prefixes are a fixed batch of
  `sequential_kl_samples` solutions drawn from `q_s` once per round. This term
  is **new**: the original `sequential-ct-nll` has no Phase-II KL. Set
  `--sequential-kl-samples 0` to disable it.
* `L_Q` is the structural loss. Each structural step uses
  `quadratic_cubes_per_step` cubes, drawn without replacement from the round
  bank.

Adam is reset once per population, and both phases share it, as in the
sequential method. The joint gradient norm is clipped to `grad_clip` once per
step, over the sum of all three terms.

## 4. Pseudocode

```
for each round t until the FE budget is spent:
    q_b <- freeze(q_theta)
    X <- sample 10 solutions from q_b; y <- f(X)              # the only FE
    A <- signed ranks of y in [-1, +1]
    reset Adam
    if teacher == classifier: fit the classifier on past rounds only
    Phase I: ppo_epochs x [PPO(q_theta; q_b, X, A) + ppo_kl_coef * KL(q_b||q_theta on X)]
    q_s <- freeze(q_theta)                                    # post-PPO reference
    if the classifier is not ready, or the panel has no valid anchors:
        skip Phase II, the bank and L_Q
    else:
        P <- existing teacher panel from q_s (empirical or classifier)
        R <- sequential_kl_samples prefixes from q_s                    (stream 60)
        if lambda_Q > 0:
            bases: Bernoulli(uniform_mix) chooses uniform (stream 62)
                   or q_s (stream 63); the mask is stream 61
            triples: uniform 3-subsets (stream 64)
            V[C,8,n] <- base XOR scatter(flip patterns)
            cache log q_s(V) under no_grad
        for e in 1..nll_epochs:
            endpoints <- sample from P (stream 33, unchanged)
            loss <- replay_coef*NLL + ppo_kl_coef*KL(q_s||q_theta on R)
            if lambda_Q > 0 and (e-1) % quadratic_every == 0:
                S <- random subset of the bank (stream 65)
                loss += lambda_Q * mean_S (D g_theta)^2       # backward in likelihood chunks
            clip the joint gradient norm; Adam step
    record (X, y) in classifier/known-fitness history         # after both phases
    log metrics, FE, timing and best-so-far
```

Every stream is seeded from `(seed, population index, stream id)`. QACT
streams 60–65 do not overlap with the existing streams 24–49. Turning the
structural term on or off therefore leaves the teacher panel, the endpoint
draws and the KL prefixes unchanged.

## 5. Configuration

All `run.py` flags are accepted except `--algorithm`, which is fixed to the
sequential lifecycle. QACT validates `problem=qubo`, `latent_dim=0` and
`n >= 3`.

| Flag | Default | Meaning |
|---|---|---|
| `--quadratic-coef` | 0.01 | `lambda_Q`. 0 disables the bank, its likelihoods and its RNG streams |
| `--quadratic-bank-size` | 16 | cubes per round bank, shape `[16, 8, n]` |
| `--quadratic-cubes-per-step` | 4 | cubes per structural update (no more than the bank size) |
| `--quadratic-uniform-mix` | 0.2 | probability that a cube base is uniform rather than drawn from `q_s` |
| `--quadratic-every` | 1 | structural update every k NLL epochs |
| `--nll-epochs` | 50 | Phase II Adam steps (the original uses `ppo_epochs`) |
| `--sequential-kl-samples` | 10 | fixed `q_s` prefixes for `L_KL`; 0 disables it |
| `--teacher-audit` | off | the audit spends extra oracle calls, so it stays off for FE-matched runs |

The other defaults follow the benchmark protocol and the resolved
sequential-ct-nll defaults:

| Setting | Value |
|---|---|
| problem, n, QUBO type, instance | QUBO 128, type 5 (RL-EDA PUBOI), instance 1 |
| budget, population | 10,000 FE, 10 |
| hidden, layers, latent dimension | 20, 1, 0 |
| PPO epochs, learning rate, clip | 50, 0.001, 0.2 |
| KL, entropy, gradient-norm cap, uniform mix | 1.0, 0, 10, 0.01 |
| teacher | `classifier` (pairwise, exponential score, beta 10) or `empirical` |
| teacher candidates, samples per anchor | 128, 2 |
| classifier | hidden 128, 50 steps, batch 128, lr 0.001, warmup 200 FE, warmup-range margin |

With `quadratic_every > 1`, the average structural weight per NLL epoch
becomes `lambda_Q / quadratic_every`. Each run logs this value in CONFIG as
`structural_schedule`, and each round logs `quadratic_active_steps`.

## 6. Logged diagnostics

QACT keeps the CONFIG, TRAIN and DONE lines in `metrics.txt`, the full
`metrics.csv`, and all teacher ESS, entropy and classifier columns. It adds:

* `quadratic_loss`, `quadratic_loss_weighted`, `quadratic_mixed_diff_{rms,abs_max,mean_abs}`:
  `D g_theta` after Phase II, measured on the **full fixed bank**. All of
  these are exactly 0 before Phase II, because `q_theta = q_s` at that point.
* `quadratic_logq_mixed_diff_{before,after}_{rms,abs_max,mean_abs}`: `D log q_theta`
  on the same fixed bank before and after Phase II. Because the bank is the
  same, the two values can be compared directly.
* `quadratic_bank_size`, `quadratic_bank_uniform_count`, `quadratic_cubes_per_step`,
  `quadratic_active_steps`, `quadratic_extra_likelihood_evaluations`,
  `quadratic_extra_oracle_evaluations` (always 0).
* `quadratic_reference_seconds` and `quadratic_training_seconds`. Like every
  `*_seconds` column in this repository, these are written only with `--debug`.
* `sequential_ppo_updates`, `sequential_nll_updates`, `sequential_nll_kl_after`,
  `transfer_nll_after`, `generator_updates`, `population_unique_fraction`,
  `best`, and `best_by_fe` at 1k, 2k, 5k and 10k FE in `summary.json`.

Runs are named automatically, for example
`runs/qact-classifier-q0.01-<cfg6>_qubo128-t5-puboi-i1-s0_<Asia/Saigon time>`.

## 7. Complexity and FE accounting

FE is unchanged: one FE per sampled population member, and no other oracle
calls. The structural term costs **likelihood evaluations**, measured in
complete-solution forward passes. Let `C = bank size` and
`c = cubes per step`. Per round with valid anchors:

| Item | Likelihood evaluations |
|---|---|
| bank bases from `q_s` (ancestral sampling, about `(1-mix)C` solutions) | n sequential steps |
| cached `log q_s` on the vertices | `8C` (no grad) |
| fixed-bank diagnostics (`log q` before and after, `g` after) | `3 * 8C` (no grad) |
| structural training | `8c` forward+backward per active step |

With the defaults, this is `50*4*8 + 4*16*8 = 2112` evaluations per active
round. The NLL term uses up to 20 endpoints per step, and the KL term uses 10
prefixes. The training cost of the structural term is
therefore about 32 extra forward+backward passes per NLL step. One CUDA smoke
round at n=128 (with `--debug`) measured 0.06 s for the bank and 0.10 s for
structural training per active round. A complete active round took about
0.77 s, against about 0.24 s for a warmup round that runs PPO only. These
timings depend on the hardware.

Cubes are trained in chunks of `likelihood_chunk_size // 8` cubes, each with
its own backward pass, so peak memory follows the existing chunk-size setting.

When comparing methods, report that QACT uses up to `ppo_epochs + nll_epochs`
Adam steps per round and that its Phase II has extra likelihood evaluations.
Use matched seeds 0–4, instances 1–5, and FE checkpoints at 1k, 2k, 5k and
10k.

## 8. Reproducing sequential-ct-nll (`lambda_Q = 0`)

With `lambda_Q = 0`, QACT builds no bank, runs no structural likelihoods and
consumes no structural RNG. Two more settings make it identical to the
original:

* turn off the new Phase-II KL with `--sequential-kl-samples 0`
* match the number of NLL steps: `--nll-epochs` must equal `--ppo-epochs`
  (50 by default)

```
python -m quadratic_transfer --quadratic-coef 0 --sequential-kl-samples 0 --nll-epochs 50
python run.py --algorithm sequential-ct-nll --no-teacher-audit
```

These two commands produce bit-identical weights, populations and losses for
the same seed. `tests/test_quadratic_transfer.py` checks this for both
teachers.

## 9. Ablation commands

Each pair below starts from the same backbone initialization (same seed) and
the same teacher. Instance 1 comes first; then extend to instances 1–5 with
seeds 0–4.

```powershell
# A0  original sequential-ct-nll (no Phase-II KL, NLL steps = ppo_epochs)
python run.py --algorithm sequential-ct-nll --no-teacher-audit --instance 1 --seed 0
# A1  QACT, lambda_Q = 0 (NLL + post-PPO KL): the control for the structural term
python -m quadratic_transfer --quadratic-coef 0 --instance 1 --seed 0
# A2  QACT, lambda_Q = 0.01 (default)
python -m quadratic_transfer --instance 1 --seed 0
# Teacher variant: add --sequential-teacher empirical to A0/A1/A2
# Strength or schedule: --quadratic-coef 0.001 | 0.1 ; --quadratic-every 5

# Sweep: instances 1-5 x seeds 0-4, with automatic run names
foreach ($i in 1..5) { foreach ($s in 0..4) {
  python -m quadratic_transfer --quadratic-coef 0    --instance $i --seed $s
  python -m quadratic_transfer --quadratic-coef 0.01 --instance $i --seed $s
} }
```

Resume an interrupted run into a new directory. The checkpoint supplies the
settings; only runtime flags may be passed:

```
python -m quadratic_transfer --resume runs/<qact-run>/checkpoint.pt
```

## 10. Files

| File | Role |
|---|---|
| `config.py` | `QACTConfig` (subclass of `main_olco.Config`), validation, CLI parser |
| `structure.py` | cube vertices (scatter + XOR), mixed difference, `CubeBank` |
| `trainer.py` | Phase II: NLL + prefix KL + chunked structural backward |
| `strategy.py` | `QuadraticConditionalOLCO`: overrides only the sequential round |
| `runner.py` | shared OLCO runner with QACT columns, metadata and run names |
| `checkpoints.py`, `cli.py`, `__main__.py` | resume and the `python -m quadratic_transfer` entry point |
