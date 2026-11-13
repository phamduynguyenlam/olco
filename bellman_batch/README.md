# Batch Bellman rank actor-critic

Standalone online binary optimizer: `python -m bellman_batch.run`. All networks
are initialized fresh for each instance/run. This package uses the repository
benchmark and IO infrastructure, but does not import the RL-EDA clone,
main_olco.Config, or the PV-DAG/PPO implementation. `python run.py` is unchanged.

## Commands

Small generated QUBO on CPU:

```powershell
python -m bellman_batch.run --problem qubo --n 8 --epistasis 2 --instance-source generated --instance 0 --seed 0 --budget 51 --actor-hidden 16 --device cpu
```

PUBOi QUBO128, type 5, instance 1, seed 0:

```powershell
python -m bellman_batch.run --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --seed 0 --budget 10000 --batch-size 10 --top-k 16 --actor-hidden 20 --actor-layers 2 --actor-epochs 10 --ppo-clip 0.2 --ppo-kl-coef 1 --rank-coef 0.5 --critic-steps 4 --buffer-size 64 --critic-min-buffer 4 --critic-batch-size 16 --target-tau 0.01 --device cuda:0
```

Use `--cache` to evaluate each distinct vector only once, or `--no-cache`
(default) to evaluate every attempted query. Either way, repeats consume FE.
Use `--rank-coef 0` to ablate within-batch ranks. See `--help` for all flags.
No automatic sweep or GPU training run is launched by installation or tests.

## State and initialization

The first **10 IID uniform binary vectors** are evaluated and charged to the FE
budget. Initialization may include duplicates. Budgets below 10 are rejected;
budget=10 produces an initialization-only run. Set b0 to the initial best and
s0=max(population_std(initial fitness),1), counting all 10 draws, and freeze both.
H=budget-10 is the post-initialization horizon. Before each batch use

    S = [best_bits, distinct_topK_bit_mean, (best-b0)/s0, remaining_FE/H].

H=0 has terminal horizon coordinate 0. Best/top-K vectors use bit values 0/1.
Top-K uses min(K,number_distinct) evaluated vectors, with descending fitness and
a lexicographic tie break. The archive retains every attempted query separately
for duplicate statistics. The benchmark is deterministic; inconsistent repeat
fitness is rejected. Mean_reward always means raw batch mean fitness.

The objective is maximize, including QUBO f(x)=-(2x-1)^T Q (2x-1).
`--instance-source rl-eda` loads the supplied PUBOi instance via make_benchmark;
it never substitutes a generated Gaussian QUBO. Binary NK is also supported;
NK3 is rejected.

## Actor

Each sampled vector gets its own uniform random permutation. For the current
target variable, an independent MLP receives the visible prefix as spins -1/+1
(unknown positions zero), concatenated with S. The default MLP has two tanh
hidden layers of width 20 and one Bernoulli output. All layers are registered
PyTorch modules. There is no DAG, latent graph, learned order, or cross-permutation
training. The same generation orders and teacher-forced prefixes are used for
all actor epochs on a batch.

API: `sample(S, orders, m)` returns [m,d] bits; `action_logits(X,S,orders)`
returns [m,d,2] categorical logits **in generation order**. The bit-zero logit
is zero; the bit-one logit is the learned Bernoulli logit. action_logits uses
vectorized teacher forcing across all variables.

## Batch Bellman update

One Bellman action is a complete batch of m=min(batch_size,remaining_FE) vectors.
The default batch_size is 10. Let b,b_next be the old/new best after evaluating
the whole batch. With no discount, compute

    R = (b_next-b)/s0
    z = R + 1{remaining_next>0} V_target(S_next)
    A_batch = detach(z - V_critic(S)).

The critic is a 2d+2 -> 64 -> 32 -> 1 tanh MLP, with its output masked to exactly
zero for terminal states. Both the target and batch advantage are computed
**before either network is updated**. Targets are detached.

Batch fitness gets average ascending ranks when tied. For m>1,

    u_i = 2*(rank_asc(f_i)-1)/(m-1)-1,
    w_i = detach(A_batch + rank_coef*u_i).

Singleton u=0; all-equal batches also have u=0. These ranks are not computed on
the archive and are not the arbitrary-tie ranks from utils/rewards.py.

The actor is snapshotted before generation and its full old bit distributions
are stored. Each actor epoch minimizes

    -mean_{i,j} min(ratio_ij*w_i, clip(ratio_ij,1-eps,1+eps)*w_i)
    + beta*mean_{i,j} KL(old_bit_distribution || current_bit_distribution).

w, old distributions, orders, and X stay fixed for the default 10 actor epochs.
**This is a conditional per-bit multi-epoch surrogate**, similar in update spirit
to RL-EDA. After the first epoch it is not an exact importance-weighted gradient
of the entire batch action. It must not be described as an unbiased Bellman
policy gradient. No improvement guarantee is asserted.

## Critic replay and EMA

The buffer holds the 64 most recent batch transitions, excluding initialization.
Default warm-up is 4 records (`--critic-min-buffer 4`). Once warm, perform four
critic steps per online batch. Each step draws a uniform sample without
replacement of min(16,buffer_length) transitions, recomputes detached TD targets
under the frozen target critic, and minimizes mean Huber loss (delta=1).
The target stays unchanged during both network updates. After the actor epochs,
apply EMA `target <- (1-target_tau)*target + target_tau*critic`, default tau=.01.
This does not train 50 times on the latest transition alone.

Actor/critic Adam are persistent, with separate LR defaults .001. Optional
gradient clipping defaults to norm 10; `--grad-clip 0` disables clipping.
All optimization steps consume zero FE and never call the oracle.

## Output and checkpoints

Names use experiment_name("bellman-rank-ac",problem_label(...),started_at), with
Asia/Saigon microsecond timestamps. Explicit `--out` is an exact override.
config.json/txt records instance provenance, normalization, and all settings.
metrics.csv records the initialization row (phase=init,step=0) and every online
batch. CONFIG/TRAIN/DONE are mirrored exactly to metrics.txt; TRAIN follows
log-every, including step 0 and the final batch. Rewards in batch_improvement
are normalized best increments; cumulative_improvement is their sum.

The telescoping check is

    sum_online_batches R = (final_best-b0)/s0.

summary.json/txt stores the best evaluated vector and both sides of that check.
Version-1 `format=bellman-rank-ac` checkpoints contain actor/critic/EMA target,
both optimizers, archive/query history, counter/cache, replay buffer, last batch
targets/orders/old probabilities, fixed normalization/horizon and RNG state.
Checkpoints are atomic. A resume CLI is not implemented; load only trusted
torch checkpoints. Historical runs are not modified.

## Validation and limits

```powershell
python -m pytest bellman_batch/tests tests -q
```

Tests check teacher forcing, normalization and sampling for small binary spaces,
tie/singleton ranks, PPO/KL arithmetic, terminal masking, EMA, frozen targets,
bounded replay, initialization/partial-batch FE accounting, cache behavior,
no oracle calls during epochs, logging/checkpoints and reward telescoping.
Large-instance optimization quality and speed versus RL-EDA are not established.
Top-K maintenance currently sorts the distinct archive per state, and actor
sampling is sequential over bits. These are candidates for later profiling.

## Posterior distribution mode (separate entry point)

The baseline command above remains rank/PPO actor-critic. The new posterior mode
does not use ranks, conditional PPO ratios, a scalar critic, or remaining FE as a
Bellman terminal condition:

```powershell
python -m bellman_batch.run_posterior --problem qubo --n 5 --instance-source generated --instance 1 --seed 0 --budget 23 --batch-size 10 --gamma 0.9 --teacher-samples 2 --teacher-every 20 --device cpu
```

PUBOi example (not a claim of tuned hyperparameters or large-scale performance):

```powershell
python -m bellman_batch.run_posterior --problem qubo --n 64 --epistasis 0 --instance-source rl-eda --instance 1 --seed 0 --budget 10000 --batch-size 10 --gamma 0.9 --teacher-samples 2 --teacher-every 20 --uniform-prob 0.1 --proposal-limit 100 --device cuda:0
```

Use `python -m bellman_batch.run_posterior --help` for its independent config.
This initial version supports only binary QUBO, n>=4, budget>=10. Initialization
is ten **distinct** uniform real queries. Gamma stays fixed for each run.

**Inference and tie breaking.** With s=2x-1, features are
`psi(x)=[sqrt(d), sqrt(2)*s_i*s_j for i<j]` and eta~N(0,I).
The Gaussian prior matches the generated Gaussian spin QUBO distribution in
exact arithmetic; for PUBOi it is an algorithm-chosen prior. Inference only
receives d and evaluated (x,y) pairs, never Q or instance coefficients. Float64
incremental conditioning stores orthonormal rows U and mean m, with two-pass
reorthogonalization. Samples are `m+z-U.T@(U@z)`. Dependent observations are
checked with `posterior_atol + posterior_rtol*abs(y)` (defaults .01 and 2e-5)
to accommodate float32 oracle arithmetic. Larger inconsistencies raise an error.
All incumbent choices, true or virtual, maximize fitness then choose the
lexicographically smallest bitstring. The verifier uses the same convention.
This matters for the x versus 1-x symmetry.

**Posterior q versus real querying.** q is a distribution on all bitstrings,
including evaluated solutions. A small learned set encoder takes the whole
distinct archive, mean/max pools pair embeddings, and appends incumbent bits,
incumbent score in archive-scaled units, log archive size, and gamma. Compressing
an archive into this vector is a neural approximation, not sufficient-statistic
Gaussian inference. Actor's configurable state_dim leaves its baseline default
unchanged. Fixed bit orders make log q the exact sum of selected-bit log
probabilities under this autoregressive model. When the archive contains the
entire domain, q is explicitly the tie-broken incumbent delta distribution.

The real-query policy uses student q as a proposal, filters archive and in-batch
duplicates before evaluating, and takes a uniform-unseen branch with probability
uniform_prob. After at most proposal_limit attempts, remaining slots are filled
uniformly from unseen points. This filtered policy is NOT q and is NOT the
uniform continuation mu. Proposals and rejections consume zero real FE; only
accepted distinct oracle queries go through EvaluationCounter, in one call per
batch. Uniform unseen subsets are sampled without enumerating 2^d vectors.

**Virtual backup.** Before each real online batch, train on two student contexts:
the current real archive, and a state on a running virtual trajectory. For the
real-root transition draw one eta from its posterior and score the entire
uniform unseen virtual batch with that same eta. At the start of a trajectory,
draw one posterior function and retain it for every successive virtual batch.
Restart the trajectory from the current real archive with probability 1-gamma,
or after domain exhaustion. Restarting is data selection, not Bellman termination.
Only real observations update the inference posterior; virtual scores never
enter the true archive, counter, or inference observations.

For each context D, materialize K frozen teacher samples from D+ before the one
Adam step. Student receives D in BOTH terms of

    -(1-gamma)*log q_student(incumbent(D)|D)
    - gamma/K * sum_j log q_student(z_j|D), z_j ~ q_teacher(.|D+).

The implementation averages the losses of the real-root and trajectory contexts.
Constants in forward KL(M||q) are omitted. Full-domain successor samples are
exact incumbent deltas. Teacher is hard-copied from student every 20 optimizer
steps by default, never differentiated. Gamma is not set to zero on the last
real FE batch. Only domain exhaustion is a distributional boundary. The true
loop terminates with reason=budget_exhausted or domain_exhausted; a final batch
may be smaller than ten.

Outputs use `bellman-posterior_...` automatic names. CONFIG identifies real and
virtual branches; per-batch CSV/TXT include filtered proposals, fallback fills,
virtual batch count, posterior rank, anchor/teacher joint NLL, gamma and teacher
copies. Checkpoints store student, teacher, optimizer, real archive, posterior
U/mean, virtual trajectory and its fixed eta, counters and RNG. A resume CLI is
not implemented. Baseline and posterior checkpoint formats are distinct.

**Exact finite-prior verification:**

```powershell
python -m bellman_batch.verify_posterior --gammas 0 0.5 0.9 0.99 1
```

The independent verifier uses three finite-prior, three-bit QUBO functions that
agree on the initial observation but have three different tie-broken optima.
p_D is aggregated directly from the filtered function posterior. q_gamma is
computed by Bellman recursion over full archives with the deterministic
lexicographic-next-unseen query rule, independently checked against forward
geometric stopping along each function's query trajectory. This is a disclosed
verifier query rule, distinct from the uniform batch continuation of the neural
trainer. It checks TV <= 1-E[gamma^T_star]. Results for gamma=0,.5,.9,.99,1:
TV=1,.5,.14235,.01537035,0; bounds=1,.69375,.18235,.01937035,0.

Tests also verify Gaussian sample consistency, complement dependence, terminal
delta/tie rules, joint likelihood normalization, frozen teacher target loss,
fixed-function virtual trajectories, bounded fallback, distinct true queries,
zero virtual FE, and nonterminal gamma at real budget exhaustion. A Gaussian
CLI CPU smoke with n=5,budget=23 verifies initialization, partial batch, and logs.
Tabular checks validate the finite-prior Bellman target; neural results at fixed
gamma remain empirical approximations and have no search-performance guarantee.

The posterior basis costs O(r*p) storage for p=1+d(d-1)/2 and rank r; observation
updates/projections can be expensive at large d. The basis, model and virtual
simulation are not constant-cost substitutes for RL-EDA. No large-run timing or
optimization quality claim is made. Fit/check tolerances acknowledge oracle
roundoff; posterior samples reproduce observations within that tolerance.
