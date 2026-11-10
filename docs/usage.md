# DAG-residual experiments and correctness conventions

See [README.md](../README.md) for installation, model equations, and six runnable
training/sweep examples. [cli.md](cli.md) lists every training CLI flag.

## Dependency map

`main_olco.py` validates configuration and dispatches training or frozen diagnostics.
`eda_strategies/FactoryStrategyEA.py` constructs `OLCO`, whose `sample_solutions()`
and `updateDistribution()` own behavior contexts, the generator, graph prior, rewards,
and optimizers. `environment/runner.py` evaluates populations and manages FE,
logging, diagnostics, and checkpoints. Benchmark objectives/loaders live in
`environment/qubo.py`, `environment/nk.py`, and `environment/loaders.py`.
Policy networks live in `utils/olco_utils.py`, structures in
`utils/structure_utils.py`, and estimators, rewards, diagnostics, and logging in
separate `utils/` modules. Old root imports and `python run.py` remain compatibility
facades for existing scripts and trusted DAG-residual checkpoints.

Benchmarks only expose dimension/alphabet and objective evaluation to training.
No policy or structural sampler receives benchmark Q matrices or neighborhoods.
Benchmark behavior, `instances/`, and fixtures are preserved; `benchmarks/` re-exports the relocated classes so historical checkpoints still load.

## Sampling, context, and probability

The latent representation is `(sigma, G)`, with permutation `[B,n]` and bool
adjacency `[B,n,n]`. `G[b,i,j]` means `i -> j`. Eligibility is `rank(i)<rank(j)`,
so every graph is acyclic and has no diagonal. Each candidate has its own
permutation and Bernoulli graph draw. Learned logits are indexed by directed
variable pairs, so learned probabilities can be asymmetric. Diagonal logits
are never scored and have zero gradient. A fixed prior also permits p=0/1.

Structural `log_prob` includes `-log(n!)` for uniform random permutations and
the graph Bernoulli terms **only for eligible edges**. For fixed natural order,
the permutation mass is one. Different permutations describing the same DAG
remain distinct representations, exactly as in the sampler. Entropy logged as
`graph_entropy` is `E_sigma H(rho(G|sigma))`, excluding permutation entropy.
Expected edge count and entropy regularizers average eligibility analytically:
one half for every off-diagonal directed pair under random order, or the
strict upper triangle under fixed order. They are differentiable in graph logits.

Teacher forcing reconstructs masks for every decision. Sparse masks contain
only parents; dense masks contain the prefix. Both branches encode observed
zero separately from missing values through one-hot values and a separate
mask. Variable embeddings are independent between branches. Dense logits are
bounded individually by `residual_bound*tanh`, including in the dense-only
ablation. Sparse-only removes the dense network; hybrid beta=0 leaves it with
zero gradient contribution. Stochastic dropout is not part of the architecture.

`action_log_probs` is `[B,n]` in generation order and sums to `log_prob`.
`log_prob_matrix` accepts a bank of L alternative representations and chunks
flattened solution/structure pairs, rather than allocating a full `[B,L,n,n]`
adjacency tensor. Teacher-forced likelihood is exact conditional on the given
representation; it is not automatically the marginal solution likelihood.

## Update semantics

The fresh population is generated from an old-policy snapshot. Selected old
action likelihoods, actions, masks/structures and advantages remain unchanged
through PPO minibatches/epochs. PPO recomputes current likelihoods on the same
teacher-forced contexts. Ratios are per decision, and the negative-advantage
case uses the same `min(r*A,clip(r)*A)` objective. Reducing over decisions by
mean (default) rescales the generator surrogate relative to the sum variant;
it does not make it an exact solution-level importance correction.

For fixed priors, the logged graph loss is descriptive and has no optimizer.
Dense-only still draws structures for the common rollout/diagnostic interface
but ignores every graph edge in its generator.

The learned graph loss is computed at the fresh sampling prior and gets one separate
optimizer step before generator updates. Its reward signal is from the rollout
policy; generator PPO updates never trigger extra graph score updates. The next
fresh population uses the updated generator and graph prior. There is no graph
resampling inside PPO. The baseline depends exclusively on previous populations,
and sampling plus rewards are detached. Raw REINFORCE with zero regularizers
is unbiased for the joint raw expected-fitness objective at sampling parameters.
Finite-sample updates, optimizer adaptation, and gradient clipping can still
change optimization behavior. Normalized/rank utilities are explicitly different
surrogates. The tie-aware rank utility retained from the earlier code is not
claimed to exactly match RL-EDA's utility scaling.

Beta penalty is applied to the sum of effective gates. Fixed gates make that
term constant. Non-hybrid gates are unused and logged as zero. Graph sparsity
and entropy coefficients can be enabled independently; fixed graphs have no
optimizer, so graph regularizers cannot change fixed probabilities. Learned
edge initialization must lie strictly in (0,1). Main defaults are p=.05,
beta=.1, residual bound 2, zero regularizer coefficients, PPO clip .2, four
PPO epochs, population/minibatch size 32, shared branch MLPs of width 64 and
two hidden layers, independent variable embeddings of dimension 16.

## Evaluation and reproducibility

Stopping FE counts all attempted queries, even cached duplicates. Actual oracle
evaluations and unique evaluated solutions are separate counts. No rejection
sampling retries are used to fill a population with unique solutions. A final
partial population consumes exactly the remaining budget. PPO epochs and
likelihood diagnostics make zero objective calls. Training diagnostics use a
forked Torch RNG, so enabling them does not change training samples or updates.

Every call to `train` resets policy, graph distribution and optimizer(s) from
`seed`. Benchmark generation uses an independent local instance RNG. Paired
experiments must hold problem/instance source, ID, n, type/epistasis, instance
seed, training seed, budget, utility, caching convention and architecture
settings fixed where applicable. Architecture ablations inherently differ in
parameter count; each count is logged. Raw FE comparisons do not match compute
budgets when methods use different numbers of PPO epochs or likelihood passes.

Existing output directories are rejected; default directories have unique IDs.
Checkpoint version `dag-residual-v1` stores neural and gate parameters, graph
state, both optimizer states, benchmark data/identifiers, counter/cache, EMA,
incumbent, update counts, and all RNG states. `load_checkpoint` reconstructs
policy/prior and returns optimizer states in its payload. No training resume or
pretrained initialization CLI is supplied. Old architecture checkpoints are
preserved on disk and rejected explicitly; use their matching historical code.

## Structural diagnostics and marginal experiments

```text
python main_olco.py --mode diagnose-structure --checkpoint runs/MY_RUN/checkpoint.pt --diag-structures 16 --diag-samples 100 --device cpu
python scripts/diagnose_latent.py --checkpoint runs/MY_RUN/checkpoint.pt --num-structures 32 --samples-per-structure 100
```

These freeze the saved policy and graph prior, sample a fixed structural bank,
and save `structure_diagnostics.json`, `structure_diagnostics.csv`, and
`structure_samples.npz` in a new output directory. Outputs contain actual
permutations, adjacency, solutions, bank log-likelihood ratios, beta, expected
edges, entropy and Hamming diversity. There are no objective calls or optimizer
updates. Information estimates concern the uniform selected bank index, not
the full distribution on all `(sigma,G)`. The reported standard error is
conditional on that bank; repeat seeds for bank-selection sensitivity.

Training `--diag-every` evaluates observed solutions under independent proposal
structures, recording finite-bank ESS/log-likelihood spread. It consumes no
extra solutions/rewards. These diagnostics do not establish graph recovery,
specialization, or convergence by themselves.

Tiny-space `enumerate_structures`, `exact_marginal_log_prob`, and
`exact_expected_reward` are correctness oracles only. Their explicit limits
prevent factorial/exponential enumeration in training. The exact marginal
includes differentiable graph-prior mass and conditional density. The separate
`mc_marginal_log_prob` samples independent prior structures and computes a
no-grad log-mean-exp density approximation: finite-L bias is not hidden, and no
graph-prior gradient or variance reduction is claimed. The current training
path has no marginal or full-solution off-policy importance estimator.

## Sweeps and plots

The five named sweep ablations are `dense-only`, `sparse-only`,
`hybrid-fixed-beta`, `hybrid-learned-beta`, and `hybrid-learned-graph`.
Use `--ablations` to select a subset; `--optimizers` selects PPO/REINFORCE.
`--graph-edge-probs` and `--order-modes` add paired sparsity/order ablations.
All configurations are validated before launching subprocesses, and a failed
child stops the sweep. `--dry-run` creates no directories and launches no work.

```text
python scripts/sweep_phase1.py --problems qubo nk --n 64 --epistasis 2 --instances 0 1 --seeds 0 1 --budget 128 --ppo-epochs 2 --dry-run
python plot.py runs/MY_SWEEP --out figures/MY_SWEEP --bootstrap-samples 1000
```

Plot grouping keeps objective, problem size/type and training settings apart;
method labels identify policy/beta/graph/updater/probability/order. Confidence
intervals use equal instance weight, seed averaging, and a hierarchical
instance/seed bootstrap. Repeated runs with identical instance/seed are averaged
first. Curves use common observed ranges and last-observation carry-forward;
no unobserved performance curves are synthesized. PDF and 300-dpi PNG outputs
cover fitness, beta, graph sparsity/entropy, Hamming diversity, policy entropy,
PPO KL/clip fraction, losses and all gradient groups. New plotting intentionally
skips older-schema logs with a message and leaves those logs untouched.

## Validation scope and limitations

Tests enumerate binary conditional policies through n=8 and ternary at n=4;
joint structural/solution gradient tests use n=3. They verify actual estimator
expectations for both theta and phi against differentiated finite expected
fitness, correct regularizer gradients, initial PPO ratios, sign-dependent
clipping, immutable behavior data, branch/beta gradients, sampling frequencies,
all ablations, caching/budgets, reproducibility, checkpoint reconstruction,
no-oracle diagnostics, plotting/sweep CLI, and CUDA where available. Existing
benchmark and imported-instance integrity tests remain unchanged.

Large-n DAGs are represented by dense adjacency tensors and shared masked MLPs;
learned graph parameters grow as n squared. Neither global convergence nor
recovery of objective dependencies is guaranteed. Short smoke runs validate
execution and finite gradients; they are not evidence of improved optimization
performance over RL-EDA. A complete paired benchmark is needed for that claim.
