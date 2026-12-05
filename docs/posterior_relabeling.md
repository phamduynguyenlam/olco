> Historical report. Run the commands only at the revision used for the experiment. Current commands are in the [usage guide](usage.md).

> Historical document: the main OLCO DAG-latent implementation was removed on 2026-11-20. These results/design notes are preserved; use the corresponding historical Git revision for executable code. Current usage: [continuous pilot](continuous_pilot.md).

# Posterior latent reuse

For each generated solution X, reuse its black-box fitness while evolving a
chain on representations z=(sigma,G) with target

```
pi_old(z | X) proportional to p_old(z) * q_old(X | z).
```

The chain starts at the actual generation representation, which already has
this conditional law. Each invariant kernel preserves it without burn-in.
Epoch states are correlated, not additional independent observations.

`utils/posterior_relabeling.py` implements full `policy.log_prob` evaluations:

* Adjacent swap: reverse the possible edge between swapped neighbors; all other
  edges stay unchanged. The proposal is a symmetric involution. Acceptance
  includes the frozen structural prior ratio, including absent-edge terms for
  learned asymmetric directed probabilities and fixed-order support.
* DAG block: choose an eligible-edge subset uniformly without replacement and
  refresh from the frozen Bernoulli prior. The prior and proposal terms cancel.
* Global: draw the whole representation from the frozen joint prior. Its
  prior/proposal terms also cancel.

Both frozen modules are independent copies with gradients disabled. The prior
is frozen before generation and before any learned-graph update. MH is not
allowed to use the updating policy/prior, objective values, or forced acceptance.
Only neural/prior likelihood functions are called during transitions.

Before each PPO epoch, recompute old categorical log probabilities on that
epoch's structures. The current and old policies use exactly those same
contexts. At the behavior parameters, ratios are one and exact KL is zero.
The PPO+KL estimator, networks, core prior sampling code, reward weights and
Adam reset convention are unchanged. The graph loss uses **generation**
structures, not posterior states. Frozen copies and rollout references are
released after each update, including failed updates.

`--cross-training none` follows the pre-change sampling/update path without MH
or extra random draws. A frozen implementation from commit
`45e7b8b62c89bc40608389e92e211e7d7ed2ffe6` is retained under tests/fixtures for
exact CPU comparisons of generated solutions, RNG, parameters, optimizer
states and existing metrics. Old checkpoints without cross_training load as
`none`; their files are not rewritten.

## Defaults and examples

`auto` selects posterior for pervar-dag PPO; shared-v1, pervar-legacy and
REINFORCE select none. Posterior is available explicitly for any PPO policy
architecture. Initial move counts are 4 adjacent, 2 DAG blocks of 64 edges,
and 1 global move per epoch. These counts are starting values, not tuned
hyperparameters. The latest KL default **1.0** and 4 PPO epochs are retained.

```powershell
python scripts/sweep_phase1.py `
  --problems qubo --n 128 --epistasis 5 `
  --instance-source rl-eda --instances 1 2 3 --seeds 0 `
  --ablations pervar-dag-hybrid --optimizers ppo `
  --cross-training posterior `
  --posterior-perm-moves 4 --posterior-dag-moves 2 `
  --posterior-dag-block-size 64 --posterior-global-moves 1 `
  --reward rank --baseline none --adam-state reset `
  --budget 10000 --batch-size 10 --ppo-epochs 4 --ppo-minibatch-size 10 `
  --ppo-kl-coef 1 --lr 0.001 --device cuda:0
```

For the paired baseline, replace only `--cross-training posterior` with
`--cross-training none` and keep all remaining options and seeds identical.

## Diagnostics and interpretation

CSV stores all posterior fields; terminal and metrics.txt mirror the same fields
at log_every. Each population reports:

* `posterior_perm_accept_rate`, `posterior_dag_accept_rate`,
  `posterior_global_accept_rate`: accepted proposals / attempted proposals across
  all solutions and epochs. Null proposals count as accepted when MH accepts;
  no attempted proposals gives zero, not NaN.
* `perm_changed_fraction` and `dag_changed_fraction`: final epoch's training
  representations versus generation representations, averaged across solutions.
* `joint_changed_fraction`: fraction where **both** permutation AND DAG differ;
  this is not the OR of the two events.
* `dag_hamming`: mean number of different directed adjacency entries at that
  final epoch (an edge reversal changes two entries).
* `relabel_time`: sum of MH transition wall times across epochs, synchronized
  on CUDA. Excludes initial cache construction and recomputing old action
  probabilities. Existing total elapsed time includes all computation.

With none, these fields are zero. Existing population entropy/fitness and graph
metrics remain evaluated on generation contexts; `ppo_exact_kl` and policy_loss
use the final epoch's training contexts. Coverage is final-state coverage, not
the number of unique structures visited and not proof of adequate mixing.

No additional objective FE are consumed, but full neural likelihood evaluation
cost can be substantial at n=128. Finite-state tests check the complete 48-state
space for n=3, each kernel's detailed balance and stationarity, composite
stationarity, asymmetric-prior correction, context alignment, no extra FE,
and preservation of the none baseline. No long benchmark is launched by tests.
PPO remains a surrogate after parameters move away from the behavior policy.

An independent `--cross-training prior` ablation is also available; it does not
use these MH kernels or target the posterior. See [cli.md](cli.md) for the
mode comparison, final-epoch normalized Kendall/coverage metrics and commands.
The `posterior` implementation and its default selection are unchanged.
Prior-mode ratio denominators and categorical KL now both use cached generation
references aligned by natural variable. Posterior-mode references in this
document remain on training contexts.
