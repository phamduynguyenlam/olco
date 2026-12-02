# Residual additive

Use `--policy-arch residual-ar --objective residual-additive` for a binary
fixed-order AR policy and raw fitness. Defaults are batch 64, uniform warmup
`4*n` FE, geometry `32*n` model samples, an archive of the latest `8*n`
evaluations, and 1,024 independent model samples for KL. Warmup consumes
the evaluation budget and performs no updates. A final partial batch uses
the remaining FE.

Each training round builds the Rao–Blackwellized marginal Jacobian and
diagonal conditional Fisher with damping 0.01. A past-only additive ridge
baseline is reweighted by the current projected score norm and exponential
age decay. Its half-life is half the archive capacity in evaluations. Ridge
uses the grid `0.01, 0.1, 1, 10` and validates on the newest 20% of the past
archive. The intercept is unpenalized.

One direction per fresh batch combines the marginal update and the
dependency update, with multiplier 2 and noise shrinkage. A final singleton
uses zero dependency shrinkage coefficient because its variance is
unavailable. The `preconditioned` ablation fixes both the multiplier and
shrinkage coefficient to one. The quadratic step is checked by backtracking
against joint old-to-new KL with radius 0.02. The estimator sums
conditional Bernoulli KL terms over independent trajectories from the old
policy. The optimizer counts only accepted parameter updates.

QUBO128 type 5, instance 1, seed 0, 5,000 FE:

```powershell
python -u run.py --policy-arch residual-ar --objective residual-additive --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 5000 --device cuda:0 --seed 0
```

For the ablation, add `--residual-direction preconditioned`.
