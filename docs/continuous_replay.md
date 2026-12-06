# Same-generation conditional transfer

Both transfer losses use one fixed-order autoregressive policy with an
independent MLP per variable. The default `--latent-dim 0` disables latent
conditioning. With `--latent-dim 16`, teacher endpoints are scored at the
fresh anchor's generation latent.

## Elite view and teacher

This section describes the default `--transfer-teacher empirical` mode.
The [classifier-guided mode](classifier_teacher.md) uses a separate history
and proposal distribution for NLL.

The archive retains up to 512 unique past solutions. The default
`--replay-selection top --replay-capacity 128` takes the best 128 by descending
fitness, with lexicographic solution keys breaking ties. `diverse` starts
with a fitness core and adds entries by Hamming distance until capacity.
`--replay-topk` sets the core size in diverse mode. The fresh population enters
the archive after the update.

The historical prior scores the entire elite view by signed fitness rank in
[-1, 1]. Ties share the average rank, and a singleton receives score zero.
Softmax uses temperature 0.5 in signed-rank units. Each anchor keeps only
elites with raw fitness strictly greater than its own fitness plus
`--transfer-delta`; the surviving prior probabilities are renormalized.
The elite view and sampled teacher panel stay fixed across optimizer steps.

Set `--transfer-density-lambda 0.5 --transfer-density-bandwidth 4` to weight
the empirical prior by inverse density. For each elite, sum
`exp(-Hamming distance / bandwidth)` over the full unique candidate pool,
including the elite itself and entries outside the elite view. Multiply the
quality prior weight by this density to the power `-lambda` before applying
the raw improvement mask. `lambda=0` is the default. Density weighting adds
pairwise distance computations and uses Hamming distance as a structural heuristic.

`--transfer-margin-schedule retained-mass` enables an adaptive margin for the
empirical teacher. The default `fixed` uses `--transfer-delta` as before.
Adaptive mode starts at zero and requires `--transfer-delta 0`. After 200 FE,
it picks the largest observed positive gap (or zero) at which at least 80%
of anchors with a base teacher retain at least 80% of their margin-zero prior
mass. The strict comparison is `fitness(elite) - fitness(anchor) > margin`,
including at ties. The margin moves 20% toward higher targets each round and
drops immediately to a lower target. With no base teacher it resets to zero.
The calculation uses the active empirical prior on the elite view, including
inverse-density weights when enabled. Logs report the applied and target
margins, retention, and unique endpoints. The checkpoint saves the previous
margin and elapsed FE.

`--transfer-samples 2` draws two endpoints with replacement per eligible
anchor. `--transfer-samples 0` computes the exact weighted expectation.
`transfer_prior_ess` measures effective support before conditioning and is
available for every nonempty archive. `transfer_teacher_ess` and
`transfer_teacher_entropy` average the corresponding quantities after
conditioning over eligible anchors.

To recreate earlier teacher settings, choose `--replay-selection diverse`
with `--transfer-teacher-normalization elite-zscore --replay-temperature 1`,
or use `--transfer-teacher-normalization raw --replay-temperature 200` for raw
runs recorded with temperature 200. Use the original config for other
temperatures because temperature is measured in score units.

## Fresh and transfer losses

NLL normalizes the endpoint joint negative log-likelihood by the number of
variables. [Relative transfer](relative_transfer.md) fits the change in
joint log-likelihood preference to the raw fitness gap scaled by recent
fitness dispersion. Fresh PPO uses the frozen behavior policy at the same
generation context for both the likelihood ratio and the old-to-live KL.
Adam resets each population.

With `--transfer-weight fixed`, `--replay-coef` is the transfer coefficient.
With `--transfer-weight grad`, it is a cap on the coefficient calibrated from
the PPO actor and transfer gradients at the beginning of the round.
`--replay-coef 0` runs fresh PPO only. Use `--fresh-ppo-coef 0` with a
positive fixed transfer coefficient for transfer-only updates. In that mode,
a population without an eligible teacher consumes FE and skips optimizer
updates.

## Checkpoints and historical runs

Current and supported historical same-generation conditional-transfer
checkpoints load through `utils.checkpoints.load_checkpoint`. Historical
checkpoints without a selection resolve to `diverse`, with independently
migrated normalization and preserved recorded temperatures. Checkpoints from
removed algorithms require their original revision.

See the [historical replay notes](history/continuous_replay_legacy.md) for
the removed replay variants and their archived experiment commands.
