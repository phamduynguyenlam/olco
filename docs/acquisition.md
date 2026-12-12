# Evaluated conditional teacher acquisition

`--algorithm acquisition-ppo` and `--algorithm acquisition-nll` share one
acquisition pipeline and differ only in the generator objective. Code:
[conditional_transfer/acquisition.py](../conditional_transfer/acquisition.py).

## Round

`--teacher-prior uniform --teacher-proposal uniform` switches acquisition to
product-uniform anchors and a product-uniform candidate panel. Warmup, fallbacks
and dedup refill draws also use uniform sampling over each variable's allowed
actions. Only the selected endpoints are evaluated. The classifier scores select
them, then true fitness ranks update the policy. PPO ratios and prefix KL still
reference the frozen policy, so this remains an off-policy surrogate. In this
mode the updated policy does not drive subsequent acquisition draws; uniform
sampling and the learned classifier do. The default behavior/behavior mode below
keeps its original draws and RNG streams. Mixed prior/proposal choices are rejected.

1. Freeze the current policy as the behavior `q_b`.
2. Fit the pairwise improvement classifier on the archive of previously
   evaluated solutions.
3. Draw `B` (`--batch-size`, default 10) unevaluated anchors from `q_b`.
4. Draw one shared panel of `M` (`--teacher-candidates`, default 128)
   candidates from `q_b`.
5. Score all anchor-candidate pairs and build, per anchor, the normalized
   teacher `T(x'|x_a) ∝ q_b(x') s(x', x_a)` with `SampledTeacherContext`.
   Prior and proposal are both `q_b`, so the weights are the normalized scores.
6. Draw exactly one endpoint per anchor. Row `i` of the returned batch is the
   endpoint acquired for anchor `i`. An anchor without a valid teacher gets an
   independent `q_b` sample as fallback, which is evaluated like any other row.
7. Evaluate only these `B` endpoints (one FE each). A final partial round uses
   `B = remaining budget`.
8. Update the generator on the evaluated endpoints only, then append them and
   their true fitness to the classifier archive.

Anchors and the panel are never evaluated. Anchors enter no loss. Endpoints are
fixed for the round and never resampled during the optimizer steps.

Score transforms: `--teacher-score-transform identity|power|exponential`
(default `identity`, i.e. `s = classifier probability`). Classifier scores only
select endpoints; they are never used as rewards or as NLL weights.

## Classifier warmup

For the first `--classifier-warmup-fe` FE (default 200) endpoints are drawn
uniformly from a `q_b` panel without classifier scores or anchors. By default
(`--acquisition-warmup-update skip`) the generator is not updated during warmup,
so both algorithms start conditional acquisition from the same policy. The
warmup endpoints are still evaluated and archived. `train` applies the
algorithm's own objective to warmup endpoints instead.

## Objectives

Both use signed ranks `A` in `[-1, 1]` of the true endpoint fitness
(`rank_advantages`), 50 Adam steps per round (`--ppo-epochs`, Adam reset each
round, lr 0.001), gradient norm cap 10, and the forward prefix KL
`KL(q_b || q_theta)` on the endpoints' own prefixes, averaged over variables and
endpoints, with coefficient `--ppo-kl-coef` (default 1).

**acquisition-ppo**: `L = clipped per-variable surrogate + kl_coef * KL`, with
ratio `q_theta(x_j|x_<j) / q_b(x_j|x_<j)` on each endpoint's prefixes and the
endpoint's rank advantage applied to every variable (clip 0.2). The endpoints
come from the teacher, not from `q_b`, and no inverse acquisition importance
weights are applied, so this is a teacher-guided off-policy clipped surrogate
rather than standard on-policy PPO.

**acquisition-nll**: before adding the current batch to history, take the top
`--acquisition-nll-reference-size` (default 128) unique evaluated archive solutions.
For endpoint i, `r_i = count(reference fitness <= f_i) / reference_count`, then
`w = softmax(beta * r)` with `--acquisition-nll-beta` (default 10).
Ties have equal ranks. With no archive (first warmup train batch), use current
batch fitness as the reference. The weights are frozen during optimizer steps.
`L = -sum_i w_i log q_theta(x_i) / n + kl_coef * KL`.
All endpoints have positive weight; beta=0 gives uniform weights. Endpoints that
beat every elite receive the same rank 1, regardless of their absolute fitness gap.


## Diagnostics

`acquisition_*` columns: status (`warmup`/`classifier`), whether the generator
was updated, anchors, valid anchors, fallbacks, unique selected endpoints,
fraction not yet in the archive, mean classifier probability of the selected
endpoint against its anchor, fraction of endpoints equal to their anchor, and
(NLL only) maximum rank weight and its ESS. Panel statistics use the existing
`teacher_*` columns. The teacher audit does not apply: anchors are unevaluated.

With `--dedup-evaluations archive` (off by default) endpoints are drawn from
the teacher restricted to unevaluated candidates not already acquired this
round; see [cli.md](cli.md#evaluation-deduplication). With `reuse`, archived
picks of the unrestricted teacher also enter the update with stored fitness.

`objective_id` is `acquisition-ppo-v2` (an earlier, removed `acquisition-ppo-v1`
used a different design) and `acquisition-nll-v2`.

```
python run.py --algorithm acquisition-ppo --seed 0
python run.py --algorithm acquisition-nll --seed 0
```
