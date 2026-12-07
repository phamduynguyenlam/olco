# Hybrid PPO with a sampled classifier teacher

Select `--actor-objective hybrid --transfer-teacher classifier --transfer-loss nll`
with latent dimension zero. The generator uses fresh PPO and a sampled
teacher NLL during the same update. During classifier warmup the fresh
PPO coefficient controls updates.

The supervised classifier fits past evaluated solutions and the current
anchor thresholds before the actor update. Thresholds use raw fitness or
the [rank window](teacher_actors.md#classifier-signal-and-diagnostics).
Fresh evaluations enter classifier history and the elite archive after
the update. The classifier has its own persistent optimizer and validation
split by solution key.

## Teacher and actor update

`--teacher-prior behavior` draws from the frozen behavior policy and
`--teacher-prior uniform` draws uniformly over the allowed actions of each
variable. In each round one pool of `--teacher-candidates` draws (default
128) serves all anchors. Each anchor weights the original pool draws in
proportion to its smoothed classifier probability. Previously evaluated
solutions also receive a classifier score. Duplicate draws keep their
multiplicity. Candidate and endpoint generation use zero oracle evaluations.

Each Adam update samples `--transfer-samples` endpoints per anchor with
replacement (default 2, positive integer). At each update the loss is

\[
L = \alpha L_{\mathrm{PPO,current}}
    +\beta_r\left[-\frac{1}{BKn}\sum_{i,k}\log q_\theta(X^+_{ik})\right].
\]

The PPO surrogate uses the current per-variable ratio
\(\pi_\theta(a_j\mid h_j)/\pi_b(a_j\mid h_j)\) and its existing KL and
entropy terms. Clipping follows `--surrogate-clipping` and `--ppo-clip`.
The NLL averages variables and the sampled endpoint draws. The fixed
coefficient is `--replay-coef`. With `--transfer-weight grad`, the
first update calibrates the coefficient using the PPO actor gradient and
the sampled NLL gradient, caps it at `--replay-coef`, then freezes it
for the round.

## Diagnostics and checkpoints

The reported NLL before and after uses one fixed diagnostic batch sampled
with an independent RNG. The log separates PPO actor loss, KL penalty,
entropy bonus, NLL per variable, weighted NLL and the combined post-update
loss. It also records total endpoint draws and distinct endpoint solutions,
teacher ESS, novelty relative to prior evaluations, and the minimum, mean
and maximum fraction of each anchor's mass contributed by the probability
floor. That fraction is \(\varepsilon_c/\widehat Z_i\) for the shared pool.

The objective ID is `hybrid-classifier-sampled-nll-v1`. Older hybrid
classifier checkpoints need their original revision. Current checkpoints
persist the classifier state and round RNG and validate the selected prior.

## Evaluate teacher endpoints

Add `--teacher-evaluation verified` to spend a second evaluation on one
teacher draw per fresh anchor. With `--batch-size 10` this gives 10 behavior
evaluations followed by 10 teacher evaluations each full round. Smaller
final rounds split the remaining budget between the two groups. During
classifier warmup or when transfer is disabled, the second group is
sampled from the frozen behavior policy.

PPO uses the first group. NLL uses the fixed subset of evaluated teacher
draws whose actual fitness strictly exceeds their own frozen anchor
threshold. NLL averages log-probability over the passing draws and over
variables, and contributes zero for an empty passing set. Failed draws
still count toward FE and can contribute to best-so-far. Both evaluated
groups enter history and the archive after the update. The second group
consumes half the FE of a full round, so the same FE budget yields half
as many Adam update rounds as synthetic teacher training.

```powershell
$common = @('--actor-objective', 'hybrid', '--transfer-teacher', 'classifier', '--transfer-loss', 'nll',
    '--problem', 'qubo', '--n', '128', '--epistasis', '5', '--instance', '1',
    '--classifier-signal', 'rank', '--teacher-candidates', '128', '--transfer-samples', '2',
    '--latent-dim', '0', '--hidden', '20', '--layers', '1', '--budget', '5000', '--device', 'cuda:0')
python -u run.py @common --teacher-prior behavior --seed 0
python -u run.py @common --teacher-prior uniform --seed 0
```
