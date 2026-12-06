# Pairwise policy improvement

`--training-objective pairwise` fits the change in joint log-likelihood
preference from a frozen behavior policy to raw fitness differences:

```text
log_ratio(x) = log q_live(x) - log q_behavior(x)
target(x,y) = transfer_eta * (fitness(x) - fitness(y)) / scale
loss = mean((log_ratio(x) - log_ratio(y) - target(x,y))²)
```

Each log-likelihood sums the categorical log-probabilities of the observed
actions across variables. The round freezes the behavior snapshot, pair
indices and scale for all Adam updates. The fitness center cancels in each
difference. The default scale is the standard deviation of the last 512
fitness observations, including the freshly evaluated population. The
existing last-valid and initial fallback rules handle constant fitness.
Use `--transfer-scale-mode fixed --transfer-scale VALUE` for a fixed scale.
The default step multiplier is `--transfer-eta 0.1`.

- `fresh` uses all unordered pairs within the fresh population. A
  singleton population has no fresh pair and skips Adam if the pair set is empty.
- `fresh-replay` adds one uniformly sampled elite per fresh solution, with
  replacement, from the preceding rounds' elite view. Both endpoints retain
  their evaluated fitness, including ties and cases where the elite scores lower.
  Each pair has equal weight in the MSE. Historical endpoints use stored rewards
  and are scored under the current round's frozen behavior policy.

Both modes require latent dimension zero. The existing uniform action mixture
and full-batch Adam settings apply. PPO clipping, explicit KL and entropy
penalties, `--fresh-ppo-coef`, and conditional-transfer teacher settings do
not enter this objective. `--pairwise-source` controls use of the archive.
Pair construction uses zero additional objective evaluations. The optimized
quantity is regression on the selected pairs, inspired by
[REBEL](https://arxiv.org/abs/2404.16767).

The pilot commands keep 50 Adam updates per population and use
`--lr 0.00003`. In a 21-FE QUBO128 smoke check, this rate reduced the
pairwise loss in each population, including the final singleton with one
archive pair. The shared CLI learning-rate default remains 0.001.

```powershell
python -u run.py --problem qubo --n 128 --epistasis 5 --instance 1 --training-objective pairwise --pairwise-source fresh --budget 5000 --lr 0.00003 --device cuda:0 --seed 0
python -u run.py --problem qubo --n 128 --epistasis 5 --instance 1 --training-objective pairwise --pairwise-source fresh-replay --budget 5000 --lr 0.00003 --device cuda:0 --seed 0
```

The logs record pair counts, the round scale, target RMS, MSE before and
after Adam, and the RMS change in joint log-likelihood on the scored endpoints.
