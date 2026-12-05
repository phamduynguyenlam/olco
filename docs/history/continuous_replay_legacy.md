Historical notes. These algorithms and commands require revision 9c24b37 or the revision recorded by the run. See the [current replay guide](../continuous_replay.md).

# Continuous posterior PPO with weighted-likelihood replay

The `continuous-posterior-ppo-replay` objective adds historical fitting to
continuous posterior PPO. Each round still evaluates only the fresh population
and computes PPO advantages and pCN-MH contexts from those fresh samples.
Fresh PPO uses the signed RL-EDA rank weights by default and Adam with a
learning rate of 0.001. Replay selects historical endpoints using raw fitness.

The archive has up to 512 unique candidates ordered by fitness. Legacy replay
defaults to `--replay-selection diverse`, which keeps the top 64, then uses
farthest-point selection by Hamming distance until it reaches 128 entries or
exhausts the pool. Distance ties prefer higher
fitness, then the lexicographic bitstring. Repeated observations of a bitstring
keep its original entry. Each round draws 10 endpoints with replacement by
softmax fitness at temperature 200. The current population is appended only
after its optimizer updates, so the first round uses PPO alone.

## Replay variants

Use `--replay-variant` with `--objective continuous-posterior-ppo-replay`.
The historical benchmark with best-so-far 866 used `baseline`,
`--reward raw --lr 0.0001 --replay-temperature 10 --replay-coef 0.1`.

| Mode | Fresh PPO context | Auxiliary loss |
| --- | --- | --- |
| `baseline` | pCN posterior | Joint NLL with an independent posterior assignment per replay row |
| `latent-off` | Zero latent, no MH | Joint NLL at zero latent with the latent weights frozen at zero |
| `fresh-generation` | Each fresh sample's generation latent, no MH | Baseline independent posterior assignment |
| `replay-generation` | pCN posterior | Joint NLL at each archived sample's stored generation latent |
| `both-generation` | Each fresh sample's generation latent, no MH | Joint NLL at each archived sample's stored generation latent |
| `replay-only` | Archive collection only, no PPO or MH | Baseline independent posterior assignment and joint NLL |
| `balanced` | pCN posterior | Joint NLL with a frozen rectangular Sinkhorn plan on full-solution NLL |
| `preference-transfer` | pCN posterior | Reference-relative joint log preference of a strictly fitter historical winner over each eligible fresh endpoint |

Balanced replay uses uniform row and column marginals with
`--replay-ot-eps 0.25 --replay-ot-iters 1000` and a marginal tolerance of
`1e-5`. It samples one latent per row from the plan each step. The diagnostics
include marginal residual, row entropy in nats and mean within-row standard
deviation of the joint log-likelihood across the bank.

Preference transfer draws at most one winner per fresh endpoint from the
existing elite view. It holds the winners fixed and recomputes both frozen
reference log-likelihoods at each fresh posterior refresh. It logs the number
of pairs, their mean fitness gap and the reference-relative preference
margin between the frozen snapshot and final live policy at the final
training contexts. Each mode uses the same fresh oracle budget and number
of optimizer steps once a past archive is available. The first round of
`replay-only` only populates the archive and performs zero updates.

Use `--replay-variant preference-transfer --fresh-latent generation` to
skip fresh MH. Fresh PPO uses the endpoint's generation latent, and the
preference term scores both the historical winner and the fresh loser at
that same latent. `--fresh-latent auto` preserves the variant's usual behavior.

Use `--fresh-ppo-coef 0 --replay-coef 1` with continuous
`preference-transfer` to train on the preference loss alone. Fresh rollouts
still use the oracle and enter the archive after the update. A population
with no eligible preference pairs uses its FE budget and skips Adam updates.
The default PPO coefficient is 1.

## Prefix-dependent continuous latent conditioning

The default `--latent-conditioning linear` adds a variable-specific latent
bias. `--latent-conditioning bilinear --latent-interaction-rank 4` also
contracts the variable-specific projected latent with a shared projection of
the masked backbone's final hidden layer, scaled by the inverse square root
of the rank. The variable-specific adapter starts at zero. The shared
projection is Gaussian with variance equal to the inverse hidden width and
uses an independent RNG. Rollout, posterior MH, PPO and replay use the same
conditional distribution.

`latent_context_sensitivity` measures how a fixed latent pair's raw logit
contrast varies over 16 fixed synthetic prefixes per variable. The run seed
sets the probes independently of rollout and training draws. On QUBO128, the
64-wide per-variable linear and rank-4 bilinear models have 3,838,208 and
3,846,656 parameters.

## Conditional transfer

Use `--replay-variant conditional-transfer` with
`continuous-posterior-ppo-replay`. Conditional transfer defaults to
`--replay-pool-size 512 --replay-capacity 128 --replay-selection top`.
The elite view takes up to 128 unique solutions from earlier populations,
sorted by descending fitness and then lexicographic solution key. The current
population enters the pool after the update. Use `--replay-selection diverse`
to restore the earlier top-core and farthest-Hamming rule. `--replay-topk`
sets the core size in diverse mode.

Selection sets the support of the historical prior. By default, the prior
scores the entire elite view using signed ranks in `[-1, 1]` and takes a
softmax at `--replay-temperature 0.5` in those rank units. Equal fitness
values share the average rank, and a single elite receives score zero.
For each fresh anchor, the teacher masks elites whose raw fitness fails to
strictly exceed the anchor's fitness plus `--transfer-delta`, then
renormalizes the surviving prior weights. Ranks stay fixed across anchors.

For historical comparisons, use `--replay-selection diverse` with either
`--transfer-teacher-normalization elite-zscore --replay-temperature 1` or
`--transfer-teacher-normalization raw --replay-temperature 200` if the original
raw run used 200. Use the temperature recorded in the original config for
other runs. Temperature is measured in the units of the chosen score.

Each teacher uses its anchor's 16-dimensional generation latent by default.
The NLL variant defaults to `--ppo-uniform-mix 0.005`.
Use `--latent-dim 0` for unconditional transfer. Conditional transfer
holds the teacher panel, reference policy, and context fixed across epochs.
See [the relative regression objective](../relative_transfer.md).

`--transfer-samples 2` draws two endpoints per eligible anchor with replacement.
`--transfer-samples 0` scores all eligible pairs and computes the exact weighted
loss. `transfer_teacher_samples` counts total scored teacher pairs in the panel.
`transfer_prior_ess` is the effective number of elites before conditioning.
It is available whenever the elite view has entries, including rounds with no
eligible anchors. `transfer_teacher_ess` and `transfer_teacher_entropy` average
the effective size and entropy of the conditioned weights over eligible anchors.
Both NLL diagnostics score the same panel at the final training contexts, using
the round-start behavior policy for `transfer_nll_before`.

With `--transfer-weight grad`, the coefficient is calibrated once after the
first context refresh using the PPO actor gradient and the transfer gradient.
The target ratio is `--transfer-grad-ratio`, and `--replay-coef` is the
coefficient cap. With `--transfer-weight fixed`, `--replay-coef` sets the
coefficient directly. Zero bypasses replay in either case. Inspect
`transfer_effective_coef` and `transfer_balance_status` for the coefficient
used that population and how it was chosen. Compare `elapsed` for total
runtime, including all training forwards and backwards.

Use `--fresh-ppo-coef 0 --transfer-weight fixed --replay-coef 1` to train only
on conditional teacher NLL. Fresh populations still provide the anchors and
enter the archive after the update. Without an eligible anchor, the
population consumes FE and skips Adam updates.

## Masked diffusion replay

`--policy-arch masked-diffusion --objective diffusion-posterior-ppo-replay`
uses the same historical buffer, elite selection and fitness sampling as
continuous baseline replay. For each replay batch, it draws a bank of uniform
reveal schedules and freezes the behavior posterior assignment computed from
the conditional endpoint likelihood. Each optimizer step samples a schedule
per historical endpoint, adds the mean per-token replay NLL to fresh PPO, and
uses the same shared gradient clip. Historical endpoints are never evaluated
again. Diffusion also supports `preference-transfer`, which uses the fresh
loser's posterior reveal schedule for both endpoints and skips the schedule bank.

## Baseline replay

The frozen behavior policy scores each selected replay endpoint against 32
Gaussian latents. The softmax over joint log-likelihoods defines the assignment
for the round. Every epoch samples one latent per endpoint from that assignment
and minimizes mean negative joint log-likelihood per bit. Endpoint sampling
already incorporates fitness weights. The replay term is multiplied by 0.1 and
added to PPO before the shared backward pass and gradient clip.

The finite-bank negative log marginal is bounded by expected conditional NLL
plus KL of the assignment to uniform, with equality at the bank posterior of
the reference policy. This KL is constant during the round. Logged replay NLL
is the conditional term averaged exactly over the fixed assignment, before and
after training. `policy_loss` is the final fresh loss plus the weighted final
replay NLL. PPO actor, KL and entropy refer to the fresh batch. Replay sizes
refer to the past data available at the start of the round. `replay_seconds`
includes replay sampling, scoring and buffer maintenance. Shared backward and
Adam time are included in overall elapsed time.

Replay uses private RNG streams for endpoints, bank and assignment draws. The
checkpoint stores the full candidate pool and the population index. The replay
view can be rebuilt with `EliteReplayBuffer.load_state_dict`. Setting
`--replay-coef 0` bypasses the buffer and all replay draws.

Run from the repository root in PowerShell with QUBO128 type 5, instance 1,
seed 0 and 10,000 FE.

```powershell
python -m legacy.latent.run --objective continuous-posterior-ppo-replay --policy-arch continuous-ar --cross-training posterior --problem qubo --n 128 --epistasis 5 --instance 1 --budget 10000 --batch-size 10 --latent-dim 16 --hidden 64 --layers 2 --embedding-dim 16 --posterior-pcn-beta 0.3 --posterior-mh-steps 4 --posterior-refresh-every 5 --ppo-epochs 50 --ppo-clip 0.2 --ppo-kl-coef 1 --ppo-entropy-coef 0.01 --ppo-uniform-mix 0.005 --reward rank --lr 0.001 --grad-clip 10 --replay-pool-size 512 --replay-capacity 128 --replay-topk 64 --replay-batch-size 10 --replay-latent-candidates 32 --replay-temperature 10 --replay-coef 0.1 --replay-variant baseline --device cuda:0 --log-every 1 --seed 0
```
