# Classifier-guided conditional teacher

Enable this mode with `--transfer-teacher classifier --transfer-loss nll`.
It fits the student with a classifier-guided forward-KL/NLL projection.
The original VSD reverse-KL objective is different. Synthetic teacher
endpoints have no measured improvement guarantee. The empirical teacher
remains the default and supports both NLL and relative loss.

## Training and thresholds

The classifier receives the full categorical solution as one-hot features
and a single normalized threshold. For each evaluated fresh anchor the raw
threshold is its fitness plus `--transfer-delta`. The positive class means
strictly greater raw fitness. Each classifier minibatch draws solutions from
past evaluated history, uses fresh anchor thresholds for half the pairs and
independently sampled historical fitness for the rest. The generator and
classifier have separate parameters and optimizers.

Supervised history is separate from the bounded elite replay pool. The
warmup counts past objective evaluations, including repeated attempts.
Deterministic repeats share one supervised entry and conflicting fitness is
an error. For NAS-Bench-101, supervised history retains observed repeats
and exact lookup uses the first measured repeat for each encoding. Solutions
are assigned to a fixed training or validation split by key. Training starts
when past data have useful fitness dispersion. The raw fitness mean and
population standard deviation of the retained history at that point are then
fixed for threshold normalization. There is no global annealed threshold.

## Proposal and panel

Each anchor draws `--teacher-candidates` whole solutions. A draw is either
from the frozen behavior policy at the anchor's generation latent or from
the product uniform over allowed actions. `--teacher-uniform-prob` controls
this choice per solution. `--ppo-uniform-mix` controls the mixture per action
inside the policy. Uniform NAS encodings can include invalid architectures.
The fresh evaluations still come directly from the behavior policy.

A candidate in past history receives its exact `0/1` improvement indicator.
Other candidates receive the classifier probability for the same threshold.
Within an anchor, the weights are the resulting scores divided by their sum.
The proposal draw already accounts for the prior. Repeated draws keep their
multiplicity. An anchor is skipped when estimated mass is below
`--teacher-min-mass` or all scores are zero. Empirical normalization and
temperature have no role in this weighting.

`--transfer-samples 2` draws two teacher endpoints with replacement per
eligible anchor. With `--transfer-samples 0`, NLL uses the exact weighted
sum on the finite proposal panel. The panel stays fixed while live likelihood
is recomputed at each optimizer step. Synthetic endpoints neither consume
FE nor enter evaluated history or the elite archive. The generator uses the
same generation latent for all endpoints of an anchor, including `d=0`.

## Diagnostics and checkpoints

Logs include raw threshold statistics, classifier readiness, training and
held-out BCE/Brier by solution key, proposal component counts, novelty,
predicted mass, conditional ESS and entropy, and NLL before and after the
student update. Validation uses raw-fitness pair labels and classifier
predictions directly. Predicted mass and held-out diagnostics do not establish
calibration or a measured hit rate. `transfer_prior_ess` is left blank in
classifier mode.

Checkpoints persist classifier and optimizer state, supervised history, fixed
threshold normalization and round/RNG state. `load_checkpoint` validates the
classifier state and `ConditionalOLCO.load_round_state` restores a strategy at
a population boundary. Checkpoints recorded before this mode load as empirical.
There is no CLI resume option. Runtime includes classifier fitting and scoring
plus generation of up to `teacher_candidates × population` proposals per round.

```powershell
python -u run.py --transfer-teacher classifier --transfer-loss nll --budget 5000 --device cuda:0 --seed 0
```
