# RL-EDA population-to-order pairing prototype

The ignored checkout `baseline/RL-EDA/source_code` is edited directly. The parent
repository tracks the reproducible adapter in `scripts/patch_rl_eda_pairing.py`,
standalone helper `scripts/rl_eda_pairing.py`, and unified patch
`scripts/patches/rl_eda_pairing.patch`. The existing IO adapter automatically
reapplies pairing after logging/naming; repeating it is safe:

```powershell
python scripts/patch_rl_eda_io.py
cd baseline/RL-EDA/source_code
```

The unified patch targets the upstream checkout **after** the IO adapter's
original IO/logging/naming stages. It includes the helper as utils/ot_pairing.py.
The adapter is the recommended application path because it checks code anchors
and copies helper/logger templates. A fresh checkout also needs the upstream
dependencies. Sinkhorn hard matching additionally requires SciPy; it is imported
only for sinkhorn, not for independent or random-bank.

## Commands (one line each; PowerShell compatible)

Original independent random-order RL-EDA (also the default):

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 20
```

Random matching from a fixed-per-population order bank:

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 20 --train-pairing random-bank
```

Sinkhorn matching, epsilon=0.1 in **mean NLL** units:

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 20 --train-pairing sinkhorn --ot-eps 0.1 --ot-max-iters 200
```

Smoke (creates test outputs; clean them after inspection):

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 2 --nb_restarts 1 --budget 20 --lambda_ 10 --nb_train 2 --device cuda:0 --log-every 1 --train-pairing sinkhorn --ot-eps 0.1 --ot-max-iters 200
```

nb_instances_test=1 is instance 1. nb_instances_test=3 runs instances 1–3 at
10,000 FE **each**. No full research run is launched by the adapter.

## Semantics

Bank modes support vanilla (sigma,sigma) binary QUBO and NK RL-EDA: no
fixed/learned orders, known interaction graph, structural dropout, univariate
mode, parameter sharing, critic, Gibbs mode or noncausal training mask.

### Refresh each training epoch

`--pairing-refresh population` remains the default. Use `--pairing-refresh epoch`
to draw a new bank and compute a new assignment **every training epoch**:

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing sinkhorn --pairing-refresh epoch --ot-eps 0.1 --ot-max-iters 200
```

The corresponding matched-refresh random control is:

```powershell
python -u main_rl_eda.py QUBO 128 5 --seed 0 --nb_instances_test 1 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing random-bank --pairing-refresh epoch
```

Bank RNG keys now include population, epoch and a separate bank/matching stream.
For equal seed/population/epoch, both controls get the same bank. Epoch mode
deep-copies the generator once at population start and uses that frozen snapshot
for **all cost forwards**, even while the live generator is being trained.
Each assignment is used for its epoch's single Adam step. The ratio denominator
and KL reference still use cached generation distributions throughout the whole
population. The independent mode keeps its original behavior regardless of this
refresh setting.

Epoch-refresh with B=10 and nb_train=50 requires 500 extra cost forwards per
population, versus 10 for population-refresh. This is a context-selected
conditional surrogate, not an unbiased gradient of the original independent
context objective. No search-quality or runtime improvement is guaranteed.

CSV/TRAIN add pairing_refresh and pairing_refreshes. In epoch mode,
pairing_seconds sums the epoch matching times, marginal error/iterations report
their maxima, and mean/matched costs are epoch averages. pairing.jsonl includes
pairing_epochs with every epoch's assignment, bank hash and diagnostics; it
labels the cost reference population-snapshot. The aggregate's top-level
assignment/hash describes the final epoch. Snapshot-copy overhead is outside
the matching timers. The adapter upgrades existing v1 installations and remains
idempotent; the unified patch includes both refresh modes for fresh installations.

After fitness sorting and caching generation-reference probabilities, generate
B=lambda_ full causal masks for each independent instance/restart. Their
orientation is exactly P.transpose @ triu(ones,1) @ P from OrderGenerator.
By default the bank is drawn once per population; both bank modes retain the assigned
masks throughout all nb_train epochs. Independent retains its original random
draw each epoch and executes no cost/bank work.

For each bank column broadcast that mask across the B fitness-sorted solutions
and run one batched generator forward. Apply the original probability thresholds
and compute -mean_bits(log(probability_of_observed_bit)). Costs are [runs,B,B]
with sorted solution rows. All matching work is under no_grad.

Sinkhorn processes each B-by-B matrix separately in float64 log space, with
uniform marginal mass 1/B. Stop at marginal error <=1e-6 or ot-max-iters;
nonconvergence is reported through the error rather than hidden. Hungarian
matching calls linear_sum_assignment(-plan), maximizing selected plan mass.
Using -log(plan) would be a different ablation and is not implemented.
Random-bank uses a random permutation of bank columns. Every result is checked
to be a bijection independently for each run.

Stateless, separately seeded CPU torch generators supply bank
draws and random matching. They never consume the global rollout RNG. Bank
hashes are identical across random-bank and sinkhorn for equal seed/population
and dimensions (plus epoch in epoch-refresh mode). In default population mode,
neither matching mode refreshes its assignment mid-population.
Generation denominator, generation KL reference, rank weights, Adam reset,
rollout code and FE accounting remain upstream expressions.

The direct cost-pairing comparison is **random-bank versus sinkhorn**. Comparing
either population-refresh bank mode against independent also changes
order-refresh frequency; epoch-refresh matches that frequency.
Both bank modes compute the column costs, so the random control includes that
forward-pass overhead. Pairing timing synchronizes CUDA at its boundaries.

## Diagnostics and validation

Bank-mode CONFIG/CSV/TRAIN include pairing mode, seconds, max marginal error,
max iterations, column-valid flag, mean cost and matched cost. pairing.jsonl
records each population's assignments per run, per-run errors/iterations,
selected plan mass and common bank SHA256. FE and per_run_metrics.csv retain
their existing definitions. Independent keeps its previous terminal/CSV fields.
Reapplying the IO adapter preserves these metrics and flags.

Validation covers private RNG isolation, equal banks across modes, mask column
bijections, sorted mean-NLL rows, Sinkhorn marginals, patch idempotence, and
generation-reference expressions. CUDA smoke uses two populations and two
instances: 20 FE/instance, 40 total. The independent path is compared against a
fresh upstream+IO reference on per-run fitness/means and policy loss/KL.
The unified patch is checked against that fresh reference with git apply --check.

This is a pairing prototype, not evidence of improved optimization performance.
Incremental retained banks and warm-start duals are deliberately deferred.

## Binary NK controls

The repository contains binary NK objective/loader code, but the initial checkout
has no native NK instance files. Generate reproducible random NK controls first:

```powershell
python scripts/patch_rl_eda_io.py
python scripts/generate_rl_eda_nk.py --n 256 --k 4 --instances 3 --seed 123
cd baseline/RL-EDA/source_code
```

The generator uses independent NumPy streams keyed by seed/n/k/instance, includes
each locus in its sorted K+1 neighborhood, and writes upstream-compatible tables
under instances/nk/256/4. Sidecars record seed, SHA256 and generated provenance.
Different existing files are never overwritten. These files are generated
controls, **not** the original paper dataset. Reusing the same files across modes
is required for comparison. Instance IDs for NK start at **0**, not 1.

```powershell
python -u main_rl_eda.py NK 256 4 --seed 0 --nb_instances_test 3 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing independent
python -u main_rl_eda.py NK 256 4 --seed 0 --nb_instances_test 3 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing random-bank --pairing-refresh epoch
python -u main_rl_eda.py NK 256 4 --seed 0 --nb_instances_test 3 --nb_restarts 1 --budget 10000 --lambda_ 10 --nb_train 50 --device cuda:0 --log-every 1 --train-pairing sinkhorn --pairing-refresh epoch --ot-eps 0.1 --ot-max-iters 200
```

These commands evaluate instances 0–2 with 10,000 FE each. NK maximizes mean
table fitness; compare positive best/mean fields in metrics.csv/per_run_metrics.csv.
Legacy TXT uses the original sign convention. NK3 is still excluded from bank
modes because the cost helper is binary. NK smoke uses n=8,K=2, two instances,
20 FE/instance and validates lookup scores against the parent NK loader.
