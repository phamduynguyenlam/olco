# OLCO command line

Use `python -u run.py --help` for the available arguments.

| Option | Purpose |
| --- | --- |
| `--algorithm replay-ct-nll` | Fresh PPO and sampled empirical replay NLL |
| `--algorithm teacher-nll` | Sampled classifier endpoints and prefix KL |
| `--algorithm classifier-ct-nll` | Fresh PPO, exponential classifier endpoint NLL and one fresh-prefix KL |
| `--algorithm sequential-ct-nll` | PPO phase, then a separate NLL phase using a post-PPO candidate panel |
| `--algorithm acquisition-ppo\|acquisition-nll` | Evaluate one classifier-teacher endpoint per unevaluated anchor, then train on those endpoints only; see [acquisition.md](acquisition.md) |
| `--acquisition-warmup-update skip\|train` | Generator update on uniformly selected warmup endpoints (default skip) |
| `--dedup-evaluations off\|archive\|reuse` | `archive`: never evaluate a solution already in the run's archive or repeated in the batch; `reuse`: the same, and archived proposals also join the update with their stored fitness; see below. Default `off` |
| `--dedup-block-size`, `--dedup-max-blocks` | Replacement draws from the behavior per block (default 128) and blocks per round (default 4) |
| `--sequential-teacher classifier\|empirical` | Weight post-PPO candidates by classifier or exact known-fitness indicator |
| `--sequential-nll-epochs` | NLL-phase optimizer updates (default 20) |
| `--sequential-kl-samples` | Fixed post-PPO samples used for prefix-KL regularization in the NLL phase (default 10) |
| `--teacher-prior-temperature` | Sequential teacher target `(q_new * score)^tau`, `tau` in (0, 1]; default 1 keeps the untempered target |
| `--ppo-kl-coef` | KL coefficient for PPO/teacher regularization and sequential NLL |
| `--margin-mode positive\|zero\|negative-after-fe` | Shared teacher margin, with negative mode starting at `--margin-negative-start-fe` (default 2000) |
| `--classifier-type threshold\|pairwise` | Classifier inputs for teacher NLL |
| `--classifier-min-distance D` | Pairwise classifier only (default 0 = off): label `x'` as an improvement over `x` only if `f(x') > f(x) + tau` and Hamming(`x'`,`x`) >= D, so close improvements become negatives and the teacher favours distant improving candidates. The pair head then also receives the normalized Hamming distance. The empirical sequential teacher and the teacher audit use the same label |
| `--classifier-distance-schedule adaptive` | Pairwise classifier only, with `--classifier-min-distance 0` (default `fixed`): choose D each population as `D_t = min(D_max, D_fe + stall_level * D_step)`, with `D_fe = floor(fe_fraction * n * FE/budget)`, `D_step = max(1, round(step_fraction * n))` and `D_max = max(1, round(max_fraction * n))`. `stall_level` rises by one for every `--classifier-distance-stall-fe` FE (default 300) without a new best, counted from the last improvement or the last raise, and returns to 0 on a new best. D starts at 0, so close improvements pull the policy toward the modes; when the search stalls, only distant improvements count. The pair head receives the normalized Hamming distance and `D_t/n`. The defaults are `--classifier-distance-step-fraction 0.02`, `--classifier-distance-max-fraction 0.25` and `--classifier-distance-fe-fraction 0.02`; for n=128 this gives `D_step`=3, `D_max`=32 and a ramp to 2. `metrics.csv` adds `transfer_classifier_min_distance`, `_stall_level`, `_distance_from_fe` and `_fe_since_improvement` |
| `--teacher-prior behavior\|uniform` | Target prior |
| `--teacher-proposal behavior\|uniform\|mixture` | Source of the frozen panel |
| `--teacher-score-transform identity\|power\|exponential` | Transform of classifier probability |
| `--teacher-score-power` | Exponent for power and beta for exponential |
| `--teacher-prob-floor` | Additive classifier smoothing mass |
| `--transfer-samples` | Endpoints per eligible anchor, with replacement |
| `--teacher-warmup-actor fresh-ppo\|skip` | Action before a valid classifier teacher is available |
| `--fresh-ppo-coef`, `--replay-coef` | Independent coefficients for fresh PPO actor and endpoint NLL |
| `--latent-dim` | Optional Gaussian policy latent: replay latent shared with the fresh anchor, or sequential-ct-nll latent conditioning |
| `--sequential-latent anchor\|panel\|training\|fresh` | Sequential NLL endpoint latent when `--latent-dim > 0` or `--generation-order random`: the anchor's generation latent (default), the latent that drew the panel candidate, the anchor's PPO cross-training latent (needs `--cross-training prior`), or a fresh per-anchor latent redrawn every `--latent-refresh-every` NLL steps |
| `--cross-training prior` | replay-ct-nll with `--latent-dim > 0`, or sequential-ct-nll with `--latent-dim > 0` or `--generation-order random`: PPO trains at fresh latents (and fresh orders) redrawn every `--latent-refresh-every` epochs. Ratios and KL keep the generation probabilities |
| `--generation-order random` | sequential-ct-nll only (default `natural`). Each sample is generated in its own uniformly random variable order, as in RL-EDA. The order is the argsort of n Gaussian keys appended to the latent, so every place that draws or refreshes a latent also draws a new order: the population, dedup refills, panel candidates, NLL KL prefixes, PPO cross-training (`--cross-training prior`; `--latent-refresh-every 1` matches RL-EDA's fresh permutation each epoch) and NLL endpoints (`--sequential-latent anchor` = generation order of the anchor, `training` = the PPO training order, `fresh` = new orders, `panel` = the order that drew the candidate). With `--latent-dim 0` only the order is crossed. With a latent, latent and order are redrawn together |
| `--classifier-distance-panel-quantile q` | Needs a minimum distance (`--classifier-min-distance` or adaptive). Caps D at the floor of the q-quantile of candidate-anchor Hamming distances on the latest teacher panel, so D never exceeds what the panel can reach. The pair head then also receives `D/n`. `metrics.csv` adds `transfer_classifier_scheduled_distance` and `transfer_classifier_panel_distance_cap` |
| `--teacher-best-neighbors` | sequential-ct-nll pairwise classifier teacher: append the unevaluated 1-flip neighbours of the best solution to the teacher panel |
| `--teacher-perturb-candidates M` | sequential-ct-nll pairwise classifier teacher: append M copies of uniformly chosen top-10 elites, each with `max(1, D)` random bits flipped. With adaptive D, this starts only once `stall_level > 0`. Added candidates get fresh latents (so `--sequential-latent panel` is rejected) and share the classifier-score weighting of the behavior draws. `metrics.csv` adds `teacher_best_neighbor_candidates`, `teacher_perturb_candidates`, `teacher_perturb_bits` and `teacher_extra_weight_mass` (mean teacher weight on added candidates) |
| `--resume` | Resume a schema-2 population checkpoint into a new run directory |
| `--debug` | Enable detailed timing and replay update/GPU profiling; disabled by default |

## Evaluation deduplication

`--dedup-evaluations archive` works with every algorithm. The strategy keeps
the keys of all evaluated solutions (saved in checkpoints). Before evaluation,
any row that repeats an archived solution or an earlier row of the same batch
is replaced by the next fresh behavior draw that is new in both senses, so a
replaced row is a behavior sample restricted to novel solutions. Draws come in
blocks of `--dedup-block-size`; after `--dedup-max-blocks` blocks any row still
duplicated is evaluated unchanged (`dedup_remaining`). PPO ratios and KL still
use the unrestricted behavior. Acquisition algorithms additionally mask the
panel: each anchor samples its teacher only over unevaluated candidates not
already picked by an earlier anchor in the round; anchors with no remaining mass
take the behavior fallback, which is then deduplicated the same way.
Columns `dedup_archive_size`, `dedup_duplicates_initial`, `dedup_replaced`,
`dedup_remaining` and `dedup_extra_draws` report each round. For stochastic
objectives such as NAS-Bench-101 the flag also prevents re-measuring a
solution. With the default `off`, configurations, run tags and results are
unchanged.

`--dedup-evaluations reuse` evaluates exactly like `archive`, so each round
still spends `batch_size` FE on new solutions. In addition, every proposal the
behavior made that is already in the archive (and was replaced for
evaluation) is appended to the generator update with its first measured
fitness, at no FE cost; each occurrence is kept, so the update sees what the
unrestricted behavior proposed. Rank rewards, PPO ratios, KL and teacher anchors
use the augmented batch. The replay buffer, margin schedule and classifier
archive still receive only the evaluated rows. For acquisition algorithms the
unrestricted teacher selection is drawn first (as without dedup) and its
archived picks are reused; the evaluated picks come from the masked teacher on
an independent random stream. The archive fitness is saved in checkpoints.
Columns `dedup_reused` and `dedup_reused_reward_mean` report each round.

Target and proposal both default to behavior. The mixture proposal uses
`--teacher-uniform-prob` at the whole-solution level. This setting is
independent of the categorical policy's `--ppo-uniform-mix`.
For `sequential-ct-nll`, the default exponential teacher score power is 5;
other algorithms retain their existing default of 10.


Margin defaults (all new runs): classifier and empirical replay use a frozen
warmup fitness range R0 and tau = max(1e-8, k R0), with k decreasing linearly
from 0.05 to 0.01 after warmup until the FE budget is exhausted. This halves
the previous classifier range scale (0.10 to 0.02); replay previously used zero.
Warmup/no-range/constant-range margins use the positive floor, not zero. NAS
invalid zero rewards do not contribute to R0. The current round never changes
its own reference range or margin. Replay uses strict fitness > anchor + tau;
pairwise classifiers use the same strict f(x) > f(anchor) + tau label.

`--margin-start-fraction`, `--margin-end-fraction` and `--margin-floor` configure
the shared scale. `--transfer-margin-schedule warmup-range|fixed|retained-mass`
controls replay; `--classifier-margin-schedule warmup-range|fixed` controls the
classifier. Existing fixed/retained-mass schedules remain selectable; the
positive floor applies to their effective cutoff as well. Explicit
`--margin-floor 0` allows zero-margin ablations. Old schema-2 checkpoints load
with their previous scale and zero floor, rather than changing objectives
silently; start a new run to use the new defaults.
