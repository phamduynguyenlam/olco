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
| `--sequential-teacher classifier\|empirical` | Weight post-PPO candidates by classifier or exact known-fitness indicator |
| `--sequential-nll-epochs` | NLL-phase optimizer updates (default 20) |
| `--sequential-kl-samples` | Fixed post-PPO samples used for prefix-KL regularization in the NLL phase (default 10) |
| `--teacher-prior-temperature` | Sequential teacher target `(q_new * score)^tau`, `tau` in (0, 1]; default 1 keeps the untempered target |
| `--ppo-kl-coef` | KL coefficient for PPO/teacher regularization and sequential NLL |
| `--margin-mode positive\|zero\|negative-after-fe` | Shared teacher margin, with negative mode starting at `--margin-negative-start-fe` (default 2000) |
| `--classifier-type threshold\|pairwise` | Classifier inputs for teacher NLL |
| `--teacher-prior behavior\|uniform` | Target prior |
| `--teacher-proposal behavior\|uniform\|mixture` | Source of the frozen panel |
| `--teacher-score-transform identity\|power\|exponential` | Transform of classifier probability |
| `--teacher-score-power` | Exponent for power and beta for exponential |
| `--teacher-prob-floor` | Additive classifier smoothing mass |
| `--transfer-samples` | Endpoints per eligible anchor, with replacement |
| `--teacher-warmup-actor fresh-ppo\|skip` | Action before a valid classifier teacher is available |
| `--fresh-ppo-coef`, `--replay-coef` | Independent coefficients for fresh PPO actor and endpoint NLL |
| `--latent-dim` | Optional Gaussian policy latent: replay latent shared with the fresh anchor, or sequential-ct-nll latent conditioning |
| `--sequential-latent anchor\|panel` | Sequential NLL endpoint latent when `--latent-dim > 0`: the anchor's generation latent (default) or the latent that drew the panel candidate |
| `--resume` | Resume a schema-2 population checkpoint into a new run directory |
| `--debug` | Enable detailed timing and replay update/GPU profiling; disabled by default |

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
pairwise classifiers keep their >= label convention.

`--margin-start-fraction`, `--margin-end-fraction` and `--margin-floor` configure
the shared scale. `--transfer-margin-schedule warmup-range|fixed|retained-mass`
controls replay; `--classifier-margin-schedule warmup-range|fixed` controls the
classifier. Existing fixed/retained-mass schedules remain selectable; the
positive floor applies to their effective cutoff as well. Explicit
`--margin-floor 0` allows zero-margin ablations. Old schema-2 checkpoints load
with their previous scale and zero floor, rather than changing objectives
silently; start a new run to use the new defaults.
