# OLCO command line

Use `python -u run.py --help` for the available arguments.

| Option | Purpose |
| --- | --- |
| `--algorithm replay-ct-nll` | Fresh PPO and sampled empirical replay NLL |
| `--algorithm teacher-nll` | Sampled classifier endpoints and prefix KL |
| `--classifier-type threshold\|pairwise` | Classifier inputs for teacher NLL |
| `--teacher-prior behavior\|uniform` | Target prior |
| `--teacher-proposal behavior\|uniform\|mixture` | Source of the frozen panel |
| `--teacher-score-transform identity\|power\|exponential` | Transform of classifier probability |
| `--teacher-score-power` | Exponent for power and beta for exponential |
| `--teacher-prob-floor` | Additive classifier smoothing mass |
| `--transfer-samples` | Endpoints per eligible anchor, with replacement |
| `--teacher-warmup-actor fresh-ppo\|skip` | Action before a valid classifier teacher is available |
| `--fresh-ppo-coef`, `--replay-coef`, `--ppo-kl-coef` | Independent loss coefficients for replay |
| `--latent-dim` | Optional replay latent shared with the fresh anchor |
| `--resume` | Resume a schema-2 population checkpoint into a new run directory |

Target and proposal both default to behavior. The mixture proposal uses
`--teacher-uniform-prob` at the whole-solution level. This setting is
independent of the categorical policy's `--ppo-uniform-mix`.
