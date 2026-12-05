> Historical report. Run the commands only at the revision used for the experiment. Current commands are in the [usage guide](usage.md).

# Masked diffusion pilot

`run.py --policy-arch masked-diffusion` uses a categorical Transformer denoiser
with token, variable and normalized-time embeddings. The default model has
width 128, three encoder layers, four heads, FFN width 256 and zero dropout.
For each variable it draws one uniform reveal step from 1 to T, with T=16
by default. Variables on the same step are sampled from the same pre-reveal
state. The endpoint alone is evaluated, once per sample, including duplicates.

The full path log probability is the sum of the token log probabilities
at their reveal steps minus `n * log(T)`. It is a joint score for an
endpoint and schedule. Obtaining the terminal likelihood would require
marginalizing over schedules. Teacher forcing batches the pre-reveal states
over time in a single denoiser call per score, with independent attention for
each state.

`diffusion-posterior-ppo` applies a clipped per-token surrogate and old-to-live
categorical KL. Both references default to the training reveal schedule. For
fresh PPO and replay PPO, `--ratio-reference` and `--kl-reference` each accept
`training` and `generation` independently. Log probabilities for the two
schedules are aligned by variable ID, even if the reveal timesteps differ.
Clipping stays enabled at epsilon 0.2 by default. MH starts at the generation
schedule and scores proposals under the frozen behavior policy. Fresh PPO uses
signed rank weights, an optional entropy bonus, and a uniform probability
mixture. Explicit raw reward uses leave-one-out advantages.
The removed `diffusion-path-ratio` objective's logs and checkpoints
remain historical artifacts.

`diffusion-weighted-elbo` fits evaluated endpoints with weights proportional
to `exp(utility / reward_temperature)`. Utility defaults to signed rank and
can use raw fitness with `--reward raw`. The loss sums the weighted path NLL
over the complete reveal schedule. With `cross`, fresh uniform schedules
approximate the variational bound on terminal NLL. The `same` control fits the
recorded trajectories under which the samples were generated.

`same` keeps the generation schedule for all updates. `cross` independently
draws a training schedule per row every five updates by default, without
changing the endpoint or reevaluating fitness. The checkpoint records the
architecture, objective and trajectory RNG.
The logs include the diagnostics from the last training schedule, timings and
actual denoiser call counts per population. Active-step counts are means over
the trajectories, and for training also over all Adam updates.

`diffusion-posterior-ppo-replay` supports two auxiliary losses. `baseline`
samples historical solutions and uses NLL at schedules assigned from a bank.
`preference-transfer` samples a strictly fitter historical winner per eligible
fresh loser, then scores each endpoint with its own masked states on the fresh
loser's current training schedule. It refreshes the frozen joint likelihoods
when the fresh posterior refreshes. Preference uses the joint log-odds change
inside the negative log-sigmoid and divides by the number of variables outside
the log-sigmoid. It uses no schedule bank.

From the repository root in PowerShell, the three commands compare fresh PPO,
NLL replay, and preference transfer at 10,000 FE and 50 Adam updates per population.

```powershell
$common = @(
    '--policy-arch', 'masked-diffusion',
    '--problem', 'qubo', '--n', '128', '--epistasis', '5',
    '--instance-source', 'rl-eda', '--instance', '1',
    '--diffusion-steps', '16', '--attention-heads', '4',
    '--budget', '10000', '--batch-size', '10', '--ppo-epochs', '50',
    '--reward', 'rank',
    '--posterior-mh-steps', '4', '--posterior-reveal-block', '8',
    '--posterior-refresh-every', '5', '--ppo-clip', '0.2',
    '--ppo-kl-coef', '1', '--ppo-entropy-coef', '0', '--ppo-uniform-mix', '0.005',
    '--lr', '0.001', '--grad-clip', '10', '--device', 'cuda:0', '--log-every', '1'
)
$replay = @(
    '--objective', 'diffusion-posterior-ppo-replay',
    '--replay-pool-size', '512', '--replay-capacity', '128', '--replay-topk', '64',
    '--replay-temperature', '10', '--replay-coef', '0.1'
)
python -u run.py @common --objective diffusion-posterior-ppo --seed 0
python -u run.py @common @replay --replay-variant baseline --replay-batch-size 10 --replay-latent-candidates 32 --likelihood-chunk-size 16 --seed 0
python -u run.py @common @replay --replay-variant preference-transfer --seed 0
```
