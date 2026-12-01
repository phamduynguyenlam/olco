# Masked diffusion pilot

`run.py --policy-arch masked-diffusion` uses a categorical Transformer denoiser
with token, variable and normalized-time embeddings. The default model has
width 64, two encoder layers, four heads, FFN width 128 and zero dropout.
For each variable it draws one uniform reveal step from 1 to T, with T=16
by default. Variables on the same step are sampled from the same pre-reveal
state. The endpoint alone is evaluated, once per sample, including duplicates.

The full path log probability is the sum of the token log probabilities
at their reveal steps minus `n * log(T)`. It is a joint score for an
endpoint and schedule. Obtaining the terminal likelihood would require
marginalizing over schedules. Teacher forcing batches the pre-reveal states
over time in a single denoiser call per score, with independent attention for
each state.

`diffusion-path-ratio` uses the unclipped ratio of live training-path score
to old generation-path score. Both scores omit the identical uniform schedule
prior. The old training-path score is cached at refresh. The sampled reverse
KL term is `mean(ratio * (live_train - old_train))`, with gradients through both
factors. Its finite-batch value can be negative. Utility is raw fitness minus
the prior-population running mean, divided by the fixed `--utility-scale`
(default 200). The first population uses baseline zero.

`diffusion-weighted-elbo` fits evaluated endpoints with weights proportional
to `exp(fitness / reward_temperature)`. The loss sums the weighted path NLL
over the complete reveal schedule. With `cross`, fresh uniform schedules
approximate the variational bound on terminal NLL. The `same` control fits the
recorded trajectories under which the samples were generated.

`same` keeps the generation schedule for all updates. `cross` independently
draws a training schedule per row every five updates by default, without
changing the endpoint or reevaluating fitness. The checkpoint records the
architecture, objective, trajectory RNG and path-ratio reward history.
The logs include the diagnostics from the last training schedule, timings and
actual denoiser call counts per population. Active-step counts are means over
the trajectories, and for training also over all Adam updates.

Run these from the repository root in PowerShell. Each command uses 5,000 FE
and 50 Adam updates per population.

```powershell
$common = @('--policy-arch','masked-diffusion','--problem','qubo','--n','128','--epistasis','5','--instance-source','rl-eda','--instance','1','--diffusion-steps','16','--hidden','64','--layers','2','--attention-heads','4','--ffn-dim','128','--budget','5000','--batch-size','10','--ppo-epochs','50','--lr','0.0001','--grad-clip','10','--device','cuda:0')
python run.py @common --objective diffusion-path-ratio --trajectory-training same --ppo-kl-coef 1 --utility-scale 200 --seed 0
python run.py @common --objective diffusion-path-ratio --trajectory-training cross --trajectory-refresh-every 5 --ppo-kl-coef 1 --utility-scale 200 --seed 0
python run.py @common --objective diffusion-weighted-elbo --trajectory-training cross --trajectory-refresh-every 5 --reward-temperature 200 --seed 0
```
