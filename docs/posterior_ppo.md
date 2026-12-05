> Historical report. Run the commands only at the revision used for the experiment. Current commands are in the [usage guide](usage.md).

# Posterior PPO pilots

Continuous AR generates an endpoint from a Gaussian latent. Masked diffusion
generates an endpoint from a uniform schedule over 16 reveal steps, with
simultaneous openings predicted from their common pre-reveal state.

Each evaluated endpoint starts its MH chain at its generation context. At
updates 0, 5, 10, and so on, advance the same chain by four steps against
the frozen behavior policy. Continuous proposals use pCN with noise
coefficient 0.3. Diffusion proposals select eight distinct variables and
redraw their reveal times uniformly. On problems with fewer than eight
variables the proposal selects all of them. Both proposals are reversible
under their context prior, so acceptance uses the ratio of frozen endpoint
likelihoods. The posterior RNG is separate from the generation RNG.

Both objectives default to a clipped per-position PPO term plus categorical
KL (old to live). The optional categorical entropy bonus defaults to zero.
The defaults use the
frozen policy at the accepted training context for both references.
Continuous and diffusion posterior PPO can select the old ratio denominator
and KL context independently. Continuous posterior PPO also supports disabling
actor clipping. A generation denominator under
posterior reassignment defines an empirical surrogate. MH always scores its
candidate under the frozen policy at the corresponding context.
Each diffusion variable is scored exactly once at its reveal step.
Generation, posterior scoring and PPO all use the same softmax mixed with
0.02 uniform mass. Both use signed RL-EDA rank weights by default, linearly
spaced from -1 for the worst fitness to +1 for the best, and Adam LR 0.001.
Runs with `--reward raw` use leave-one-out advantages with a default fitness scale
of 200. A singleton receives weight -1 in rank mode and zero in raw mode.

The acceptance metric averages over all MH proposals in the population.
`posterior_latent_l2` is the mean row distance from generation to the final
training latent. `posterior_reveal_changed_fraction` is the fraction of
reveal entries that differ between generation and the final training
schedule. PPO loss, KL, entropy and clip fraction are measured after the last
Adam step on its training context. The logged gradient norm is the last
step's norm before clipping. Each sampled endpoint uses one FE, including
duplicates. Adam resets once per population.

Run either pilot from the repository root in PowerShell. Both use QUBO128
type 5, instance 1, seed 0, budget 10,000 FE and 50 updates per population.

```powershell
python run.py --policy-arch continuous-ar --objective continuous-posterior-ppo --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --ppo-epochs 50 --reward rank --lr 0.001 --grad-clip 10 --device cuda:0 --seed 0
```

```powershell
python run.py --policy-arch masked-diffusion --objective diffusion-posterior-ppo --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --ppo-epochs 50 --reward rank --lr 0.001 --grad-clip 10 --device cuda:0 --seed 0
```

## Continuous ratio and KL comparison

The PowerShell block uses 5,000 FE and the per-variable MLP settings from the
run that reached 916. It runs both preference settings for each ratio and KL
combination with clipping disabled. The last command uses the clipped
surrogate of the historical run.

```powershell
$common = @(
  '--policy-arch', 'continuous-ar', '--latent-conditioning', 'linear',
  '--hidden', '64', '--layers', '2', '--embedding-dim', '16', '--latent-dim', '16',
  '--problem', 'qubo', '--n', '128', '--epistasis', '5',
  '--instance-source', 'rl-eda', '--instance', '1',
  '--budget', '5000', '--batch-size', '10', '--reward', 'rank',
  '--ppo-epochs', '50', '--ppo-kl-coef', '1', '--ppo-entropy-coef', '0.01',
  '--ppo-uniform-mix', '0.005', '--ppo-clip', '0.2',
  '--posterior-pcn-beta', '0.3', '--posterior-mh-steps', '4',
  '--posterior-refresh-every', '5', '--lr', '0.001', '--grad-clip', '10',
  '--device', 'cuda:0', '--log-every', '1'
)
$preference = @(
  '--objective', 'continuous-posterior-ppo-replay', '--replay-variant', 'preference-transfer',
  '--replay-pool-size', '512', '--replay-capacity', '128', '--replay-topk', '64',
  '--replay-temperature', '10', '--replay-coef', '0.1'
)
foreach ($ratio in @('training', 'generation')) {
    foreach ($kl in @('training', 'generation')) {
        python -u run.py @common --objective continuous-posterior-ppo --ratio-reference $ratio --kl-reference $kl --surrogate-clipping off --seed 1
        if ($LASTEXITCODE -ne 0) { throw 'Fresh run failed' }
        python -u run.py @common @preference --ratio-reference $ratio --kl-reference $kl --surrogate-clipping off --seed 1
        if ($LASTEXITCODE -ne 0) { throw 'Preference run failed' }
    }
}
python -u run.py @common @preference --ratio-reference training --kl-reference training --surrogate-clipping on --seed 1
```
