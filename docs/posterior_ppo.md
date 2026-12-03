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

Both objectives average a clipped per-position PPO term plus categorical
KL (old to live) minus 0.01 times categorical entropy. The ratio denominator
and KL reference both come from the frozen policy at the accepted training
context. Each diffusion variable is scored exactly once at its reveal step.
Generation, posterior scoring and PPO all use the same softmax mixed with
0.02 uniform mass. Continuous PPO defaults to the signed RL-EDA rank weights,
linearly spaced from -1 for the worst fitness to +1 for the best. It uses
an Adam learning rate of 0.001 by default. Diffusion and continuous runs
with `--reward raw` use leave-one-out advantages with a default fitness scale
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
python run.py --policy-arch masked-diffusion --objective diffusion-posterior-ppo --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --budget 10000 --batch-size 10 --ppo-epochs 50 --lr 0.0001 --grad-clip 10 --device cuda:0 --seed 0
```
