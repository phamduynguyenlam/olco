# Two-expert PPO

Each variable has an action-value table and a prefix MLP. A learned
scalar mixes their categorical probabilities. Action-level uniform
exploration is applied to the resulting mixture over valid actions.
Rollout, table/gate importance denominators, and PPO ratios all use this
final distribution. Both expert tables start at zero log-weight.

The behavior snapshot provides a single teacher-forced pass to cache
the mixture and neural scores on the evaluated batch. Signed ranks of
complete solutions update the action and gate tables once per population.
The live tables then stay fixed during parallel packed-MLP Adam updates.
The PPO ratio is the live mixture probability of the observed action
divided by its frozen behavior mixture probability at the same prefix.
Standard signed-advantage PPO clipping is enabled by default. KL and
entropy coefficients default to zero for this objective.

The table learning rates default to 0.1. The gate gives each expert at
least 0.05 mass. Each round clips each log-weight increment to
[-0.25, 0.25] and bounds the relative log-weight span at 8.
The log reports gate weights and maximum applied increments. Adam resets
once per population. The tables persist across populations and checkpoints.
With 50 PPO epochs, each population takes 50 simultaneous network updates.

```powershell
python -u run.py --problem qubo --n 128 --epistasis 5 --instance 1 --training-objective expert-ppo --hidden 20 --layers 1 --budget 5000 --device cuda:0 --seed 0
```
