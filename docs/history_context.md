# History conditioning

`--history-context` enables a shared history encoder in the vanilla independent RL-EDA benchmark and in OLCO's `teacher-nll` actor. It defaults to off. The defaults are `--history-window 16 --history-hidden 32 --history-dim 16`.

Each evaluated population contributes per-action frequencies and raw mean fitness for each variable. The window is oldest first and zero-padded on the left. At the start of a population, fitness features are scaled using the observed extrema from prior populations. The frozen input goes through one shared encoder, then a separate projection adds its output to the first hidden layer of each variable's MLP. Projections start at zero.

Rollout and behavior scoring reuse a cached projection. Training recomputes the live projection each Adam step on the same frozen input. Teacher-NLL uses it for endpoint likelihoods and fresh-prefix KL. During classifier warmup, the configured warmup actor rule applies. The raw history is updated after training. The history-enabled checkpoint stores the trainable layers, raw history and extrema, optimizer state, and configuration. The baseline runner exports a checkpoint at completion and has no resume flag.

Logs report the number of prior rounds available to the current population, encoder parameter count, and the encoder gradient norm from the final Adam step before gradient clipping.

## Matched QUBO commands

Run in PowerShell from the repository root. Each pair uses one benchmark instance, seed 0 and 5,000 FE.

```powershell
Push-Location baseline/RL-EDA/source_code
try {
    $rleda = @('QUBO','128','5','--instance','1','--nb_instances_test','1','--nb_restarts','1','--budget','5000','--lambda_','10','--nb_train','50','--device','cuda:0','--log-every','1')
    python -u main_rl_eda.py @rleda --seed 0
    python -u main_rl_eda.py @rleda --history-context --seed 0
} finally {
    Pop-Location
}

$teacher = @('--actor-objective','teacher-nll','--transfer-teacher','classifier','--problem','qubo','--n','128','--epistasis','5','--instance','1','--hidden','20','--layers','1','--budget','5000','--batch-size','10','--ppo-epochs','50','--device','cuda:0','--log-every','1')
python -u run.py @teacher --seed 0
python -u run.py @teacher --history-context --seed 0
```
