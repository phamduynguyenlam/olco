# Best-of-Traps

BoT maximizes the best score across several concatenated traps. Each component
has its own target bitstring and permutation of variables. A block with all
k bits matched scores k. A block with u < k matches scores k - 1 - u.
The maximum raw fitness is n, attained by each stored target.

The bundled instances use n=80, k=5, instance 0, and instance seed 123.
The M=1,2,4,8 files share their leading components. Use the same JSON file for
both runners. The policy seed is independent of the instance seed.

```powershell
python scripts/generate_bot.py --n 80 --bot-k 5 --bot-modes 4 --instance 0 --instance-seed 123
```

Run from the repo root in PowerShell. Change both `--bot-modes` and the file
name when switching the number of components.

```powershell
$instanceFile = 'instances/BoT/bot_n80_k5_m4_i0.json'

python -u run.py --problem bot --n 80 --bot-k 5 --bot-modes 4 --instance-source file --instance-path $instanceFile --instance 0 --policy-arch ar --objective prior-ppo --latent-dim 0 --prior-mode learned --prior-coef 0.1 --ppo-uniform-mix 0.005 --device cuda:0 --seed 0

python -u baseline/RL-EDA/source_code/main_rl_eda.py BOT 80 5 --instance-path $instanceFile --bot-k 5 --bot-modes 4 --train-pairing independent --nh 64 --numberHiddenLayersG 1 --lambda_ 10 --nb_train 50 --budget 10000 --nb_instances_test 1 --nb_restarts 1 --replay-coef 0 --grad-clip 10 --device cuda:0 --seed 0
```

The RL-EDA runner accepts an instance directory and an optional
`--instance` starting index for batched instances. Its fixed population
size requires the budget to be a multiple of `--lambda_`.

Each evaluated bitstring uses one FE, including duplicates. The oracle reports
raw fitness to the optimizer. Logs also report `best_normalized`, exact target
coverage, and the FE at which the first or final target was found. Coverage
counts distinct evaluated bitstrings that equal stored targets. For batched
RL-EDA runs, `per_run_metrics.csv` reports coverage per instance and restart.
The aggregate averages coverage counts and ratios, reports the earliest first
hit, and reports the last completion FE once every run has found all targets.
