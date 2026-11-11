# RL-EDA versus OLCO (PPO, 4 epochs)

Comparison source: `runs\dag-sweep-20261109-225829-9332b1`.
The requested alias 'RL-EDA4' was not found locally; this report uses the saved OLCO PPO-4 configuration as an explicit assumption.
RL-EDA upstream commit: `eabe59991cc974290e03cbdbcb69e6f4a17ba2f0`; local patch changes output paths and metadata only.

QUBO n=128, t=5; instance IDs 1,2,3; seeds 0,1,2; 10,000 FE per instance; population 10.
All scores maximize -(2x-1)^T Q (2x-1). RL-EDA output signs are reversed.
The exact upstream JSON hashes and float32 Q matrices match the comparison instances.
Saved comparison best solutions were re-evaluated and reproduce their reported scores.

| Instance | RL-EDA mean ± sample SD | OLCO (PPO, 4 epochs) mean ± sample SD | Comparison − RL-EDA |
|---|---:|---:|---:|
| 1 | 940.00 ± 28.35 | 620.00 ± 64.37 | -320.00 |
| 2 | 979.67 ± 17.24 | 606.33 ± 88.93 | -373.33 |
| 3 | 944.67 ± 18.15 | 658.00 ± 42.76 | -286.67 |

Overall means across 9 runs: RL-EDA=954.78; comparison=628.11; difference=-326.67 (-34.21% relative to RL-EDA).
Comparison wins/ties/losses by matching instance and seed label: 0/0/9.

Only three seeds per instance: descriptive results, not evidence of statistical significance.
Matching seed labels do not imply common random samples between implementations.
Equal FE does not equal compute: RL-EDA uses 50 training steps per generation; the comparison config records its own generator and graph updates.
RL-EDA total wall time: 1673.3s for three batched seeds (3 instances each).
Comparison total recorded wall time: 6695.2s for nine separate runs; timing is not controlled for GPU contention.

Artifacts: comparison_per_run.csv, comparison_per_instance.csv, comparison_learning_curve.csv, comparison.png.
