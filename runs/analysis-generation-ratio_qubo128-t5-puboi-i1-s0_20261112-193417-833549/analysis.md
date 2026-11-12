# Latest run: generation-context denominator

Completed QUBO128, PUBOi type 5, instance 1, seed 0, 10.000 FE, 50.000 updates, population 10, rank/no baseline, reset Adam, prior cross-training and KL=1. Metadata confirms ppo_ratio_reference=generation and ppo_kl_reference=training.

## Results

Best 914; final population mean 913.60. The last 100 population means average 906.53 with sample standard deviation 7.07. Final best first appears at FE 9230. Best at FE 500/1000/1500/2000/2780/3000/5000/8000/10000 is 678/776/844/888/898/898/906/912/914.

All active optimization metrics in CSV are finite. Some legacy/MH columns are intentionally blank/NA and are not numerical failures. Maximum logged pre-clip population-average gradient norm is 0.12254; no population-average norm exceeds 10. Median exact KL is 0.00015991; maximum 0.01968. Old prior mode with a training-context denominator crashed after FE 2830, with norms around 1e16. On the equal-FE cutoff 2780, the new run has best 898 versus 742 for the aborted variant. This run provides evidence of practical numerical stability after the denominator change, not a guarantee for all seeds/problems.

## Comparison at 10000 FE

| Configuration | Best | Mean of last 100 population means |
|---|---:|---:|
| Prior, generation denominator, rank, 50 epochs, KL=1 | 914 | 906.53 |
| Posterior, training denominator, rank, 50 epochs, KL=1 | 748 | 486.62 |
| None, rank, 50 epochs, KL=1 | 638 | 374.64 |
| None, rank, 50 epochs, KL=0.1 | 780 | 384.37 |
| None, raw, 4 epochs, KL=0 (context only) | 822 | 815.07 |

Latest best is 166 above posterior (+22.19%) and 92 above the historical raw/4-epoch run (+11.19%). The latter changes reward, Adam and KL as well; posterior differs from the new method in both sampling and ratio reference. Thus these results rank the observed algorithm configurations, not isolated sampler effects or statistically established superiority.

RL-EDA seed 0 instance 1: 50 epochs best 950 (latest RL-DAG gap 36, 3.79% of 950); 4 epochs best 918 (gap 4), but that row changes the update budget. RL-EDA 50-epoch seed-0 data are in runs/rl-eda-qubo128-t5-3x3-20261110/results.json; its 4-epoch per-instance result is in baseline/RL-EDA/source_code/results/results_Multivariate-RL-EDA/RL-EDA/QUBO/128/5/rl-eda_qubo128-t5-puboi-i1to3-s0-r1_20261111-112633-571072/summary.json. Scores use the common maximizing convention.

## Exploration and convergence

There are only 3206 unique solutions among 10000 attempted queries: 6794 repeats (67.94%). No cache is used, so repeated queries still count as objective evaluations. After FE 5000, only 559 further unique solutions appear in 5000 queries, while best improves from 906 to 914. The last 100 populations have mean Hamming diversity 0.00525 and mean conditional entropy 0.01216: sampling is strongly concentrated around a good region. This is effective exploitation in this run but may limit further progress. It does not prove global optimality or failure to use latent information.

Training latent structures remain broad: median normalized Kendall distance 0.49991 and median DAG Hamming count 792.8. Diverse latent assignments can coexist with a concentrated solution distribution; structure coverage must not be equated with solution diversity. The sparse branch remains active (mean gamma around 0.558 in the last 100 populations, correction/dense norm ratio around 0.359).

Recorded time is 764.52 seconds (12.74 minutes) including final checkpoint work. Historical run times were measured in separate sessions and cannot isolate speed improvements from hardware/load variation.

## Next experiment

First repeat this exact generation-reference prior configuration on seed 1/2 of instance 1, then evaluate instances 2/3. The current improvement is promising but based on one instance/seed. If dissecting the algorithm, hold the denominator reference fixed when comparing latent sampling modes; prior vs posterior currently changes both. Only after reproducibility is established should exploration regularization/restarts or epoch reductions be assessed as separate ablations.

No training or objective evaluations were added for this analysis. Source files were preserved and verified by SHA-256. See comparison.png/pdf, comparison.csv, fe_checkpoints.csv, summary.json and input_hashes.json.
