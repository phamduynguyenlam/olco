# Filtered training bank: Hungarian versus random matching

QUBO128 type 5, PUBOi instance 1, seeds 1/2/3. All runs completed 10,000 FE, B=10, M=40, 50 Adam updates/population, refresh every 5 epochs, low-pop-likelihood filter and reverse NLL cost. Only solver and start time differ within a paired seed. All 10,000 candidate-bank hashes match within each pair; all recorded assignments are valid.

| Seed | Random best | Hungarian best | Paired difference | Random first-best FE | Hungarian first-best FE |
|---|---:|---:|---:|---:|---:|
| 1 | 866 | 944 | +78 | 5000 | 3770 |
| 2 | 920 | 896 | -24 | 3290 | 4340 |
| 3 | 946 | 928 | -18 | 2530 | 2390 |

| Metric | Random | Hungarian |
|---|---:|---:|
| Final best (mean +/- sample SD) | 910.67 +/- 40.81 | 922.67 +/- 24.44 |
| Last 100 populations mean reward | 903.56 +/- 46.88 | 916.89 +/- 25.32 |
| Mean best-so-far over logged FE | 858.45 +/- 37.52 | 870.49 +/- 22.69 |
| Elapsed seconds | 1044.86 +/- 272.41 | 938.70 +/- 69.21 |

Hungarian improves mean final best by 12 but wins only 1/3 paired seeds (+78, -24, -18). Three seeds do not establish a reliable search improvement. First-best FE refers to each run's own final best, not a common fitness target.

Elapsed time is observational: random seed 1 takes 1359.39 s versus 883.91/891.29 s for random seeds 2/3. Hungarian is slower for seeds 2/3, so the lower overall mean elapsed does not establish a solver speed advantage.

Both variants filter the bank: these comparisons isolate matching conditional on filtering, not the benefit of filtering versus no filtering. Candidate scores diverge as populations diverge, even though candidate orders remain paired. Duplication rates are not recorded and cannot be inferred from reward concentration alone.

Per-run metrics and source paths are in comparison.csv; sources.json records hashes of the config, metrics and summary inputs.
