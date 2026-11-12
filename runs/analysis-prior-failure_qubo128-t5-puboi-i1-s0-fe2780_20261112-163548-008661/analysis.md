# Prior run: numerical failure and interim assessment through FE 2780

The pasted traceback stops at clip_grad_norm_(error_if_nonfinite=True): the global L2 gradient norm is Inf/NaN. This can reflect nonfinite gradient entries OR overflow while reducing otherwise finite entries; the traceback alone cannot distinguish them. It does not report an objective, filesystem, checkpoint, or CUDA-memory error. Do not disable this guard to treat the run as successful.

## Timeline

CSV has 283 successful population rows, ending at FE 2830. The next population update fails before its TRAIN row is saved. There is no summary.json. Analysis below deliberately uses only the first 278 rows (FE <=2780).

At FE 2780: best 742; mean reward 369.6; elapsed 210.90 seconds; pre-clip mean gradient norm 5.79037e11; selected-action proxy KL 16149.8; exact KL 0.190908. Gradient norm first exceeds 10 at FE 1590, 1e3 at FE 1840, and 1e6/1e10 at FE 2080. Maximum logged pre-clip norm through FE 2780 is 1.78507e16. grad_norm is averaged across generator updates before clipping; finite updates can still be clipped to the configured cap 10. A nonfinite total norm stops the update.

Best 742 was already reached at FE 1470. At FE 500/1000/1500/2000/2500/2780, best is 616/678/742/742/742/742, while mean reward is 523.4/623.4/638.4/515.0/404.4/369.6. This is rapid early improvement followed by a plateau and deteriorating sampled quality, not continued improvement to FE 2780.

## Matched-FE comparison

| Configuration | Best at FE 2780 | Mean reward over latest 50 populations |
|---|---:|---:|
| Prior, rank, KL=1, 50 epochs | 742 | 415.44 |
| Posterior, rank, KL=1, 50 epochs | 714 | 486.58 |
| None, rank, KL=1, 50 epochs | 586 | 373.94 |
| None, rank, KL=0.1, 50 epochs | 728 | 368.67 |
| None, raw, KL=0, 4 epochs (context only) | 752 | 688.91 |

Prior has a competitive early best but is numerically unstable and has weaker recent population quality than posterior. A crashed partial run cannot be declared better over the full 10000-FE budget. The raw/4-epoch row changes other settings and is contextual, not an isolated prior ablation.

## Likely mechanism, supported by a read-only checkpoint probe

Prior mode independently assigns new latent structures to solutions sampled under different generation structures. Even with the correct frozen teacher-forced denominator, an observed action can have extremely small old probability in a newly assigned context. Over 50 optimizer epochs, a change in that small denominator's action probability can produce a huge ratio exp(logp_new-logp_old).

PPO clipping is not a hard cap on every ratio or gradient. With negative advantage A and r>1+epsilon, min(r*A, clip(r)*A) selects r*A, leaving the adverse branch unbounded. The intended heuristic mode introduces no joint-structure importance correction.

Exact old||new categorical KL weights actions by old probabilities, so a rare old action's probability can increase by an enormous ratio without a comparably enormous full-distribution KL. The logged selected-action proxy r-1-log(r) is not a reliable KL estimator under independent prior relabeling because the reassigned actions are not sampled from q_old at those new contexts. Its large value remains an alarm for extreme ratios; it must not be confused with exact KL.

The saved checkpoint at FE 2800 contains finite model weights and Adam states. A separate read-only probe sampled 10 solutions from that checkpoint, then evaluated the same solutions under 10 fresh prior structure batches; it made ZERO objective calls and ZERO optimizer updates. On generation contexts, minimum selected-action log probability was -0.640. On independent contexts, the minimum was -76.283 (probability around 7e-34); 21.13% of evaluated selected actions had log probability below -20 and 15.61% below -40. This supports the denominator-mismatch mechanism. These are diagnostic samples, not a replay of the failed batch; max log-ratios and exact offending gradients were not saved.

Normalized Kendall median through FE 2780 is 0.50010 and changed fractions are one: new permutations cover broad distances, unlike only local perturbations. Coverage is working; it does not ensure numerical stability or unbiasedness of this heuristic objective.

Conditional entropy over the last 50 generation-context measurements averages 0.0080, while population Hamming averages 0.3163. This can coexist when different latent structures induce different near-deterministic conditionals; low conditional entropy alone does not prove collapse of the marginal solution distribution.

## Next checks

Keep the nonfinite guard. Before trying another full run, log extreme log-ratios, minimum selected old probabilities and the gradient norm per epoch on a small prior-mode verification. Fewer epochs or lower learning rate can be tried as separate stabilizing ablations, but do not remove the independent-context mismatch. A hard log-ratio cap, changed denominator floor or alternative objective would alter the requested estimator and must be labeled as a separate algorithmic variant rather than silently added.

Checkpoint FE 2800 is readable for frozen diagnostics; it is not proof of healthy learning and the current training CLI does not resume checkpoints. No algorithm code or research logs were modified. Input SHA-256 hashes are retained in input_hashes.json.
