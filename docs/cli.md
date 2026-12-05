# OLCO CLI

`python run.py --help` lists the same-generation conditional-transfer options.
Use [the relative transfer guide](relative_transfer.md) for the main
configuration. The broader options below describe historical algorithms
available through `python -m legacy.latent.run` and
`python -m legacy.diffusion.run`.

`python run.py --help` is the current full option list. The main entry point
supports continuous-ar, unconditional AR, and masked diffusion. The main policy's
Adam resets once per population.
Structural diagnostics, graph/gate flags,
and the legacy DAG optimizer flags have been removed.
Their historical instructions are archived at [history/cli_dag_legacy.md](history/cli_dag_legacy.md).

| Options | Meaning |
|---|---|
| --problem qubo/nk/nk3/bot/nasbench101; --n; --epistasis | Epistasis selects the QUBO type or NK K. NAS-Bench-101 uses [26 mixed-cardinality variables](nasbench101.md) |
| --bot-k; --bot-modes | BoT block size and number of trap components. See [the BoT benchmark](bot.md) |
| --instance; --instance-path; --instance-seed | Catalog ID, explicit path override, and seed for generated shapes outside the catalog |
| --latent-dim 16 | One fixed-prior Gaussian vector per solution |
| --objective | `continuous-posterior-ppo` and `diffusion-posterior-ppo` select the posterior pilots. Their `-replay` objectives add elite replay. `rl-eda` remains the CLI default |
| --latent-conditioning; --latent-interaction-rank | Continuous latent conditioning. Use `bilinear` with a continuous posterior PPO objective to add a prefix-dependent adapter of rank 4 by default. `linear` preserves the original generator |
| --replay-pool-size; --replay-capacity | Limits for the historical candidate pool and replay view |
| --replay-selection; --replay-topk | `top` takes the highest-fitness entries. `diverse` starts with `--replay-topk` and fills by Hamming distance |
| --replay-batch-size; --replay-latent-candidates; --replay-temperature; --replay-coef | Replay sampling, frozen latent bank and auxiliary loss settings |
| --replay-variant; --replay-ot-eps; --replay-ot-iters | Replay mode and balanced replay Sinkhorn controls. Modes are `baseline`, `latent-off`, `balanced`, `preference-transfer`, `fresh-generation`, `replay-generation`, `both-generation`, and `replay-only` |
| --transfer-weight; --transfer-grad-ratio; --transfer-delta; --transfer-samples | `conditional-transfer` controls for continuous posterior PPO replay. Set samples to zero for exact teacher NLL. See [conditional transfer](continuous_replay.md#conditional-transfer) |
| --policy-arch continuous-ar/ar/masked-diffusion | Generator architecture. Pair unconditional AR with `prior-ppo` and masked diffusion with a diffusion objective |
| --diffusion-steps 16; --attention-heads 4; --ffn-dim 256 | Reveal stages and bidirectional Transformer settings |
| --trajectory-training auto/same/cross/posterior | Generation schedule, independent redraw or posterior MH. Auto selects by objective |
| --posterior-refresh-every 5; --posterior-mh-steps 4 | Updates between posterior refreshes and MH steps per refresh |
| --posterior-pcn-beta 0.3; --posterior-reveal-block 8 | Continuous proposal noise and diffusion block size |
| --ppo-clip 0.2; --ppo-entropy-coef 0; --ppo-uniform-mix 0.02 | Local PPO clip, entropy bonus and probability mixture for the posterior objectives |
| --utility-scale 200; --reward-temperature 200 | Fixed reward scale for path ratio and fitness softmax temperature for weighted ELBO |
| --mi-coef 0 | Optional batch contrastive MI weight, added after fitness rank; requires cross-training none and fixed order |
| --permutation-mode fixed/independent | Natural order (default), or fresh uniform generation/training permutations; independent requires prior/random and refreshes training orders every epoch |
| --cross-training auto/none/prior/low-pop-likelihood/posterior | Auto resolves to none for rl-eda, prior for joint-ratio and posterior for continuous-posterior-ppo |
| --fresh-latent auto/posterior/generation | Continuous posterior PPO fresh context. `generation` skips fresh MH and keeps the selected replay loss. Auto preserves the legacy replay variant's behavior |
| --fresh-ppo-coef | Weight of fresh PPO for continuous preference-transfer or fixed conditional-transfer. Zero trains only when the selected replay loss has valid targets |
| --prior-mode off/empirical/learned | With `--policy-arch ar --objective prior-ppo --latent-dim 0`, use fresh PPO alone, add elite NLL, or distill an online AR prior |
| --prior-coef; --prior-warmup-fe; --prior-capacity | Auxiliary loss weight, evaluated-solution threshold, and maximum unique elites |
| --prior-every; --prior-steps; --prior-batch-size; --prior-samples; --prior-lr | Prior activation and learned-fit interval, fit update count, fit minibatch size, frozen auxiliary panel size, and prior learning rate |
| --latent-candidates 40; --latent-refresh-every 5 | Training bank size and refresh epochs |
| --latent-pairing random/hungarian/lookahead/sinkhorn-soft | Hard matching, finite-step selection, or detached soft coupling after bank selection |
| --ot-eps 0.1; --ot-max-iters 200 | Soft Sinkhorn temperature and iteration limit; residual tolerance 1e-6 |
| --soft-coupling-chunk-size 1 | Bank columns per backward chunk, one optimizer step per epoch |
| --latent-pairing-cost logprob/alignment | Reverse-NLL or projected gradient cost |
| --ratio-reference auto/training/generation | Old denominator for continuous and diffusion posterior PPO. Auto uses training for posterior PPO and generation for RL-EDA |
| --kl-reference auto/training/generation | Old KL context for posterior PPO and RL-EDA. Auto uses training for posterior PPO and generation for RL-EDA |
| --surrogate-clipping auto/on/off | Actor ratio clipping for continuous posterior PPO. Auto enables it for posterior PPO and skips it for RL-EDA |
| --probability-floor 0 | Optional hard probability clamp, e.g. 0.001 |
| --ppo-epochs 50 | Full-batch real Adam updates per population |
| --ppo-kl-coef 1 | KL coefficient |
| --reward auto/rank/raw | Auto uses signed RL-EDA rank. Joint-ratio and diffusion still accept explicit raw; the original RL-EDA surrogate requires rank |
| --hidden; --layers; --embedding-dim | Continuous AR defaults to width 64 and 2 layers. Masked diffusion defaults to width 128 and 3 encoder layers |
| --budget; --batch-size; --lr; --grad-clip | Evaluation and real training controls |
| --lookahead-* | Candidate count/horizon/proxy/gates/selector; see pilot guide |
| --log-every; --save-every; --out | Terminal/text interval, checkpoint interval, exact optional output path |
| --seed; --device; --threads | Randomness and execution |

FE count
includes every generated solution, including duplicates. Matching/probe scoring
adds zero objective queries. Virtual Adam updates are logged separately and do
not increment generator_updates.

CSV stores every population. metrics.txt is the exact CONFIG/TRAIN/DONE mirror
at --log-every; latent refresh details are in latents.jsonl. Continuous metrics
include population_unique_fraction and cumulative duplicate_rate, not DAG stats.

[Full pilot, floor, KL, alignment and finite-step details](continuous_pilot.md).

[Masked diffusion objectives and benchmark commands](masked_diffusion.md).

## Paired benchmark defaults

`run.py` defaults to QUBO128 type 5, instance 1 from RL-EDA, 10,000 FE,
population 10, 50 Adam updates, LR 0.001, KL coefficient 1 and gradient
norm cap 10. A single run defaults to seed 0. The RL-EDA runner defaults to
the same benchmark and one instance/restart. Its historical unclipped gradient
can be reproduced with `--grad-clip 0`.

```powershell
# Instance 1, paired seed list 0–4
python scripts/sweep_continuous.py --objective continuous-posterior-ppo

# Instances 1–5, same seed list
python scripts/sweep_continuous.py --objective continuous-posterior-ppo --instances 1 2 3 4 5
```

Use the same seed and architecture settings in both arms to match backbone
initialization. Summaries record best raw fitness in `best_by_fe` at
1,000, 2,000, 5,000 and 10,000 FE when those milestones are reached.
Weighted ELBO still uses a softmax over its reward signal and has no KL
penalty or entropy bonus. Explicit raw reward and historical entropy/LR flags
can reproduce earlier configurations.

[Posterior PPO objectives and 10,000 FE commands](posterior_ppo.md).

[Continuous posterior PPO with weighted-likelihood replay](continuous_replay.md).
