# Continuous OLCO CLI

`python run.py --help` is the current full option list. The main entry point
supports continuous-ar and masked diffusion. Adam resets once per population.
`--mode train` is retained. Structural diagnostics, graph/gate flags,
posterior MH, PPO/REINFORCE and minibatch/reduction flags have been removed.
Their historical instructions are archived at [history/cli_dag_legacy.md](history/cli_dag_legacy.md).

| Options | Meaning |
|---|---|
| --problem qubo or nk; --n; --epistasis | Binary benchmark; QUBO type / NK K |
| --instance-source; --instance; --instance-path; --instance-seed | Existing benchmark loaders |
| --latent-dim 16 | One fixed-prior Gaussian vector per solution |
| --objective rl-eda/joint-ratio/diffusion-path-ratio/diffusion-weighted-elbo | Per-bit RL-EDA (default), continuous joint ratio, or one of the two diffusion objectives |
| --policy-arch continuous-ar/masked-diffusion | Generator architecture. Pair masked diffusion with a diffusion objective |
| --diffusion-steps 16; --attention-heads 4; --ffn-dim 128 | Reveal stages and bidirectional Transformer settings |
| --trajectory-training same/cross; --trajectory-refresh-every 5 | Reuse the generation schedule or draw a fresh schedule for the evaluated endpoint |
| --utility-scale 200; --reward-temperature 200 | Fixed reward scale for path ratio and fitness softmax temperature for weighted ELBO |
| --mi-coef 0 | Optional batch contrastive MI weight, added after fitness rank; requires cross-training none and fixed order |
| --permutation-mode fixed/independent | Natural order (default), or fresh uniform generation/training permutations; independent requires prior/random and refreshes training orders every epoch |
| --cross-training auto/none/prior/low-pop-likelihood | Auto resolves to none for rl-eda and prior for joint-ratio |
| --latent-candidates 40; --latent-refresh-every 5 | Training bank size and refresh epochs |
| --latent-pairing random/hungarian/lookahead/sinkhorn-soft | Hard matching, finite-step selection, or detached soft coupling after bank selection |
| --ot-eps 0.1; --ot-max-iters 200 | Soft Sinkhorn temperature and iteration limit; residual tolerance 1e-6 |
| --soft-coupling-chunk-size 1 | Bank columns per backward chunk, one optimizer step per epoch |
| --latent-pairing-cost logprob/alignment | Reverse-NLL or projected gradient cost |
| --kl-reference generation/training | Old-policy KL context for rl-eda. Joint-ratio uses training |
| --probability-floor 0 | Optional hard probability clamp, e.g. 0.001 |
| --ppo-epochs 4 | Retained CLI name; full-batch real Adam updates; specify 50 for research |
| --ppo-kl-coef 1 | KL coefficient |
| --reward auto/rank/raw | Signed rank for rl-eda, history-standardized raw fitness for joint-ratio |
| --hidden; --layers; --embedding-dim | Shared masked MLP sizes |
| --budget; --batch-size; --lr; --grad-clip | Evaluation and real training controls |
| --lookahead-* | Candidate count/horizon/proxy/gates/selector; see pilot guide |
| --log-every; --save-every; --out | Terminal/text interval, checkpoint interval, exact optional output path |
| --seed; --device; --threads | Randomness and execution |

Caching remains disabled for continuous training: --cache is rejected. FE count
includes every generated solution, including duplicates. Matching/probe scoring
adds zero objective queries. Virtual Adam updates are logged separately and do
not increment generator_updates.

CSV stores every population. metrics.txt is the exact CONFIG/TRAIN/DONE mirror
at --log-every; latent refresh details are in latents.jsonl. Continuous metrics
include population_unique_fraction and cumulative duplicate_rate, not DAG stats.

[Full pilot, floor, KL, alignment and finite-step details](continuous_pilot.md).

[Masked diffusion objectives and 5,000 FE commands](masked_diffusion.md).
