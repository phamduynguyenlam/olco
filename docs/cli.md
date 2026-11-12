# OLCO CLI (PV-DAG v2)

`run.py` and `main_olco.py` accept the same options. Defaults are generated from the parser. Existing PPO, reward, graph, FE, and legacy beta flags retain their meanings.

`--cross-training auto` resolves to `posterior` for `pervar-dag` with PPO, and
`none` for `shared-v1`, `pervar-legacy`, or REINFORCE. Config/checkpoint files
store the resolved mode. Explicit modes are `--cross-training posterior` and
`--cross-training none`; posterior requires PPO.

Posterior proposals per solution **before each PPO epoch**:

| Flag | Default |
|---|---:|
| `--posterior-perm-moves` | 4 |
| `--posterior-dag-moves` | 2 |
| `--posterior-dag-block-size` | 64 |
| `--posterior-global-moves` | 1 |

Move counts may be zero; block size must be positive and is capped at the
number of eligible edges. Set DAG/global counts to zero for permutation-only,
or permutation/global counts to zero for DAG-only. Likelihoods use frozen
behavior policy and prior; old full categorical distributions are recomputed
on the relabeled contexts, not copied from the original structures. Graph
updates still use the generation structures. No extra objective FE are used.
KL defaults to **1.0**, retaining the current setting; PPO defaults to 4 epochs.
All flags are also accepted by `scripts/sweep_phase1.py`.

`--reward raw` (default) preserves the current `--utility` and `--baseline`
pipeline. `--reward rank` sorts the current population by ascending fitness and
assigns `linspace(-1,1,B)`, then restores the original sample order. It uses no
EMA baseline, even when `--baseline ema` was supplied; CONFIG logs show the
effective baseline. It requires the default `--utility raw`. This is distinct
from legacy `--utility rank`, whose weights use a different scale/tie rule.
Ties follow `torch.sort` order, as in RL-EDA; a singleton batch receives -1.
Only training weights change: objective evaluations, best and mean reward logs
continue to use original fitness values. Sweeps also accept `--reward`.

`--adam-state reset` (default) creates fresh generator Adam state once before
each population update, retaining policy parameters and sharing optimizer state
within its epochs/minibatches. `--adam-state persistent` keeps the previous
behavior. Graph optimizer state is unchanged. Old checkpoints without this
field are interpreted as `persistent`.

PPO adds `--ppo-kl-coef 1.0` by default: the exact categorical
`KL(q_old || q_current)` is summed over actions and averaged over the `B*n`
rollout decision contexts, independently of `--ppo-reduction`. Old distributions
are detached snapshots retained across all PPO epochs and minibatches. Set
`--ppo-kl-coef 0` for the previous PPO loss. REINFORCE is unchanged.
`ppo_exact_kl` and `ppo_kl_penalty` are logged in CSV and terminal/metrics.txt;
`ppo_kl` remains the existing sampled-action approximation. No extra objective
evaluations are needed. Historical checkpoints without the coefficient load as zero.

```text
usage: run.py [-h] [--mode MODE] [--checkpoint CHECKPOINT] [--problem PROBLEM]
              [--n N] [--epistasis EPISTASIS] [--instance INSTANCE]
              [--instance-source INSTANCE_SOURCE]
              [--instance-path INSTANCE_PATH] [--instance-seed INSTANCE_SEED]
              [--optimizer OPTIMIZER] [--adam-state ADAM_STATE] [--policy-arch POLICY_ARCH]
              [--policy-mode POLICY_MODE] [--dense-hidden DENSE_HIDDEN]
              [--sparse-hidden SPARSE_HIDDEN] [--pervar-layers PERVAR_LAYERS]
              [--gamma-mode GAMMA_MODE] [--gamma-init GAMMA_INIT]
              [--gamma-fixed GAMMA_FIXED] [--gamma-penalty GAMMA_PENALTY]
              [--sparse-bound SPARSE_BOUND]
              [--legacy-encoding LEGACY_ENCODING] [--graph-mode GRAPH_MODE]
              [--graph-edge-prob GRAPH_EDGE_PROB] [--graph-lr GRAPH_LR]
              [--graph-sparsity-coef GRAPH_SPARSITY_COEF]
              [--graph-entropy-coef GRAPH_ENTROPY_COEF]
              [--order-mode ORDER_MODE] [--beta-mode BETA_MODE]
              [--beta-init BETA_INIT] [--beta-fixed BETA_FIXED]
              [--beta-penalty BETA_PENALTY] [--residual-bound RESIDUAL_BOUND]
              [--ppo-clip PPO_CLIP] [--ppo-kl-coef PPO_KL_COEF] [--ppo-epochs PPO_EPOCHS]
              [--ppo-minibatch-size PPO_MINIBATCH_SIZE]
              [--ppo-reduction PPO_REDUCTION] [--hidden HIDDEN]
              [--layers LAYERS] [--embedding-dim EMBEDDING_DIM]
              [--likelihood-chunk-size LIKELIHOOD_CHUNK_SIZE]
              [--budget BUDGET] [--batch-size BATCH_SIZE] [--lr LR]
              [--baseline BASELINE] [--reward REWARD] [--utility UTILITY]
              [--grad-clip GRAD_CLIP] [--seed SEED] [--device DEVICE]
              [--diag-every DIAG_EVERY] [--diag-samples DIAG_SAMPLES]
              [--diag-structures DIAG_STRUCTURES] [--log-every LOG_EVERY]
              [--save-every SAVE_EVERY] [--out OUT] [--cache]
              [--threads THREADS]

PV-DAG v2: per-variable dense backbone and gated sparse DAG correction.

options:
  -h, --help            show this help message and exit
  --mode MODE           train or frozen checkpoint diagnose-structure
                        (default: train)
  --checkpoint CHECKPOINT
                        Trusted versioned OLCO checkpoint; training never
                        resumes/pretrains (default: None)
  --problem PROBLEM     qubo, nk, or nk3 (default: qubo)
  --n N                 Number of variables (default: 16)
  --epistasis EPISTASIS
                        NK epistasis K; RL-EDA QUBO type t (default: 2)
  --instance INSTANCE   Generated instance label; RL-EDA QUBO IDs 1..10
                        (default: 0)
  --instance-source INSTANCE_SOURCE
                        generated, file, or rl-eda (default: generated)
  --instance-path INSTANCE_PATH
                        Local instance file/directory; rl-eda QUBO defaults to
                        instances/QUBO (default: None)
  --instance-seed INSTANCE_SEED
                        Benchmark seed independent of training seed (default:
                        123)
  --optimizer OPTIMIZER
                        ppo (per-variable surrogate) or reinforce (joint PG)
                        (default: ppo)
  --policy-arch POLICY_ARCH
                        pervar-dag (PV-DAG v2 default), pervar-legacy, or
                        shared-v1 (default: pervar-dag)
  --policy-mode POLICY_MODE
                        hybrid, sparse-only, or dense-only (default: hybrid)
  --dense-hidden DENSE_HIDDEN
                        PV-DAG dense hidden width (legacy uses --hidden)
                        (default: 20)
  --sparse-hidden SPARSE_HIDDEN
                        PV-DAG sparse hidden width (legacy uses --hidden)
                        (default: 8)
  --pervar-layers PERVAR_LAYERS
                        PV-DAG hidden-layer count (legacy uses --layers)
                        (default: 2)
  --gamma-mode GAMMA_MODE
                        PV-DAG per-variable gate: learned, fixed, or zero
                        (default: learned)
  --gamma-init GAMMA_INIT
                        Initial PV-DAG sigmoid gate in learned mode (default:
                        0.5)
  --gamma-fixed GAMMA_FIXED
                        Constant PV-DAG gate in fixed mode (default: 0.5)
  --gamma-penalty GAMMA_PENALTY
                        Penalty on PV-DAG gamma gates; defaults to zero
                        (default: 0.0)
  --sparse-bound SPARSE_BOUND
                        PV-DAG hybrid sparse correction bound; dense logits
                        remain unbounded (default: 2.0)
  --legacy-encoding LEGACY_ENCODING
                        pervar-legacy inputs: matched-v1 or masked; masked
                        changes the encoding ablation (default: matched-v1)
  --graph-mode GRAPH_MODE
                        fixed or learned Bernoulli DAG prior (default: fixed)
  --graph-edge-prob GRAPH_EDGE_PROB
                        Initial/fixed probability for each eligible directed
                        edge (default: 0.05)
  --graph-lr GRAPH_LR   Separate graph Adam learning rate (default: 0.001)
  --graph-sparsity-coef GRAPH_SPARSITY_COEF
                        Penalty on exact expected graph edge count (default:
                        0.0)
  --graph-entropy-coef GRAPH_ENTROPY_COEF
                        Bonus on expected conditional graph entropy (default:
                        0.0)
  --order-mode ORDER_MODE
                        random per-candidate permutation, or fixed natural-
                        order ablation (default: random)
  --beta-mode BETA_MODE
                        Legacy-combiner beta gate: learned, fixed, or zero
                        (hybrid only) (default: learned)
  --beta-init BETA_INIT
                        Initial per-variable sigmoid gate in learned mode
                        (default: 0.1)
  --beta-fixed BETA_FIXED
                        Per-variable constant gate for fixed-beta ablation
                        (default: 0.1)
  --beta-penalty BETA_PENALTY
                        Penalty coefficient on sum of effective beta gates
                        (default: 0.0)
  --residual-bound RESIDUAL_BOUND
                        Dense logits bounded by c*tanh(.) (default: 2.0)
  --ppo-clip PPO_CLIP   Per-decision ratio clipping epsilon (default: 0.2)
  --ppo-epochs PPO_EPOCHS
                        Generator epochs per fresh population (PPO only)
                        (default: 4)
  --ppo-minibatch-size PPO_MINIBATCH_SIZE
                        Generator minibatch size; keeps old rollout
                        structures/contexts (default: 32)
  --ppo-reduction PPO_REDUCTION
                        mean over decisions or sum then population mean
                        (default: mean)
  --hidden HIDDEN       Legacy-combiner branch MLP hidden width (default: 64)
  --layers LAYERS       Legacy-combiner MLP hidden layer count (default: 2)
  --embedding-dim EMBEDDING_DIM
                        Legacy target embedding width in each branch (default:
                        16)
  --likelihood-chunk-size LIKELIHOOD_CHUNK_SIZE
                        Maximum solution/structure pairs per likelihood
                        evaluation chunk (default: 128)
  --budget BUDGET       Attempted queries including duplicate samples and
                        cache hits (default: 1024)
  --batch-size BATCH_SIZE
                        Fresh solutions per population (default: 32)
  --lr LR               Generator Adam learning rate (default: 0.001)
  --baseline BASELINE   ema of PREVIOUS populations, or none (default: ema)
  --utility UTILITY     raw, normalized, or rank (last two are alternative
                        surrogates) (default: raw)
  --grad-clip GRAD_CLIP
                        Gradient norm cap for each optimizer; 0 disables
                        (default: 10.0)
  --seed SEED           Initialization and sampling seed (default: 0)
  --device DEVICE       auto, cpu, cuda, or cuda:index (default: auto)
  --diag-every DIAG_EVERY
                        Extra structural diagnostics every N populations; 0
                        disables (default: 0)
  --diag-samples DIAG_SAMPLES
                        Samples per fixed structure in standalone diagnostics
                        (default: 16)
  --diag-structures DIAG_STRUCTURES
                        Number of alternative structures in diagnostics
                        (default: 8)
  --log-every LOG_EVERY
                        Terminal and metrics.txt interval in populations; CSV
                        always logs every population (default: 1)
  --save-every SAVE_EVERY
                        Checkpoint interval in populations (default: 10)
  --out OUT             Exact output path override; omit for
                        algorithm_problem_start-time naming; existing
                        directories are rejected (default: None)
  --cache               Cache objectives but retain attempted-query stopping
                        budget (default: False)
  --threads THREADS     PyTorch CPU thread count (default: 1)
```
