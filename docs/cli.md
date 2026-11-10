# Complete DAG-residual CLI reference

Generated from argparse; every extra diagnostic/chunking/reduction option is explained below.

```text
usage: main_olco.py [-h] [--mode MODE] [--checkpoint CHECKPOINT] [--problem PROBLEM]
              [--n N] [--epistasis EPISTASIS] [--instance INSTANCE]
              [--instance-source INSTANCE_SOURCE]
              [--instance-path INSTANCE_PATH] [--instance-seed INSTANCE_SEED]
              [--optimizer OPTIMIZER] [--policy-mode POLICY_MODE]
              [--graph-mode GRAPH_MODE] [--graph-edge-prob GRAPH_EDGE_PROB]
              [--graph-lr GRAPH_LR]
              [--graph-sparsity-coef GRAPH_SPARSITY_COEF]
              [--graph-entropy-coef GRAPH_ENTROPY_COEF]
              [--order-mode ORDER_MODE] [--beta-mode BETA_MODE]
              [--beta-init BETA_INIT] [--beta-fixed BETA_FIXED]
              [--beta-penalty BETA_PENALTY] [--residual-bound RESIDUAL_BOUND]
              [--ppo-clip PPO_CLIP] [--ppo-epochs PPO_EPOCHS]
              [--ppo-minibatch-size PPO_MINIBATCH_SIZE]
              [--ppo-reduction PPO_REDUCTION] [--hidden HIDDEN]
              [--layers LAYERS] [--embedding-dim EMBEDDING_DIM]
              [--likelihood-chunk-size LIKELIHOOD_CHUNK_SIZE]
              [--budget BUDGET] [--batch-size BATCH_SIZE] [--lr LR]
              [--baseline BASELINE] [--utility UTILITY]
              [--grad-clip GRAD_CLIP] [--seed SEED] [--device DEVICE]
              [--diag-every DIAG_EVERY] [--diag-samples DIAG_SAMPLES]
              [--diag-structures DIAG_STRUCTURES] [--log-every LOG_EVERY]
              [--save-every SAVE_EVERY] [--out OUT] [--cache]
              [--threads THREADS]

Online random-permutation sparse-DAG policy with a bounded dense residual.

options:
  -h, --help            show this help message and exit
  --mode MODE           train or frozen checkpoint diagnose-structure
                        (default: train)
  --checkpoint CHECKPOINT
                        Trusted DAG-residual checkpoint; training never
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
  --policy-mode POLICY_MODE
                        hybrid, sparse-only, or dense-only (default: hybrid)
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
                        learned, fixed, or zero (hybrid only) (default:
                        learned)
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
  --hidden HIDDEN       Branch MLP hidden width (default: 64)
  --layers LAYERS       Branch MLP hidden layer count (default: 2)
  --embedding-dim EMBEDDING_DIM
                        Variable embedding width in each branch (default: 16)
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
                        Terminal interval in populations; CSV always logs
                        every population (default: 1)
  --save-every SAVE_EVERY
                        Checkpoint interval in populations (default: 10)
  --out OUT             New output directory; existing directories are
                        rejected (default: None)
  --cache               Cache objectives but retain attempted-query stopping
                        budget (default: False)
  --threads THREADS     PyTorch CPU thread count (default: 1)
```
