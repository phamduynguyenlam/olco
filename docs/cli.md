# Complete training CLI reference

Generated from the argparse definitions.

```text
usage: run.py [-h] [--mode MODE] [--checkpoint CHECKPOINT] [--problem PROBLEM]
              [--n N] [--epistasis EPISTASIS] [--instance INSTANCE]
              [--instance-source INSTANCE_SOURCE]
              [--instance-path INSTANCE_PATH] [--instance-seed INSTANCE_SEED]
              [--latent LATENT] [--num-latents NUM_LATENTS]
              [--latent-dim LATENT_DIM] [--estimator ESTIMATOR]
              [--mc-latents MC_LATENTS] [--importance-clip IMPORTANCE_CLIP]
              [--updates-per-batch UPDATES_PER_BATCH] [--hidden HIDDEN]
              [--layers LAYERS] [--embedding-dim EMBEDDING_DIM]
              [--dropout DROPOUT] [--budget BUDGET] [--batch-size BATCH_SIZE]
              [--lr LR] [--baseline BASELINE] [--utility UTILITY]
              [--grad-clip GRAD_CLIP] [--seed SEED] [--device DEVICE]
              [--cache] [--threads THREADS] [--diag-every DIAG_EVERY]
              [--diag-samples DIAG_SAMPLES] [--log-every LOG_EVERY]
              [--save-every SAVE_EVERY] [--out OUT]
              [--diag-batch-size DIAG_BATCH_SIZE]
              [--diag-batches DIAG_BATCHES]
              [--reference-batches REFERENCE_BATCHES] [--diag-seed DIAG_SEED]
              [--diag-baseline DIAG_BASELINE] [--save-gradients]

CLI configuration and validation, performed before model allocation.

options:
  -h, --help            show this help message and exit

Mode:
  --mode MODE           train or diagnose-gradient (paired gradients at one
                        frozen policy) (default: train)
  --checkpoint CHECKPOINT
                        Trusted local checkpoint for diagnose-gradient; saved
                        policy/prior/problem take precedence (default: None)

Problem:
  --problem PROBLEM     qubo, nk, or nk3 (default: qubo)
  --n N                 Number of decision variables (default: 16)
  --epistasis EPISTASIS
                        NK interactions K; RL-EDA QUBO instance type t
                        (default: 2)
  --instance INSTANCE   Instance identifier; RL-EDA QUBO uses 1..10; generated
                        accepts any label (default: 0)
  --instance-source INSTANCE_SOURCE
                        generated, file, or rl-eda (default: generated)
  --instance-path INSTANCE_PATH
                        Instance file/directory; rl-eda QUBO defaults to
                        bundled instances/QUBO (default: None)
  --instance-seed INSTANCE_SEED
                        Benchmark generation base seed, independent of
                        training seed (default: 123)

Latent:
  --latent LATENT       none, categorical, fixed-permutation, random-
                        permutation, continuous (default: none)
  --num-latents NUM_LATENTS
                        Fixed support size K for categorical/fixed-permutation
                        latents (default: 4)
  --latent-dim LATENT_DIM
                        Gaussian latent dimension d (default: 8)

Estimator:
  --estimator ESTIMATOR
                        joint, exact, mc (finite-L biased), cross-is (exact
                        finite proposal marginal) (default: joint)
  --mc-latents MC_LATENTS
                        Independent proposal latent count L (default: 8)
  --importance-clip IMPORTANCE_CLIP
                        Upper full-solution weight cap (biased) (default:
                        None)
  --updates-per-batch UPDATES_PER_BATCH
                        Optimizer steps; >1 requires cross-is (default: 1)

Policy:
  --hidden HIDDEN       Width of each shared autoregressive MLP hidden layer
                        (default: 64)
  --layers LAYERS       Number of MLP hidden layers (default: 2)
  --embedding-dim EMBEDDING_DIM
                        Learned conditioning feature width (default: 16)
  --dropout DROPOUT     Must be zero for consistent conditional likelihoods
                        (default: 0.0)

Training:
  --budget BUDGET       Attempted query budget (including cache hits)
                        (default: 1024)
  --batch-size BATCH_SIZE
                        Solutions queried in each fresh population (default:
                        64)
  --lr LR               Adam learning rate (default: 0.001)
  --baseline BASELINE   ema (previous batches only) or none (default: ema)
  --utility UTILITY     raw, normalized, or rank (latter two change objective)
                        (default: raw)
  --grad-clip GRAD_CLIP
                        Gradient norm cap, 0 disables (default: 10.0)
  --seed SEED           Network initialization and training sampling seed
                        (default: 0)
  --device DEVICE       auto, cpu, cuda, or cuda:index (default: auto)
  --cache               Cache rewards; budget still counts attempted queries
                        (default: False)
  --threads THREADS     PyTorch CPU thread count (default: 1)

Diagnostics:
  --diag-every DIAG_EVERY
                        Diagnostic interval in batches, 0 disables (default:
                        0)
  --diag-samples DIAG_SAMPLES
                        Independent gradient replicates; exact oracle only if
                        D^n <= 4096 (default: 16)
  --log-every LOG_EVERY
                        Terminal interval in batches (CSV always records every
                        batch) (default: 1)
  --save-every SAVE_EVERY
                        Checkpoint interval in batches (default: 10)
  --out OUT             New output directory; existing paths are rejected
                        (default: None)

Frozen gradient comparison:
  --diag-batch-size DIAG_BATCH_SIZE
                        Population size B for each paired diagnostic and MC
                        reference batch (default: 32)
  --diag-batches DIAG_BATCHES
                        Independent paired Joint/Exact gradient batches (at
                        least 2) (default: 200)
  --reference-batches REFERENCE_BATCHES
                        Additional independent exact-marginal MC reference
                        batches on large spaces (at least 2) (default: 2000)
  --diag-seed DIAG_SEED
                        Seed for diagnostic sampling, independent of policy
                        initialization/training seed (default: 0)
  --diag-baseline DIAG_BASELINE
                        Fixed scalar baseline; default is checkpoint baseline
                        or zero for a fresh policy (default: None)
  --save-gradients      Also save paired raw gradient matrices and reference
                        vector to gradient_vectors.npz (default: False)
```
