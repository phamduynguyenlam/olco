"""Reproducible paired sweeps; invoke the single run.py training entry point."""
import argparse
from datetime import datetime
import itertools
from pathlib import Path
import subprocess
import sys
from uuid import uuid4


def commands(args, root):
    for problem, instance, seed, latent in itertools.product(args.problems, args.instances, args.seeds, args.latents):
        counts = args.latent_counts if latent in ("categorical", "fixed-permutation") else [1]
        dims = args.latent_dims if latent == "continuous" else [1]
        for count, dim, estimator in itertools.product(counts, dims, args.estimators):
            if latent in ("random-permutation", "continuous") and estimator == "exact":
                continue
            samples = args.mc_latents if estimator == "mc" or (estimator == "cross-is" and latent in ("random-permutation", "continuous")) else [1]
            for L in samples:
                name = f"{problem}-n{args.n}-k{args.epistasis}-{latent}-c{count}-d{dim}-{estimator}-L{L}-i{instance}-s{seed}"
                command = [sys.executable, str(Path(__file__).resolve().parents[1] / "run.py"),
                           "--problem", problem, "--n", str(args.n), "--epistasis", str(args.epistasis),
                           "--instance", str(instance), "--instance-seed", str(args.instance_seed),
                           "--seed", str(seed), "--latent", latent, "--num-latents", str(count),
                           "--latent-dim", str(dim), "--estimator", estimator, "--mc-latents", str(L),
                           "--budget", str(args.budget), "--batch-size", str(args.batch_size),
                           "--hidden", str(args.hidden), "--layers", str(args.layers),
                           "--device", args.device, "--diag-every", str(args.diag_every),
                           "--diag-samples", str(args.diag_samples), "--out", str(root / name)]
                yield command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--problems", nargs="+", default=["qubo", "nk", "nk3"], choices=["qubo", "nk", "nk3"])
    p.add_argument("--latents", nargs="+", default=["none", "categorical", "fixed-permutation", "random-permutation", "continuous"])
    p.add_argument("--estimators", nargs="+", default=["joint", "exact", "mc", "cross-is"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--instances", nargs="+", default=["0", "1", "2"])
    p.add_argument("--latent-counts", nargs="+", type=int, default=[2, 4, 8])
    p.add_argument("--latent-dims", nargs="+", type=int, default=[2, 8])
    p.add_argument("--mc-latents", nargs="+", type=int, default=[1, 8, 32])
    for name, default in [("n", 16), ("epistasis", 2), ("instance-seed", 123), ("budget", 4096),
                          ("batch-size", 64), ("hidden", 64), ("layers", 2), ("diag-every", 0), ("diag-samples", 16)]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path)
    p.add_argument("--dry-run", action="store_true", help="Print commands without creating directories or launching training")
    args = p.parse_args()
    root = args.out or Path("runs") / f"phase1-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=False)
    for command in commands(args, root):
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
