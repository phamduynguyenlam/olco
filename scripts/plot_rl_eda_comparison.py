"""Plot the saved comparison CSV without importing the training libraries."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    with (args.dir / "comparison_learning_curve.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(7, 4))
    fe = [int(row["fe"]) for row in rows]
    ax.plot(fe, [float(row["rl_eda_mean"]) for row in rows], label="RL-EDA (50 training steps)")
    ax.plot(fe, [float(row["comparison_mean"]) for row in rows], label=args.label)
    ax.set(xlabel="Objective evaluations per instance", ylabel="Mean best fitness (higher is better)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.dir / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
