"""Read saved logs, export comparisons and plots; never invoke training."""
import csv
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
NAMES = {"PPO 4 epochs": "pvdag-main",
         "PPO 50 epochs": "olco-pervar-dag_qubo128-t5-puboi-i1-s0_20261110-223547-386390"}
CHECKPOINTS = [100, 500, 1000, 2000, 3000, 5000, 7000, 10000]


def main():
    runs, comparison, statistics_rows, hashes = {}, [], {}, {}
    selected = ["fe", "best", "mean_reward", "population_hamming", "policy_entropy", "mean_gamma",
                "dense_logit_std", "sparse_correction_std", "correction_to_dense_ratio", "delta_graph",
                "ppo_kl", "ppo_clip_fraction", "policy_loss", "graph_loss", "grad_norm", "dense_grad_norm", "sparse_grad_norm", "gamma_grad_norm",
                "duplicate_rate", "generator_updates", "elapsed"]
    for label, name in NAMES.items():
        directory = ROOT / "runs" / name
        config = json.loads((directory / "config.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        with (directory / "metrics.csv").open() as stream:
            raw = list(csv.DictReader(stream))
        rows = [{key: float(row[key]) for key in selected} for row in raw]
        runs[label] = rows
        for row in rows:
            if int(row["fe"]) in CHECKPOINTS:
                comparison.append({"method": label, **row})
        for filename in ("config.json", "metrics.csv", "summary.json", "checkpoint.pt"):
            path = directory / filename
            hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        last_change, best = None, -np.inf
        for row in rows:
            if row["best"] > best:
                last_change, best = int(row["fe"]), row["best"]
        kl = sorted(row["ppo_kl"] for row in rows)
        statistics_rows[label] = {
            "config": {key: config[key] for key in ("policy_arch", "n", "epistasis", "instance", "instance_source",
                "seed", "ppo_epochs", "ppo_minibatch_size", "batch_size", "lr", "utility", "baseline", "graph_mode")},
            "final_best": summary["best"], "final_mean_reward": summary["mean_reward"],
            "elapsed_seconds": summary["elapsed"], "generator_updates": summary["generator_updates"],
            "median_conditional_kl": statistics.median(kl), "p90_conditional_kl": kl[int(.9*(len(kl)-1))],
            "max_conditional_kl": max(kl), "batches_kl_above_001": sum(value > .01 for value in kl),
            "batches_entropy_below_001": sum(row["policy_entropy"] < .01 for row in rows),
            "last_best_improvement_fe": last_change,
            "nonfinite_logged_values": sum(not np.isfinite(value) for row in rows for value in row.values()),
            "instance_sha256": config["instance_metadata"]["source_sha256"],
        }
    baseline = json.loads((ROOT / "runs/rl-eda-qubo128-t5-3x3-20261110/results.json").read_text())
    same_seed = next(item for item in baseline if item["seed"] == 0)
    reference = same_seed["maximizing_scores"][same_seed["instances"].index(1)]
    statistics_rows["RL-EDA"] = {"same_instance_seed_final_best": reference, "budget_per_instance": 10000,
                                  "nb_train": same_seed["nb_train"],
                                  "trajectory_scope": "only final per-instance score is available; old curves aggregate 3 instances"}
    (OUT / "summary.json").write_text(json.dumps(statistics_rows, indent=2) + "\n", encoding="utf-8")
    (OUT / "input_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    with (OUT / "fe_checkpoints.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    fig, axes = plt.subplots(3, 2, figsize=(12.4, 10.2), sharex=True)
    panels = [("best", "Best-so-far fitness", False), ("mean_reward", "Mean population fitness", False),
              ("population_hamming", "Population normalized Hamming distance", False),
              ("policy_entropy", "Post-update conditional entropy (nats)", True),
              ("ppo_kl", "Post-update sampled conditional PPO KL", True),
              ("correction_to_dense_ratio", "Centered sparse correction / dense norm", False)]
    colors = ["#2869a3", "#d85c25"]
    for axis, (metric, title, logarithmic) in zip(axes.flat, panels):
        for color, (label, rows) in zip(colors, runs.items()):
            x = [row["fe"] for row in rows]
            y = [row[metric] for row in rows]
            axis.plot(x, y, label=label, color=color, linewidth=1.1, alpha=.88)
        if metric == "best":
            axis.scatter([10000], [reference], color="#212121", marker="*", s=95, label="RL-EDA final only")
            axis.set_ylim(0, 1000)
        if metric == "mean_reward":
            axis.axvspan(3300, 3400, color="#d85c25", alpha=.12)
            axis.axvspan(5700, 5900, color="#d85c25", alpha=.12)
            axis.axvspan(8500, 8700, color="#d85c25", alpha=.12)
        if logarithmic:
            axis.set_yscale("log")
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
        axis.set_xlim(0, 10200)
    for axis in axes[-1]:
        axis.set_xlabel("Objective evaluations per instance (FE)")
    fig.suptitle("PV-DAG v2: QUBO128 t5, instance 1, seed 0\nSame FE and population; 4 vs 50 PPO epochs", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .95))
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / ("learning_diagnostics." + suffix), dpi=180)
    plt.close(fig)
    assert all(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest for path, digest in hashes.items())
    print("ANALYSIS_DONE original_inputs_unchanged=True optimization_fe_added=0")


if __name__ == "__main__":
    main()
