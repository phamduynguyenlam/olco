"""Compare completed upstream RL-EDA runs with matching saved OLCO runs."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment.loaders import load_qubo


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison_runs(directory, instance, seed):
    """Find runs by saved identity; directory names can be historical or timestamped."""
    paths = [directory / "config.json"] if (directory / "config.json").is_file() else list(directory.glob("*/config.json"))
    matches = []
    for path in paths:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        if str(config.get("instance")) == str(instance) and config.get("seed") == seed:
            matches.append(path.parent)
    return matches


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--label", default="OLCO continuous (RL-EDA surrogate)")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.baseline_dir
    records = json.loads((out / "results.json").read_text())
    upstream_commit = subprocess.check_output(
        ["git", "-C", str(root / "baseline/RL-EDA"), "rev-parse", "HEAD"], text=True).strip()
    if sorted(record["seed"] for record in records) != [0, 1, 2]:
        raise ValueError("Expected all three completed baseline seeds")
    module_path = root / "baseline/RL-EDA/source_code/utils/walsh_expansion.py"
    spec = importlib.util.spec_from_file_location("upstream_walsh", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows, comparator_curves, baseline_curves, elapsed = [], [], [], []
    for record in records:
        seed = record["seed"]
        if record["instances"] != [1, 2, 3] or record["budget_per_instance"] != 10000:
            raise ValueError("Baseline configuration mismatch")
        curve = np.loadtxt(record["result_file"], delimiter=",")
        if curve.shape != (100, 13) or curve[-1, 0] != 10000:
            raise ValueError("Incomplete baseline curve")
        if not np.isclose(-curve[-1, 1], np.mean(record["maximizing_scores"])):
            raise ValueError("Final scores disagree with baseline log")
        baseline_curves.append(-curve[:, 1])
        for instance, score in zip(record["instances"], record["maximizing_scores"]):
            matches = comparison_runs(args.comparison_dir, instance, seed)
            if len(matches) != 1:
                raise ValueError(f"Expected one comparison run for instance={instance}, seed={seed}")
            run = matches[0]
            config = json.loads((run / "config.json").read_text())
            summary = json.loads((run / "summary.json").read_text())
            expected = dict(problem="qubo", n=128, epistasis=5, seed=seed, budget=10000,
                            batch_size=10, instance_source="rl-eda", cache=False)
            if any(config.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Comparison configuration mismatch: {run}")
            if str(config["instance"]) != str(instance) or summary["fe"] != 10000:
                raise ValueError(f"Comparison instance or FE mismatch: {run}")
            stem = f"puboi_evo_n_128_t_5_i_{instance}"
            source = root / "baseline/RL-EDA/source_code/instances/QUBO" / (stem + ".json")
            source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            if config["instance_metadata"]["source_sha256"] != source_hash:
                raise ValueError("Upstream instance hash mismatch")
            upstream = module.WalshExpansion()
            upstream.load(str(source))
            benchmark = load_qubo(root / "instances/QUBO" / (stem + ".txt"))
            if not np.array_equal(upstream.to_symmetric_Q().astype(np.float32), benchmark.Q.numpy()):
                raise ValueError("Q matrices differ")
            evaluated = benchmark.evaluate(torch.tensor([summary["best_solution"]])).item()
            if evaluated != summary["best"]:
                raise ValueError("Saved comparison solution does not reproduce its score")
            metrics = list(csv.DictReader((run / "metrics.csv").open()))
            by_fe = {int(item["fe"]): float(item["best"]) for item in metrics}
            comparator_curves.append([by_fe[int(fe)] for fe in curve[:, 0]])
            other = summary["best"]
            rows.append(dict(instance=instance, seed=seed, fe=10000, rl_eda=score,
                             comparison=other, comparison_minus_rl_eda=other-score,
                             comparison_run=str(run), instance_source_sha256=source_hash))
            elapsed.append(summary["elapsed"])
    rows.sort(key=lambda row: (row["instance"], row["seed"]))
    write_csv(out / "comparison_per_run.csv", rows)
    aggregates = []
    for instance in (1, 2, 3):
        group = [row for row in rows if row["instance"] == instance]
        a, b = np.array([row["rl_eda"] for row in group]), np.array([row["comparison"] for row in group])
        aggregates.append(dict(instance=instance, rl_eda_mean=a.mean(), rl_eda_sd=a.std(ddof=1),
                               comparison_mean=b.mean(), comparison_sd=b.std(ddof=1),
                               comparison_minus_rl_eda=(b-a).mean()))
    write_csv(out / "comparison_per_instance.csv", aggregates)
    learning = []
    a_curve, b_curve = np.array(baseline_curves), np.array(comparator_curves)
    for index, fe in enumerate(curve[:, 0]):
        learning.append(dict(fe=int(fe), rl_eda_mean=a_curve[:, index].mean(),
                             comparison_mean=b_curve[:, index].mean()))
    write_csv(out / "comparison_learning_curve.csv", learning)
    a, b = np.array([r["rl_eda"] for r in rows]), np.array([r["comparison"] for r in rows])
    lines = [f"# RL-EDA versus {args.label}", "",
             f"Comparison source: `{args.comparison_dir}`.",
             "The requested alias 'RL-EDA4' was not found locally; this report uses the saved OLCO PPO-4 configuration as an explicit assumption.",
             f"RL-EDA upstream commit: `{upstream_commit}`; local patch changes output paths and metadata only.", "",
             "QUBO n=128, t=5; instance IDs 1,2,3; seeds 0,1,2; 10,000 FE per instance; population 10.",
             "All scores maximize -(2x-1)^T Q (2x-1). RL-EDA output signs are reversed.",
             "The exact upstream JSON hashes and float32 Q matrices match the comparison instances.",
             "Saved comparison best solutions were re-evaluated and reproduce their reported scores.", "",
             f"| Instance | RL-EDA mean ± sample SD | {args.label} mean ± sample SD | Comparison − RL-EDA |",
             "|---|---:|---:|---:|"]
    for item in aggregates:
        lines.append(f"| {item['instance']} | {item['rl_eda_mean']:.2f} ± {item['rl_eda_sd']:.2f} | "
                     f"{item['comparison_mean']:.2f} ± {item['comparison_sd']:.2f} | {item['comparison_minus_rl_eda']:+.2f} |")
    lines += ["", f"Overall means across 9 runs: RL-EDA={a.mean():.2f}; comparison={b.mean():.2f}; "
              f"difference={np.mean(b-a):+.2f} ({100*np.mean(b-a)/a.mean():+.2f}% relative to RL-EDA).",
              f"Comparison wins/ties/losses by matching instance and seed label: {sum(b>a)}/{sum(b==a)}/{sum(b<a)}.", "",
              "Only three seeds per instance: descriptive results, not evidence of statistical significance.",
              "Matching seed labels do not imply common random samples between implementations.",
              "Equal FE does not equal compute: RL-EDA uses 50 training steps per generation; "
              "the comparison config records its own generator and graph updates.",
              f"RL-EDA total wall time: {sum(r['elapsed_seconds'] for r in records):.1f}s for three batched seeds (3 instances each).",
              f"Comparison total recorded wall time: {sum(elapsed):.1f}s for nine separate runs; timing is not controlled for GPU contention.",
              "", "Artifacts: comparison_per_run.csv, comparison_per_instance.csv, comparison_learning_curve.csv, comparison.png."]
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    # Keep plotting libraries in a fresh process: this Anaconda installation
    # ships incompatible OpenMP runtimes in Torch and the plotting stack.
    subprocess.run([sys.executable, str(Path(__file__).with_name("plot_rl_eda_comparison.py")),
                    "--dir", str(out), "--label", args.label], check=True)


if __name__ == "__main__":
    main()
