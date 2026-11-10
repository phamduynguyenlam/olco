"""Run upstream RL-EDA on QUBO128 t5, instances 1..3 and seeds 0..2."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.run_naming import experiment_name, problem_label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Exact output override; default uses algorithm/problem/start time")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / "baseline/RL-EDA/source_code"
    out = (args.out or Path("runs") / experiment_name("rl-eda", problem_label("qubo", 128, 5, "rl-eda", "1to3", "0to2"))).resolve()
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for seed in range(3):
        command = [sys.executable, "-u", "main_rl_eda.py", "QUBO", "128", "5",
                   "--seed", str(seed), "--nb_instances_test", "3", "--nb_restarts", "1",
                   "--budget", "10000", "--lambda_", "10", "--nb_train", "50",
                   "--device", "cuda:0", "--verbose"]
        log = out / f"seed{seed}.log"
        print(f"START seed={seed} log={log}", flush=True)
        start = time.perf_counter()
        with log.open("w", encoding="utf-8") as stream:
            completed = subprocess.run(command, cwd=source, stdout=stream, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - start
        text = log.read_text(encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(f"Seed {seed} failed, see {log}")
        result_match = re.search(r"^RESULT_FILE=(.+)$", text, re.MULTILINE)
        if not result_match:
            raise RuntimeError(f"Missing result path in {log}")
        result_file = result_match.group(1).strip()
        summary_file = Path(result_file).with_suffix("") / "summary.json"
        if summary_file.exists():
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            if summary["fe"] != 10000:
                raise RuntimeError(f"Incomplete baseline run: {summary_file}")
            native_scores = [-item["best"] for item in summary["per_run"]]
        else:
            match = re.search(r"\[([^\[\]]+)\]\s*average_test_score\s*:", text)
            if not match:
                raise RuntimeError(f"Missing final scores in {log}")
            native_scores = [float(value) for value in match.group(1).split()]
        if len(native_scores) != 3:
            raise RuntimeError(f"Expected 3 final scores in {log}")
        record = dict(seed=seed, instances=[1, 2, 3], budget_per_instance=10000,
                      population_size=10, nb_train=50, elapsed_seconds=elapsed,
                      native_minimization_scores=native_scores,
                      maximizing_scores=[-score for score in native_scores],
                      result_file=result_file, command=command)
        records.append(record)
        (out / "results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"DONE seed={seed} scores={record['maximizing_scores']} elapsed={elapsed:.1f}s", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
