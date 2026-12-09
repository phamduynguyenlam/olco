"""Export readable TXT files from saved run JSON/CSV, including legacy runs."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.logging_utils import write_readable_text
from utils.console_logging import config_log_values, train_log_values, done_log_values, format_line, progress_fields


def numeric_row(row):
    integers = {"fe", "queries", "objective_evaluations", "total_objective_evaluations", "step",
                "generator_updates", "graph_updates", "unique_solutions", "duplicates"}
    converted = {}
    for key, value in row.items():
        if value == "":
            converted[key] = None
        else:
            try:
                converted[key] = int(value) if key in integers else float(value)
            except (TypeError, ValueError):
                converted[key] = value
    return converted


def export_run(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8-sig"))
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig")) if summary_path.exists() else None
    for name in ("config", "summary"):
        source = directory / (name + ".json")
        if source.exists():
            write_readable_text(directory / (name + ".txt"), json.loads(source.read_text(encoding="utf-8-sig")))
    source = directory / "metrics.csv"
    if source.exists():
        destination = directory / "metrics.txt"
        if destination.exists() and destination.read_text(encoding="utf-8-sig").startswith("CONFIG "):
            # Preserve the exact terminal capture, including a currently active writer.
            print(f"PRESERVED {destination}")
            return
        if summary is None:
            # Old training processes may still have the table file open.
            destination = directory / "metrics_snapshot.txt"
        capture = directory / "training.log"
        if capture.exists() and capture.read_text(encoding="utf-8-sig").startswith("CONFIG "):
            destination.write_text(capture.read_text(encoding="utf-8-sig"), encoding="utf-8")
            print(f"EXPORTED {destination}")
            return
        with source.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            rows = [numeric_row(row) for row in reader if None not in row and all(value is not None for value in row.values())]
        out = Path((summary or {}).get("out") or config.get("out") or directory)
        current = config.get("schema_version")==2 and config.get("algorithm") in ("replay-ct-nll","teacher-nll")
        conditional = config.get("replay_variant")=="conditional-transfer"
        with destination.open("w", encoding="utf-8") as output:
            settings = config_log_values(config, out) if conditional else {**config,"out":str(out)}
            output.write(format_line("CONFIG", settings) + "\n")
            for index, row in enumerate(rows):
                step = row.get("step", index+1)
                if step % config.get("log_every", 1) == 0 or (summary is not None and index == len(rows)-1):
                    values = train_log_values(row) if conditional else row
                    if current:
                        values = progress_fields({key:value for key,value in values.items() if value is not None})
                    output.write(format_line("TRAIN", values) + "\n")
            if summary is not None:
                values = (progress_fields({key:value for key,value in summary.items() if key!='best_solution'})
                          if current else done_log_values(summary))
                output.write(format_line("DONE", values) + "\n")
    print(f"EXPORTED {destination if source.exists() else directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="One run directory or a parent containing run directories")
    args = parser.parse_args()
    configs = [args.root / "config.json"] if (args.root / "config.json").is_file() else sorted(args.root.rglob("config.json"))
    if not configs:
        parser.error("No config.json found under the supplied directory")
    for config in configs:
        export_run(config.parent)


if __name__ == "__main__":
    main()
