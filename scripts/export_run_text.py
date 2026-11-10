"""Export readable TXT files from saved run JSON/CSV, including legacy runs."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.logging_utils import TEXT_METRIC_FIELDS, metric_text_header, metric_text_row, write_readable_text


def export_run(directory):
    for name in ("config", "summary"):
        source = directory / (name + ".json")
        if source.exists():
            write_readable_text(directory / (name + ".txt"), json.loads(source.read_text(encoding="utf-8-sig")))
    source = directory / "metrics.csv"
    if source.exists():
        with source.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            fields = [name for name in TEXT_METRIC_FIELDS if name in (reader.fieldnames or [])]
            with (directory / "metrics.txt").open("w", encoding="utf-8") as output:
                output.write("Snapshot of saved metrics; elapsed in seconds. Full precision and all fields: metrics.csv\n")
                output.write(metric_text_header(fields))
                for row in reader:
                    # A concurrently running job may not have finished its last CSV row.
                    if None not in row and all(value is not None for value in row.values()):
                        output.write(metric_text_row(row, fields))
    print(f"EXPORTED {directory}")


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
