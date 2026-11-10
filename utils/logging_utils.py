"""Logging, reproducibility, timing, checkpoints, and query-budget accounting."""
import random
from time import perf_counter
import numpy as np
import csv
import json
from pathlib import Path
from datetime import datetime
from uuid import uuid4
import torch


def output_directory(config):
    name = (f"{config.problem}-n{config.n}-{config.optimizer}-{config.policy_mode}"
            f"-g{config.graph_mode}-b{config.beta_mode}-i{config.instance}-s{config.seed}")
    if getattr(config, "mode", "train") != "train":
        name = f"{config.mode}-{name}"
    path = Path(config.out) if config.out else Path("runs") / f"{name}-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_readable_text(path, value):
    """Keep all JSON fields, with compact lists and indented named sections."""
    def render(mapping, depth=0):
        lines = []
        for key, item in mapping.items():
            prefix = "  " * depth + str(key) + ":"
            if isinstance(item, dict):
                lines.append(prefix)
                lines.extend(render(item, depth + 1))
            else:
                lines.append(prefix + " " + json.dumps(item, ensure_ascii=False, allow_nan=False))
        return lines
    Path(path).write_text("\n".join(render(value)) + "\n", encoding="utf-8")


def write_json(path, value, text_copy=False):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if text_copy:
        write_readable_text(Path(path).with_suffix(".txt"), value)


TEXT_METRIC_FIELDS = ("fe", "objective_evaluations", "best", "mean_reward", "loss", "policy_loss",
                      "generator_updates", "graph_updates", "elapsed")


def metric_text_header(fields):
    return "  ".join(name.ljust(max(14, len(name))) for name in fields) + "\n"


def metric_text_row(row, fields):
    values = []
    for name in fields:
        value = row.get(name, "")
        if value != "":
            try:
                number = float(value)
                value = str(int(number)) if number.is_integer() else f"{number:.8g}"
            except (ValueError, TypeError, OverflowError):
                pass
        values.append(str(value).ljust(max(14, len(name))))
    return "  ".join(values) + "\n"


class CSVLogger:
    def __init__(self, path, fields, text_copy=False):
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fields)
        self.writer.writeheader()
        self.text_file = None
        if text_copy:
            self.text_fields = [name for name in TEXT_METRIC_FIELDS if name in fields]
            self.text_file = open(Path(path).with_suffix(".txt"), "w", encoding="utf-8")
            self.text_file.write("Training metrics; elapsed in seconds. Full precision and all fields: metrics.csv\n")
            self.text_file.write(metric_text_header(self.text_fields))
            self.text_file.flush()

    def write(self, row):
        self.writer.writerow(row)
        self.file.flush()
        if self.text_file:
            self.text_file.write(metric_text_row(row, self.text_fields))
            self.text_file.flush()

    def close(self):
        self.file.close()
        if self.text_file:
            self.text_file.close()


def line(prefix, values):
    print(prefix + " " + " ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in values.items()), flush=True)


def save_checkpoint(path, payload):
    temporary = Path(path).with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint_data(path, device="cpu"):
    """Read a trusted local checkpoint; trainer validates architecture explicitly."""
    return torch.load(path, map_location=device, weights_only=False)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def rng_state():
    return {
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def resolve_device(name):
    try:
        device = torch.device("cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name)
    except RuntimeError as error:
        raise ValueError(f"Invalid device: {name}") from error
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unsupported or unavailable device: {device}")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index does not exist: {device}")
    return device



class EvaluationCounter:
    def __init__(self, benchmark, budget, cache=False):
        self.benchmark, self.budget, self.cache_enabled = benchmark, budget, cache
        self.queries = self.evaluations = self.duplicates = 0
        self.seen = set()
        self.cache = {}

    @property
    def remaining(self):
        return self.budget - self.queries

    def evaluate(self, X):
        if len(X) > self.remaining:
            raise ValueError("Batch exceeds remaining query budget")
        keys = [tuple(row) for row in X.detach().cpu().tolist()]
        for key in keys:
            self.duplicates += key in self.seen
            self.seen.add(key)
        self.queries += len(X)
        if not self.cache_enabled:
            self.evaluations += len(X)
            return self.benchmark.evaluate(X).detach()
        missing = list(dict.fromkeys(key for key in keys if key not in self.cache))
        if missing:
            values = self.benchmark.evaluate(torch.tensor(missing, device=X.device, dtype=X.dtype))
            self.cache.update(zip(missing, values.detach().cpu().tolist()))
            self.evaluations += len(missing)
        return torch.tensor([self.cache[key] for key in keys], device=X.device)

    def state(self):
        return {"fe": self.queries, "queries": self.queries, "objective_evaluations": self.evaluations,
                "unique_solutions": len(self.seen), "duplicates": self.duplicates,
                "duplicate_rate": self.duplicates / max(1, self.queries)}
