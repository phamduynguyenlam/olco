"""Logging, reproducibility, timing, checkpoints, and query-budget accounting."""
import random
import pickle
import types
from time import perf_counter
import numpy as np
import csv
import json
from pathlib import Path
from datetime import datetime
from uuid import uuid4
import torch


def output_directory(config):
    name = f"{config.problem}-n{config.n}-{config.latent}-{config.estimator}-i{config.instance}-s{config.seed}"
    if getattr(config, "mode", "train") != "train":
        name = f"{config.mode}-{name}"
    path = Path(config.out) if config.out else Path("runs") / f"{name}-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class CSVLogger:
    def __init__(self, path, fields):
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fields)
        self.writer.writeheader()

    def write(self, row):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


def line(prefix, values):
    print(prefix + " " + " ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in values.items()), flush=True)


def save_checkpoint(path, payload):
    temporary = Path(path).with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


class _CheckpointUnpickler(pickle.Unpickler):
    """Resolve trusted checkpoints saved before the modules moved to the root."""

    def find_class(self, module, name):
        relocated = {
            "latent_eda.latents": "latents",
            "latent_eda.metrics": "utils",
            "latent_eda.benchmarks.qubo": "benchmarks.qubo",
            "latent_eda.benchmarks.nk": "benchmarks.nk",
        }
        return super().find_class(relocated.get(module, module), name)


def load_checkpoint_data(path, device="cpu"):
    """Read trusted local checkpoints, including those predating the layout change."""
    checkpoint_pickle = types.ModuleType("checkpoint_pickle")
    checkpoint_pickle.__dict__.update(vars(pickle))
    checkpoint_pickle.Unpickler = _CheckpointUnpickler
    return torch.load(path, map_location=device, weights_only=False, pickle_module=checkpoint_pickle)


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
