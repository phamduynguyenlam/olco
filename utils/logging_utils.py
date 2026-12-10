"""Logging, reproducibility, timing, checkpoints, and query-budget accounting."""
import random
from time import perf_counter, sleep
import numpy as np
import csv
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
import torch
from .run_naming import run_directory_name
from .console_logging import format_line


def output_directory(config, started_at=None, name=None):
    path = Path(config.out) if config.out else Path("runs") / (name or run_directory_name)(config, started_at)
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


def line(prefix, values, path=None):
    message = format_line(prefix, values)
    print(message, flush=True)
    if path is not None:
        with Path(path).open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")


def save_checkpoint(path, payload):
    temporary = Path(path).with_suffix(".tmp")
    torch.save(payload, temporary)
    # Windows can briefly deny replacement while a reader holds either file.
    # Retry only the rename so the completed temporary checkpoint is preserved.
    delays = (0.1, 0.2, 0.4, 0.8, 1.0, 1.0, 1.0)
    for attempt in range(len(delays) + 1):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == len(delays):
                raise
            sleep(delays[attempt])


class _CheckpointUnpickler(pickle.Unpickler):
    _benchmark_modules = {
        'environment.qubo': 'benchmarks.qubo',
        'environment.nk': 'benchmarks.nk',
        'environment.bot': 'benchmarks.bot',
        'benchmark_functions.bot': 'benchmarks.bot',
        'benchmark_functions.nasbench101': 'benchmarks.nasbench101',
    }

    def find_class(self, module, name):
        return super().find_class(self._benchmark_modules.get(module,module),name)


def load_checkpoint_data(path, device="cpu"):
    """Read a trusted local checkpoint; trainer validates architecture explicitly."""
    checkpoint_pickle = SimpleNamespace(__name__='pickle',Unpickler=_CheckpointUnpickler,load=pickle.load)
    return torch.load(path,map_location=device,weights_only=False,pickle_module=checkpoint_pickle)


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


def restore_rng_state(state):
    torch.set_rng_state(state['torch_rng'].cpu())
    np.random.set_state(state['numpy_rng'])
    random.setstate(state['python_rng'])
    if torch.cuda.is_available() and state['cuda_rng']:
        torch.cuda.set_rng_state_all([rng.cpu() for rng in state['cuda_rng']])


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
