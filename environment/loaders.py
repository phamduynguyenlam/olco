"""Local instance loading; never download data implicitly."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .qubo import QUBO
from .nk import NK


def puboi_matrix(problem):
    """Match RL-EDA WalshExpansion.to_symmetric_Q, including term ordering."""
    n = int(problem["n"])
    if n < 1:
        raise ValueError("PUBOi dimension must be positive")
    Q = np.zeros((n, n))
    terms = {}
    for term in problem["terms"]:
        ids = tuple(term["ids"])
        if any(not isinstance(i, int) or not 0 <= i < n for i in ids):
            raise ValueError("Invalid PUBOi variable index")
        if len(ids) > 2:
            raise ValueError("PUBOi contains nonquadratic terms")
        weight = float(term["w"])
        if not np.isfinite(weight):
            raise ValueError("PUBOi weight must be finite")
        terms[ids] = terms.get(ids, 0) + weight
    for ids, weight in terms.items():
        if len(ids) == 1:
            Q[ids[0], ids[0]] = weight
        elif len(ids) == 2:
            Q[ids[0], ids[1]] = Q[ids[1], ids[0]] = weight / 2
    return Q


def read_puboi_txt(path):
    """Read the lossless PUBOI_TERMS_V1 text format (zero-based indices)."""
    metadata, provenance, records = {}, {}, []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            key, separator, value = line[1:].strip().partition(": ")
            if separator and key == "metadata":
                metadata = json.loads(value)
                if not isinstance(metadata, dict) or "terms" in metadata:
                    raise ValueError("Invalid PUBOi TXT metadata")
            elif separator and key in ("source_url", "upstream_commit", "source_sha256", "source_git_blob_sha1"):
                provenance[key] = value
        else:
            records.append(line.split())
    if len(records) < 3 or records[0] != ["PUBOI_TERMS_V1"]:
        raise ValueError("Expected PUBOI_TERMS_V1 TXT format")
    if len(records[1]) != 2 or records[1][0] != "n" or len(records[2]) != 2 or records[2][0] != "terms":
        raise ValueError("PUBOi TXT requires 'n N' and 'terms M' headers")
    n, count = int(records[1][1]), int(records[2][1])
    if n < 1 or count < 0 or len(records) - 3 != count:
        raise ValueError("Invalid PUBOi TXT dimension or term count")
    if "n" in metadata and metadata["n"] != n:
        raise ValueError("PUBOi TXT metadata dimension differs from header")
    terms = []
    for row in records[3:]:
        if len(row) < 2:
            raise ValueError("Each TXT term must contain weight, degree, and indices")
        weight, degree = float(row[0]), int(row[1])
        if not 0 <= degree <= 2 or len(row) != degree + 2:
            raise ValueError("Invalid PUBOi TXT term degree or number of indices")
        terms.append({"w": weight, "ids": [int(i) for i in row[2:]]})
    return {**metadata, "n": n, "terms": terms}, provenance


def format_puboi_txt(problem, provenance=None):
    """Keep every upstream term and metadata field; use one readable row per term."""
    puboi_matrix(problem)  # Validate before producing a runnable instance.
    lines = ["# RL-EDA PUBOi instance; lossless coefficient list",
             "# Evaluation: maximize -(2x-1)^T Q (2x-1); no normalization",
             "# Columns: weight degree variable_indices... (indices start at 0)"]
    for key, value in (provenance or {}).items():
        if "\n" in str(value) or "\r" in str(value):
            raise ValueError("Provenance values must be single-line")
        lines.append(f"# {key}: {value}")
    lines.append("# metadata: " + json.dumps({k: v for k, v in problem.items() if k != "terms"}, ensure_ascii=False))
    lines += ["PUBOI_TERMS_V1", f"n {problem['n']}", f"terms {len(problem['terms'])}"]
    for term in problem["terms"]:
        indices = term["ids"]
        lines.append(" ".join([format(float(term["w"]), ".17g"), str(len(indices)), *map(str, indices)]))
    return "\n".join(lines) + "\n"


def load_qubo(path):
    path = Path(path)
    metadata = {}
    if path.suffix == ".npy":
        Q = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".txt":
        problem, provenance = read_puboi_txt(path)
        Q = puboi_matrix(problem)
        metadata = {"puboi_metadata": {k: v for k, v in problem.items() if k != "terms"}, **provenance}
    else:
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "problem" in data:
            problem = data["problem"]
            Q = puboi_matrix(problem)
            metadata["puboi_metadata"] = {k: v for k, v in problem.items() if k != "terms"}
        else:
            Q = data["Q"] if isinstance(data, dict) else data
    return QUBO(Q, path.stem, {**metadata, "source": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})


def load_nk(path, alphabet_size):
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            neighbors, tables = data["neighbors"], data["tables"]
    else:
        lines = path.read_text().splitlines()
        head = [int(x) for x in lines[0].split()]
        n, k = head[:2]
        d = head[2] if len(head) > 2 else 2
        if d != alphabet_size:
            raise ValueError("Instance alphabet does not match selected problem")
        values = " ".join(lines[1:]).split()
        split = n * (k + 1)
        if len(values) != split + n * d ** (k + 1):
            raise ValueError("Incorrect NK instance length")
        neighbors = np.array(values[:split], dtype=int).reshape(n, k + 1)
        tables = np.array(values[split:], dtype=float).reshape(n, d ** (k + 1))
    metadata = {"source": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    sidecar = path.with_suffix('.generated.json')
    if sidecar.is_file():
        provenance = json.loads(sidecar.read_text(encoding='utf-8'))
        if provenance.get('sha256') != metadata['sha256']:
            raise ValueError(f'NK instance checksum differs from {sidecar}')
        metadata.update(generation=provenance, instance_seed=provenance['instance_seed'])
    return NK(neighbors, tables, alphabet_size, path.stem, metadata)


def load_bot(path, n, k, modes):
    from .bot import BestOfTraps
    return BestOfTraps.load(path,n=n,k=k,modes=modes)


def make_benchmark(config):
    from benchmark_functions.catalog import NK_INSTANCE_COUNT, PROBLEMS_DIR

    if config.problem == "nasbench101":
        from benchmark_functions.nasbench101 import DEFAULT_INDEX, NASBench101
        return NASBench101(config.instance_path or DEFAULT_INDEX,seed=config.seed)
    if config.problem == "bot":
        from benchmark_functions.bot import instance_filename
        from .bot import BestOfTraps
        shape = (config.n, config.bot_k, config.bot_modes)
        if config.instance_source == "generated":
            return BestOfTraps.generated(*shape,config.instance,config.instance_seed)
        path = Path(config.instance_path) if config.instance_path else PROBLEMS_DIR / 'BoT'
        if path.is_dir():
            path /= instance_filename(*shape,config.instance)
        benchmark = load_bot(path,*shape)
        if benchmark.instance_id != str(config.instance):
            raise ValueError('BoT file instance_id differs from --instance')
        return benchmark
    if config.instance_source == "generated":
        offset = int.from_bytes(hashlib.sha256(str(config.instance).encode()).digest()[:4], "little")
        seed = (config.instance_seed + offset) % (2**32)
        if config.problem == "qubo":
            return QUBO.generated(config.n, seed)
        return NK.generated(config.n, config.epistasis, 3 if config.problem == "nk3" else 2, seed)
    path = Path(config.instance_path) if config.instance_path else PROBLEMS_DIR
    if path.is_dir():
        if config.problem == "qubo":
            stem = f"puboi_evo_n_{config.n}_t_{config.epistasis}_i_{config.instance}"
            directory = path / "QUBO" if (path / "QUBO").is_dir() else path
            options = [directory / (stem + extension) for extension in (".txt", ".json")]
            path = next((candidate for candidate in options if candidate.is_file()), options[0])
            if not path.is_file():
                available = sorted(p.stem for p in directory.glob(f"puboi_evo_n_{config.n}_t_{config.epistasis}_i_*"))
                raise FileNotFoundError(f"QUBO instance not found: {path}. RL-EDA instance IDs are 1..10; available: {available}")
        else:
            extra = "_3" if config.problem == "nk3" else ""
            name = f"nk_{config.n}_{config.epistasis}{extra}_{config.instance}.txt"
            folder = "nk3" if config.problem == "nk3" else "nk"
            options = [path / name, path / folder / str(config.n) / str(config.epistasis) / name]
            path = next((p for p in options if p.is_file()), options[0])
            if not path.is_file() and config.instance_source == 'catalog':
                raise FileNotFoundError(f'NK instance {name} not found in {options[1].parent}; '
                                        f'catalog IDs are 0..{NK_INSTANCE_COUNT-1}')
    benchmark = load_qubo(path) if config.problem == "qubo" else load_nk(path, 3 if config.problem == "nk3" else 2)
    if benchmark.dimension != config.n:
        raise ValueError("Loaded instance dimension differs from --n")
    if config.problem in ("nk", "nk3") and benchmark.epistasis != config.epistasis:
        raise ValueError("Loaded epistasis differs from --epistasis")
    return benchmark
