"""NAS-Bench-101 lookup with the 26-variable BB-DOB encoding."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch


ACTION_SIZES = (2,) * 21 + (3,) * 5
DEFAULT_INDEX = Path(__file__).resolve().parents[1] / 'instances/NASBench101/nasbench_only108.sqlite3'
ENCODING_OPS = ('conv1x1-bn-relu', 'conv3x3-bn-relu', 'maxpool3x3')
CANONICAL_LABELS = (1, 0, 2)  # Google hashes conv3x3 before conv1x1.
EDGE_ROWS, EDGE_COLS = np.triu_indices(7, k=1)


def architecture_hash(encoded):
    """Hash the active graph using Google's NAS-Bench-101 graph fingerprint.

    Source: https://github.com/google-research/nasbench/blob/master/nasbench/lib/graph_util.py
    BB-DOB applies the nine-edge limit before pruning off-path vertices.
    """
    if sum(encoded[:21]) > 9:
        return None
    matrix = np.zeros((7, 7), dtype=bool)
    matrix[EDGE_ROWS, EDGE_COLS] = encoded[:21]
    reachable = [True] + [False] * 6
    reaches_output = [False] * 6 + [True]
    for node in range(1, 7):
        reachable[node] = any(reachable[src] for src in np.flatnonzero(matrix[:, node]))
    if not reachable[-1]:
        return None
    for node in range(5, -1, -1):
        reaches_output[node] = any(reaches_output[dst] for dst in np.flatnonzero(matrix[node]))
    active = [i for i in range(7) if reachable[i] and reaches_output[i]]
    graph = matrix[np.ix_(active, active)]
    labels = [-1, *(CANONICAL_LABELS[encoded[20+i]] for i in active[1:-1]), -2]
    incoming = [np.flatnonzero(col).tolist() for col in graph.T]
    outgoing = [np.flatnonzero(row).tolist() for row in graph]

    def digest(value):
        return hashlib.md5(value.encode('utf-8'), usedforsecurity=False).hexdigest()

    colors = [digest(str((len(outs), len(ins), label)))
              for outs, ins, label in zip(outgoing, incoming, labels, strict=True)]
    for _ in active:
        colors = [digest('|'.join((''.join(sorted(colors[j] for j in ins)),
                                   ''.join(sorted(colors[j] for j in outs)), color)))
                  for ins, outs, color in zip(incoming, outgoing, colors, strict=True)]
    return digest(str(sorted(colors)))


class NASBench101:
    alphabet_size = 3
    dimension = len(ACTION_SIZES)
    instance_id = 'nasbench101-cifar10-108'

    def __init__(self, path):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f'NAS-Bench-101 index missing: {self.path}. Run python scripts/install_nasbench101.py')
        with closing(self._connect()) as db:
            data = dict(db.execute('SELECT key, value FROM metadata'))
        self.instance_metadata = {
            **data, 'source': str(self.path), 'epochs': 108, 'action_sizes': list(ACTION_SIZES),
            'operation_order': list(ENCODING_OPS), 'fitness': 'mean validation accuracy across repeats',
            'invalid_fitness': 0.,
        }
        if data.get('format') != 'olco-nasbench101-v1':
            raise ValueError('Unsupported NAS-Bench-101 index format')
        self.last_invalid = 0

    def _connect(self):
        return sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True)

    def evaluate(self, X):
        if X.ndim != 2 or X.shape[1] != self.dimension or X.dtype != torch.long:
            raise ValueError('NAS-Bench-101 expects int64 solutions shaped [B, 26]')
        rows = X.detach().cpu().tolist()
        if any(any(not 0 <= value < size for value, size in zip(row, ACTION_SIZES)) for row in rows):
            raise ValueError('NAS-Bench-101 edges must be binary and operation IDs must be in [0, 2]')
        hashes = [architecture_hash(row) for row in rows]
        scores = []
        with closing(self._connect()) as db:
            for key in hashes:
                if key is None:
                    scores.append(0.)
                    continue
                result = db.execute('SELECT validation FROM scores WHERE digest=?', (key,)).fetchone()
                if result is None:
                    raise ValueError(f'Valid NAS-Bench-101 graph missing from the index: {key}')
                scores.append(result[0])
        self.last_invalid = hashes.count(None)
        return torch.tensor(scores, device=X.device, dtype=torch.float32)
