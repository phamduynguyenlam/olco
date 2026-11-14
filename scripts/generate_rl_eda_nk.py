"""Create reproducible binary random-NK instances in upstream-compatible format.

These are generated controls, not a copy of the paper's original benchmark data.
Existing files with different contents are never overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def generate(n, k, instances, seed, out):
    if n < 1 or not 0 <= k < n or instances < 1 or seed < 0:
        raise ValueError('Require n>=1, 0<=k<n, instances>=1 and seed>=0')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for instance in range(instances):
        rng = np.random.default_rng(np.random.SeedSequence([seed, n, k, instance]))
        neighbors = [sorted([i, *rng.choice([j for j in range(n) if j != i], k, replace=False)]) for i in range(n)]
        tables = rng.random((n, 2**(k+1)))
        lines = [f'{n} {k}'] + [str(j) for row in neighbors for j in row]
        lines += [format(value, '.17g') for value in tables.flat]
        content = ('\n'.join(lines)+'\n').encode('utf-8')
        path = out/f'nk_{n}_{k}_{instance}.txt'
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f'Refusing to overwrite different NK instance: {path}')
        metadata = {'source': 'generated-random-NK; not original paper dataset', 'n': n, 'k': k,
                    'instance': instance, 'instance_seed': seed, 'sha256': hashlib.sha256(content).hexdigest()}
        if not path.exists():
            path.write_bytes(content)
        path.with_suffix('.generated.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=256)
    parser.add_argument('--k', type=int, default=4)
    parser.add_argument('--instances', type=int, default=3)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or Path(__file__).resolve().parents[1]/'baseline/RL-EDA/source_code/instances/nk'/str(args.n)/str(args.k)
    for path in generate(args.n, args.k, args.instances, args.seed, out):
        print(f'GENERATED_NK file={path}')


if __name__ == '__main__':
    main()
