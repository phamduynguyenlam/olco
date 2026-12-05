"""Create reproducible binary and ternary NK instances in RL-EDA format.

These are generated controls, not a copy of the paper's original benchmark data.
Existing files with different contents are never overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_functions.catalog import NK_INSTANCE_COUNT, NK_SHAPES, PROBLEMS_DIR


def generate(n, k, instances, seed, out, *, alphabet=2, catalog=False):
    if n < 1 or not 0 <= k < n or instances < 1 or seed < 0:
        raise ValueError('Require n>=1, 0<=k<n, instances>=1 and seed>=0')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for instance in range(instances):
        instance_seed = seed + instance if catalog else seed
        entropy = instance_seed if catalog else [seed, n, k, instance]
        rng = np.random.default_rng(np.random.SeedSequence(entropy))
        neighbors = [sorted([i, *rng.choice([j for j in range(n) if j != i], k, replace=False)]) for i in range(n)]
        tables = rng.random((n, alphabet**(k+1)))
        header, suffix = (f'{n} {k}', '') if alphabet == 2 else (f'{n} {k} {alphabet}', f'_{alphabet}')
        lines = [header, *(str(j) for row in neighbors for j in row)]
        # Both evaluators store the tables as float32. Nine digits round-trip that dtype.
        precision = '.9g' if catalog else '.17g'
        lines += [format(value, precision) for value in (tables.astype(np.float32) if catalog else tables).flat]
        content = ('\n'.join(lines)+'\n').encode('utf-8')
        path = out/f'nk_{n}_{k}{suffix}_{instance}.txt'
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f'Refusing to overwrite different NK instance: {path}')
        metadata = {'source': 'generated-random-NK; not original paper dataset', 'n': n, 'k': k,
                    'instance': instance, 'instance_seed': instance_seed, 'sha256': hashlib.sha256(content).hexdigest()}
        if catalog:
            metadata.update(alphabet_size=alphabet, rng='NumPy PCG64, seeded by instance ID')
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
    parser.add_argument('--catalog', action='store_true', help='Build the shared NK/NK3 catalog with seeds 0 through 9')
    args = parser.parse_args()
    if args.catalog:
        root = args.out or PROBLEMS_DIR
        paths = [path for alphabet, folder in ((2, 'nk'), (3, 'nk3')) for n, k in NK_SHAPES
                 for path in generate(n, k, NK_INSTANCE_COUNT, 0, root/folder/str(n)/str(k),
                                      alphabet=alphabet, catalog=True)]
    else:
        out = args.out or PROBLEMS_DIR/'legacy_rl_eda'/'nk'/str(args.n)/str(args.k)
        paths = generate(args.n, args.k, args.instances, args.seed, out)
    for path in paths:
        print(f'GENERATED_NK file={path}')


if __name__ == '__main__':
    main()
