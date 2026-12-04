"""Generate a reproducible Best-of-Traps instance for both runners."""
import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_functions.bot import BestOfTraps, instance_filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=80)
    parser.add_argument('--bot-k', type=int, default=5)
    parser.add_argument('--bot-modes', type=int, default=4)
    parser.add_argument('--instance', default='0')
    parser.add_argument('--instance-seed', type=int, default=123)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or Path('instances/BoT') / instance_filename(args.n, args.bot_k, args.bot_modes, args.instance)
    try:
        benchmark = BestOfTraps.generated(args.n, args.bot_k, args.bot_modes, args.instance, args.instance_seed)
        benchmark.write(out)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(f'GENERATED_BOT file={out} sha256={benchmark.instance_metadata["sha256"]}')


if __name__ == '__main__':
    main()
