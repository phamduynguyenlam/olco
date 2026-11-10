"""Frozen structural specialization diagnostics (permutation + DAG)."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main_olco import Config
from utils.diagnostics import diagnose_checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--num-structures',type=int,default=32)
    p.add_argument('--samples-per-structure',type=int,default=100)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='auto')
    p.add_argument('--out')
    args=p.parse_args()
    try:
        diagnose_checkpoint(Config(mode='diagnose-structure',checkpoint=args.checkpoint,diag_structures=args.num_structures,
            diag_samples=args.samples_per_structure,seed=args.seed,device=args.device,out=args.out))
    except (ValueError,FileExistsError,FileNotFoundError) as error:
        p.error(str(error))


if __name__=='__main__':
    main()
