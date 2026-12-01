"""Paired continuous runs through run.py; each child timestamps itself at start."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from main_olco import Config,OBJECTIVE_IDS,parser as training_parser


def main():
    cli=training_parser()
    cli.description=__doc__
    cli.add_argument('--instances',nargs='+')
    cli.add_argument('--seeds',nargs='+',type=int)
    cli.add_argument('--objectives',nargs='+',choices=OBJECTIVE_IDS)
    cli.add_argument('--cross-training-modes',nargs='+',choices=['none','prior','low-pop-likelihood','posterior'])
    cli.add_argument('--latent-pairings',nargs='+',choices=['random','hungarian','lookahead'])
    cli.add_argument('--dry-run',action='store_true')
    values=vars(cli.parse_args())
    instances=values.pop('instances');seeds=values.pop('seeds')
    objectives=values.pop('objectives')
    modes=values.pop('cross_training_modes');pairings=values.pop('latent_pairings')
    dry=values.pop('dry_run');base=Config(**values)
    children=[replace(base,instance=i,seed=s,objective=o,cross_training=m,latent_pairing=p).validate()
              for i,s,o,m,p in product(instances or [base.instance],seeds or [base.seed],
                 objectives or [base.objective],modes or [base.cross_training],pairings or [base.latent_pairing])]
    if base.out and len(children)>1:
        cli.error('Omit --out for multi-run sweeps: children use automatic names at their actual start time')
    for child in children:
        command=[sys.executable,str(Path(__file__).resolve().parents[1]/'run.py')]
        for key,value in child.to_dict().items():
            if value is None or value is False:continue
            command.append('--'+key.replace('_','-'))
            if value is not True:command.append(str(value))
        if dry:print(subprocess.list2cmdline(command),flush=True)
        else:subprocess.run(command,check=True)


if __name__=='__main__':main()
