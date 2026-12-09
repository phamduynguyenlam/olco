"""Run three controlled research cells sequentially, preserving all research outputs.

python scripts/run_diagnostic_comparison.py --device cuda:0
"""
import argparse
from contextlib import redirect_stdout
import csv
import gc
import json
from pathlib import Path
import sys
import traceback

# This environment needs NumPy's OpenMP runtime loaded before PyTorch.
import numpy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from environment.runner import train
from main_olco import Config
from utils.run_naming import experiment_name, problem_label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--seed',type=int,default=0)
    args = parser.parse_args()
    common = dict(problem='qubo',n=128,epistasis=5,instance='1',seed=args.seed,
        device=args.device,latent_dim=16,hidden=64,layers=2,budget=10000,batch_size=10,
        ppo_epochs=50,lr=.001,reward='rank',ppo_kl_coef=1.,ppo_entropy_coef=0.,
        grad_clip=10.,ppo_uniform_mix=.005,transfer_teacher='empirical',
        replay_selection='top',replay_temperature=.5,transfer_teacher_normalization='rank',
        transfer_weight='fixed',transfer_samples=2,log_every=10,save_every=100)
    cells = [dict(name='nll-control',transfer_loss='nll',replay_coef=1.,transfer_density_lambda=0.),
             dict(name='nll-density',transfer_loss='nll',replay_coef=1.,transfer_density_lambda=.5),
             dict(name='relative',transfer_loss='relative',replay_coef=.01,transfer_density_lambda=0.)]
    out = ROOT/'runs'/experiment_name('diagnostic-comparison',
        problem_label('qubo',128,5,'rl-eda','1',args.seed))
    out.mkdir(parents=True,exist_ok=False)
    manifest = dict(status='running',protocol='Three exploratory cells; one instance and seed; sequential GPU runs',
        common=common,cells=[dict(**cell,status='queued') for cell in cells],
        notes=['Relative uses eta=0.1 and coefficient 0.01; this is a diagnostic configuration, not a tuned loss comparison.',
               'Uniform mixture is fixed at 0.005 in every cell, overriding relative default 0.02.',
               'Gradient probes add two read-only actor/auxiliary observations per eligible population, with zero extra FE.',
               'Terminal and metrics.txt use log_every=10; CSV stores every population.'])

    def save():
        path=out/'manifest.json'
        temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        temporary.replace(path)

    save()
    print(f'COMPARISON out={out}',flush=True)
    initial_hash=None
    results=[]
    for cell in manifest['cells']:
        cell['status']='running'
        save()
        config=Config(**(common|{k:v for k,v in cell.items() if k not in ('name','status')})).validate()
        try:
            with (out/(cell['name']+'.console.log')).open('w',encoding='utf-8',buffering=1) as stream:
                with redirect_stdout(stream):
                    summary=train(config)
            cell.update(status='complete',out=summary['out'],best=summary['best'],best_by_fe=summary['best_by_fe'])
            current_hash=summary['initial_backbone_sha256']
            if initial_hash is None:
                initial_hash=current_hash
            if current_hash!=initial_hash:
                raise RuntimeError('Initial backbone mismatch between comparison cells')
            cell['initial_backbone_sha256']=current_hash
            results.append(dict(name=cell['name'],out=summary['out'],
                **{f'best_{fe}':summary['best_by_fe'].get(str(fe)) for fe in (1000,2000,5000,10000)},
                elapsed=summary['elapsed'],duplicate_rate=summary['duplicate_rate']))
            with (out/'comparison.csv').open('w',encoding='utf-8',newline='') as fd:
                writer=csv.DictWriter(fd,fieldnames=list(results[0]))
                writer.writeheader();writer.writerows(results)
            save()
            print(f"COMPLETE name={cell['name']} best={summary['best']} out={summary['out']}",flush=True)
        except BaseException as error:
            cell.update(status='failed',error=repr(error))
            manifest['status']='failed'
            save()
            traceback.print_exc()
            raise
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    manifest['status']='complete'
    save()


if __name__=='__main__':
    main()
