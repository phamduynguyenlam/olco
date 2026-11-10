"""Paired DAG/residual ablations; every child trains fresh through run.py."""
import argparse
from dataclasses import replace
from datetime import datetime
import itertools
from pathlib import Path
import subprocess
import sys
from uuid import uuid4
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from main_olco import Config

ABLATIONS={
    'dense-only':dict(policy_mode='dense-only',beta_mode='zero',graph_mode='fixed'),
    'sparse-only':dict(policy_mode='sparse-only',beta_mode='zero',graph_mode='fixed'),
    'hybrid-fixed-beta':dict(policy_mode='hybrid',beta_mode='fixed',graph_mode='fixed'),
    'hybrid-learned-beta':dict(policy_mode='hybrid',beta_mode='learned',graph_mode='fixed'),
    'hybrid-learned-graph':dict(policy_mode='hybrid',beta_mode='learned',graph_mode='learned'),
}


def commands(args,root):
    for problem,instance,seed,optimizer,ablation,edge,order in itertools.product(args.problems,args.instances,args.seeds,
            args.optimizers,args.ablations,args.graph_edge_probs,args.order_modes):
        config=Config(problem=problem,n=args.n,epistasis=args.epistasis,instance=instance,instance_source=args.instance_source,
            instance_path=args.instance_path,instance_seed=args.instance_seed,seed=seed,optimizer=optimizer,
            graph_edge_prob=edge,order_mode=order,budget=args.budget,batch_size=args.batch_size,hidden=args.hidden,
            layers=args.layers,embedding_dim=args.embedding_dim,lr=args.lr,graph_lr=args.graph_lr,ppo_epochs=args.ppo_epochs,
            ppo_minibatch_size=args.ppo_minibatch_size,graph_sparsity_coef=args.graph_sparsity_coef,
            graph_entropy_coef=args.graph_entropy_coef,beta_penalty=args.beta_penalty,beta_fixed=args.beta_fixed,
            utility=args.utility,baseline=args.baseline,device=args.device,diag_every=args.diag_every,**ABLATIONS[ablation])
        config.validate()
        name=f'{problem}-n{args.n}-t{args.epistasis}-{optimizer}-{ablation}-p{edge}-{order}-i{instance}-s{seed}'
        config=replace(config,out=str(root/name))
        command=[sys.executable,str(Path(__file__).resolve().parents[1]/'main_olco.py')]
        for field,value in config.to_dict().items():
            if value is None or isinstance(value,bool):
                continue
            command.extend(['--'+field.replace('_','-'),str(value)])
        yield command


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--problems',nargs='+',choices=['qubo','nk','nk3'],default=['qubo'])
    p.add_argument('--instances',nargs='+',default=['0'])
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--optimizers',nargs='+',choices=['ppo','reinforce'],default=['ppo'])
    p.add_argument('--ablations',nargs='+',choices=list(ABLATIONS),default=list(ABLATIONS))
    p.add_argument('--graph-edge-probs',nargs='+',type=float,default=[.05])
    p.add_argument('--order-modes',nargs='+',choices=['random','fixed'],default=['random'])
    p.add_argument('--instance-source',choices=['generated','file','rl-eda'],default='generated')
    p.add_argument('--instance-path')
    for name,default in [('n',16),('epistasis',2),('instance-seed',123),('budget',1024),('batch-size',32),
                         ('hidden',64),('layers',2),('embedding-dim',16),('ppo-epochs',4),('ppo-minibatch-size',32),('diag-every',0)]:
        p.add_argument('--'+name,type=int,default=default)
    for name,default in [('lr',.001),('graph-lr',.001),('graph-sparsity-coef',0.),('graph-entropy-coef',0.),
                         ('beta-penalty',0.),('beta-fixed',.1)]:
        p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--utility',choices=['raw','normalized','rank'],default='raw')
    p.add_argument('--baseline',choices=['ema','none'],default='ema')
    p.add_argument('--device',default='auto')
    p.add_argument('--out',type=Path)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    root=args.out or Path('runs')/f'dag-sweep-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}'
    # Validate the entire plan before allocating any run directories.
    plan=list(commands(args,root))
    if not args.dry_run:
        root.mkdir(parents=True,exist_ok=False)
    for command in plan:
        print(subprocess.list2cmdline(command),flush=True)
        if not args.dry_run:
            subprocess.run(command,check=True)


if __name__=='__main__':
    main()
