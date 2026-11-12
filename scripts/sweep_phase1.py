"""Paired DAG/residual ablations; every child trains fresh through run.py."""
import argparse
import csv
from dataclasses import replace
import itertools
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from main_olco import Config, parser as training_parser
from utils.run_naming import experiment_name, problem_label, run_directory_name

ABLATIONS={
    'shared-v1-hybrid':dict(policy_arch='shared-v1',policy_mode='hybrid',graph_mode='fixed'),
    'pervar-legacy-hybrid':dict(policy_arch='pervar-legacy',policy_mode='hybrid',graph_mode='fixed'),
    'pervar-dag-hybrid':dict(policy_arch='pervar-dag',policy_mode='hybrid',graph_mode='fixed'),
    'pervar-dag-dense-only':dict(policy_arch='pervar-dag',policy_mode='dense-only',graph_mode='fixed'),
    'pervar-dag-sparse-only':dict(policy_arch='pervar-dag',policy_mode='sparse-only',graph_mode='fixed'),
    'pervar-dag-learned-graph':dict(policy_arch='pervar-dag',policy_mode='hybrid',graph_mode='learned'),
    # Historical names continue to select the original shared architecture.
    'dense-only':dict(policy_arch='shared-v1',policy_mode='dense-only',beta_mode='zero',graph_mode='fixed'),
    'sparse-only':dict(policy_arch='shared-v1',policy_mode='sparse-only',beta_mode='zero',graph_mode='fixed'),
    'hybrid-fixed-beta':dict(policy_arch='shared-v1',policy_mode='hybrid',beta_mode='fixed',graph_mode='fixed'),
    'hybrid-learned-beta':dict(policy_arch='shared-v1',policy_mode='hybrid',beta_mode='learned',graph_mode='fixed'),
    'hybrid-learned-graph':dict(policy_arch='shared-v1',policy_mode='hybrid',beta_mode='learned',graph_mode='learned'),
}
DEFAULT_ABLATIONS = list(ABLATIONS)[:6]


def commands(args,root):
    for problem,instance,seed,optimizer,ablation,edge,order in itertools.product(args.problems,args.instances,args.seeds,
            args.optimizers,args.ablations,args.graph_edge_probs,args.order_modes):
        config_fields=dict(problem=problem,n=args.n,epistasis=args.epistasis,instance=instance,instance_source=args.instance_source,
            instance_path=args.instance_path,instance_seed=args.instance_seed,seed=seed,optimizer=optimizer,adam_state=args.adam_state,
            graph_edge_prob=edge,order_mode=order,budget=args.budget,batch_size=args.batch_size,hidden=args.hidden,
            layers=args.layers,embedding_dim=args.embedding_dim,lr=args.lr,graph_lr=args.graph_lr,ppo_epochs=args.ppo_epochs,
            ppo_minibatch_size=args.ppo_minibatch_size,ppo_kl_coef=args.ppo_kl_coef,graph_sparsity_coef=args.graph_sparsity_coef,
            graph_entropy_coef=args.graph_entropy_coef,beta_penalty=args.beta_penalty,beta_fixed=args.beta_fixed,
            dense_hidden=args.dense_hidden,sparse_hidden=args.sparse_hidden,pervar_layers=args.pervar_layers,
            gamma_mode=args.gamma_mode,gamma_init=args.gamma_init,gamma_fixed=args.gamma_fixed,
            gamma_penalty=args.gamma_penalty,sparse_bound=args.sparse_bound,legacy_encoding=args.legacy_encoding,
            utility=args.utility,baseline=args.baseline,reward=args.reward,device=args.device,diag_every=args.diag_every,
            cross_training=args.cross_training,posterior_perm_moves=args.posterior_perm_moves,
            posterior_dag_moves=args.posterior_dag_moves,posterior_dag_block_size=args.posterior_dag_block_size,
            posterior_global_moves=args.posterior_global_moves)
        config=Config(**{**config_fields,**ABLATIONS[ablation]})
        config.validate()
        name=run_directory_name(config)
        config=replace(config,out=str(root/name))
        command=[sys.executable,str(Path(__file__).resolve().parents[1]/'main_olco.py')]
        for field,value in config.to_dict().items():
            if value is None or isinstance(value,bool):
                continue
            command.extend(['--'+field.replace('_','-'),str(value)])
        yield command


def command_at_start(command, root):
    """Timestamp each child immediately before launch, rather than at sweep planning."""
    config=Config(**vars(training_parser().parse_args(command[2:])))
    result=list(command)
    result[result.index('--out')+1]=str(root/run_directory_name(config))
    return result


def save_fe_checkpoints(directory, targets):
    with (directory/'metrics.csv').open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    selected=[]
    for target in targets:
        eligible=[row for row in rows if int(row['fe']) <= target]
        if eligible and int(rows[-1]['fe']) >= target:
            selected.append({'requested_fe':target,**eligible[-1]})
    if selected:
        with (directory/'fe_checkpoints.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,list(selected[0]))
            writer.writeheader()
            writer.writerows(selected)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--problems',nargs='+',choices=['qubo','nk','nk3'],default=['qubo'])
    p.add_argument('--instances',nargs='+',default=['0'])
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--optimizers',nargs='+',choices=['ppo','reinforce'],default=['ppo'])
    p.add_argument('--adam-state',choices=['reset','persistent'],default='reset')
    p.add_argument('--cross-training',choices=['auto','none','posterior','prior'],default='auto')
    p.add_argument('--ablations',nargs='+',choices=list(ABLATIONS),default=DEFAULT_ABLATIONS)
    p.add_argument('--graph-edge-probs',nargs='+',type=float,default=[.05])
    p.add_argument('--order-modes',nargs='+',choices=['random','fixed'],default=['random'])
    p.add_argument('--instance-source',choices=['generated','file','rl-eda'],default='generated')
    p.add_argument('--instance-path')
    for name,default in [('n',16),('epistasis',2),('instance-seed',123),('budget',1024),('batch-size',32),
                         ('hidden',64),('layers',2),('embedding-dim',16),('dense-hidden',20),('sparse-hidden',8),
                         ('pervar-layers',2),('ppo-epochs',4),('ppo-minibatch-size',32),('diag-every',0),
                         ('posterior-perm-moves',4),('posterior-dag-moves',2),('posterior-dag-block-size',64),('posterior-global-moves',1)]:
        p.add_argument('--'+name,type=int,default=default)
    for name,default in [('lr',.001),('graph-lr',.001),('graph-sparsity-coef',0.),('graph-entropy-coef',0.),
                         ('beta-penalty',0.),('beta-fixed',.1),('gamma-init',.5),('gamma-fixed',.5),
                         ('gamma-penalty',0.),('sparse-bound',2.),('ppo-kl-coef',1.0)]:
        p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--utility',choices=['raw','normalized','rank'],default='raw')
    p.add_argument('--reward',choices=['raw','rank'],default='raw')
    p.add_argument('--baseline',choices=['ema','none'],default='ema')
    p.add_argument('--gamma-mode',choices=['learned','fixed','zero'],default='learned')
    p.add_argument('--legacy-encoding',choices=['matched-v1','masked'],default='matched-v1')
    p.add_argument('--fe-checkpoints',nargs='+',type=int,default=[500,1000,2000,5000,10000])
    p.add_argument('--device',default='auto')
    p.add_argument('--out',type=Path)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if any(target < 1 for target in args.fe_checkpoints):
        p.error('--fe-checkpoints must contain positive FE values')
    problem=problem_label(args.problems[0],args.n,args.epistasis,args.instance_source) if len(args.problems)==1 else f'mixed{args.n}-k{args.epistasis}-{args.instance_source}'
    root=args.out or Path('runs')/experiment_name('olco-sweep',problem)
    # Validate the entire plan before allocating any run directories.
    plan=list(commands(args,root))
    if not args.dry_run:
        root.mkdir(parents=True,exist_ok=False)
    for command in plan:
        command=command_at_start(command,root)
        print(subprocess.list2cmdline(command),flush=True)
        if not args.dry_run:
            subprocess.run(command,check=True)
            save_fe_checkpoints(Path(command[command.index('--out')+1]),args.fe_checkpoints)


if __name__=='__main__':
    main()
