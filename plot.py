"""Aggregate actual DAG/residual run metrics with hierarchical bootstrap intervals."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def bootstrap_interval(values, instances, seeds, samples=1000, confidence=.95):
    """Equal-weight instances after averaging seeds; hierarchical resampling."""
    values = np.asarray(values, dtype=float)
    groups = {}
    for value, instance, seed in zip(values, instances, seeds):
        groups.setdefault(str(instance), {}).setdefault(seed, []).append(value)
    arrays = [np.stack([np.mean(runs, axis=0) for runs in group.values()]) for group in groups.values()]
    center = np.mean([a.mean(0) for a in arrays], axis=0)
    if len(arrays) == 1 and len(arrays[0]) == 1:
        return center, center, center
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(samples):
        selected = rng.integers(len(arrays), size=len(arrays))
        boot.append(np.mean([arrays[i][rng.integers(len(arrays[i]),size=len(arrays[i]))].mean(0) for i in selected],axis=0))
    alpha = (1-confidence)/2
    low, high = np.quantile(boot,[alpha,1-alpha],axis=0)
    return center, low, high


def read_runs(inputs):
    paths = set()
    for item in inputs:
        path = Path(item)
        if path.name == 'config.json' and path.is_file():
            paths.add(path)
        elif path.is_dir():
            paths.update(path.rglob('config.json'))
    runs, legacy = [], 0
    for path in sorted(paths):
        config = json.loads(path.read_text(encoding='utf-8'))
        if config.get('architecture') != 'dag-residual-v1':
            legacy += 1
            continue
        if not (path.parent/'metrics.csv').is_file():
            continue
        frame = pd.read_csv(path.parent/'metrics.csv')
        if frame.empty:
            continue
        diagnostics = pd.read_csv(path.parent/'diagnostics.csv') if (path.parent/'diagnostics.csv').is_file() else pd.DataFrame()
        runs.append({'config':config,'metrics':frame,'diagnostics':diagnostics,'path':path.parent})
    if legacy:
        print(f'SKIP legacy_runs={legacy} reason=incompatible_metric_schema',flush=True)
    if not runs:
        raise ValueError('No nonempty dag-residual-v1 training logs found')
    return runs


def method(config):
    beta = f"fixed({config['beta_fixed']})" if config['beta_mode']=='fixed' else config['beta_mode']
    if config['policy_mode'] != 'hybrid':
        beta = 'unused'
    return (f"{config['policy_mode']}/beta={beta}/graph={config['graph_mode']}/{config['optimizer']}"
            f" p={config['graph_edge_prob']} {config['order_mode']}")


def problem_group(config):
    fields = ('problem','n','epistasis','instance_source','instance_seed','utility','baseline','budget','batch_size',
              'hidden','layers','embedding_dim','lr','graph_lr','grad_clip','ppo_epochs','ppo_minibatch_size','ppo_clip',
              'ppo_reduction','residual_bound','beta_penalty','graph_sparsity_coef','graph_entropy_coef','cache')
    return tuple(config[field] for field in fields)


def curves(runs, table, x, y, out, prefix, bootstrap_samples):
    groups = {}
    for run in runs:
        frame = run[table]
        if x in frame and y in frame and not frame[[x,y]].dropna().empty:
            groups.setdefault(method(run['config']),[]).append(run)
    if not groups:
        return False
    fig, ax = plt.subplots(figsize=(7.4,4.6))
    for label, selected in sorted(groups.items()):
        frames = [r[table][[x,y]].dropna().groupby(x)[y].mean().sort_index() for r in selected]
        lower, upper = max(f.index.min() for f in frames), min(f.index.max() for f in frames)
        if lower > upper:
            continue
        grid = np.unique(np.concatenate([f.index.to_numpy() for f in frames]))
        grid = grid[(grid>=lower)&(grid<=upper)]
        if len(grid)>300:
            grid=np.linspace(lower,upper,300)
        values=[f.reindex(f.index.union(grid)).sort_index().ffill().reindex(grid).to_numpy() for f in frames]
        center,low,high=bootstrap_interval(values,[r['config']['instance_id'] for r in selected],
            [r['config']['seed'] for r in selected],samples=bootstrap_samples)
        line,=ax.step(grid,center,where='post',label=label,linewidth=1.5)
        ax.fill_between(grid,low,high,step='post',color=line.get_color(),alpha=.17,linewidth=0)
    if not ax.lines:
        plt.close(fig)
        return False
    labels={'fe':'Attempted objective queries (FE)','elapsed':'Wall-clock time (s)','best':'Best-so-far fitness',
            'mean_reward':'Mean population fitness','population_hamming':'Mean normalized population Hamming distance',
            'mean_beta':'Mean beta gate','mean_num_edges':'Mean sampled DAG edge count','mean_indegree':'Mean sampled indegree',
            'ppo_kl':'Sampled conditional PPO approximate KL','ppo_clip_fraction':'Conditional PPO clip fraction'}
    ax.set_xlabel(labels.get(x,x.replace('_',' ')))
    ax.set_ylabel(labels.get(y,y.replace('_',' ')))
    ax.grid(alpha=.2)
    ax.legend(fontsize=6,frameon=False)
    fig.tight_layout()
    for extension in ('png','pdf'):
        fig.savefig(out/f'{prefix}-{y}-vs-{x}.{extension}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    return True


def aggregate(inputs,out,bootstrap_samples=1000):
    runs=read_runs(inputs)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    groups={}
    for run in runs:
        groups.setdefault(problem_group(run['config']),[]).append(run)
    manifest=[]
    metrics=['best','mean_reward','mean_beta','min_beta','max_beta','mean_num_edges','mean_indegree',
             'graph_entropy','population_hamming','policy_entropy','ppo_kl','ppo_clip_fraction',
             'sparse_grad_norm','dense_grad_norm','beta_grad_norm','graph_grad_norm','policy_loss','graph_loss']
    for index,(key,selected) in enumerate(sorted(groups.items())):
        prefix=f'{key[0]}-n{key[1]}-t{key[2]}-group{index}'
        for metric in metrics:
            curves(selected,'metrics','fe',metric,out,prefix,bootstrap_samples)
        curves(selected,'metrics','elapsed','best',out,prefix,bootstrap_samples)
        for metric in ['proposal_structure_ess','cross_structure_log_prob_std']:
            curves(selected,'diagnostics','fe',metric,out,prefix,bootstrap_samples)
        manifest.append({'prefix':prefix,'group_key':list(key),'runs':[str(r['path']) for r in selected]})
    (out/'manifest.json').write_text(json.dumps({'groups':manifest,'ci':'95% hierarchical instance/seed bootstrap',
        'bootstrap_samples':bootstrap_samples},indent=2),encoding='utf-8')
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs='+')
    p.add_argument('--out',default='figures')
    p.add_argument('--bootstrap-samples',type=int,default=1000)
    args=p.parse_args()
    if args.bootstrap_samples<1:
        p.error('bootstrap-samples must be positive')
    try:
        out=aggregate(args.inputs,args.out,args.bootstrap_samples)
    except (ValueError,FileExistsError) as error:
        p.error(str(error))
    print(f'PLOTS out={out}')


if __name__=='__main__':
    main()
