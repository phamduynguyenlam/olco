"""Aggregate real run logs with hierarchical bootstrap confidence intervals."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bootstrap_interval(values, instances, seeds, samples=1000, confidence=.95):
    """Average seeds within each instance, then weight instances equally.

    Resample instances and seeds hierarchically; repeated runs with the same
    seed and instance are averaged first. No CI is fabricated for one run.
    values is [runs, points].
    """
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
        if path.name == "config.json" and path.is_file():
            paths.add(path)
        elif path.is_dir():
            paths.update(path.rglob("config.json"))
    runs = []
    for path in sorted(paths):
        if not (path.parent/"metrics.csv").is_file():
            continue
        config = json.loads(path.read_text())
        metrics = pd.read_csv(path.parent/"metrics.csv")
        if metrics.empty:
            continue
        diagnostics = pd.read_csv(path.parent/"diagnostics.csv") if (path.parent/"diagnostics.csv").is_file() else pd.DataFrame()
        runs.append({"config":config,"metrics":metrics,"diagnostics":diagnostics,"path":path.parent})
    if not runs:
        raise ValueError("No nonempty training logs found")
    return runs


def method(config, include_size=True, include_mc=True):
    name = f"{config['latent']}/{config['estimator']}"
    if include_size and config['latent'] in ('categorical','fixed-permutation'):
        name += f" K={config['num_latents']}"
    if include_size and config['latent'] == 'continuous':
        name += f" d={config['latent_dim']}"
    if include_mc and (config['estimator'] == 'mc' or (config['estimator']=='cross-is' and config['latent'] in ('continuous','random-permutation'))):
        name += f" L={config['mc_latents']}"
    if config.get('importance_clip') is not None:
        name += f" clip={config['importance_clip']}"
    if config.get('updates_per_batch',1) != 1:
        name += f" updates={config['updates_per_batch']}"
    return name


def problem_group(config):
    # Separate objective, budget, and training ablations; never mix problem sizes.
    return (config['problem'],config['n'],config['epistasis'],config['instance_source'],config['instance_seed'],
            config['utility'],config['baseline'],config['budget'],config['batch_size'],
            config['hidden'],config['layers'],config['embedding_dim'],config['lr'],config.get('grad_clip',10),config.get('cache',False))


def save_figure(fig, out, name):
    fig.tight_layout()
    for extension in ('png','pdf'):
        fig.savefig(out/f"{name}.{extension}",dpi=300,bbox_inches='tight')
    plt.close(fig)


def curves(runs, table, x, y, out, prefix, bootstrap_samples):
    by_method = {}
    for run in runs:
        frame = run[table]
        if x in frame and y in frame and not frame[[x,y]].dropna().empty:
            by_method.setdefault(method(run['config'],include_mc=x!='latent_computation_budget'),[]).append(run)
    if not by_method:
        return False
    fig, ax = plt.subplots(figsize=(6.4,4.2))
    for label, selected in sorted(by_method.items()):
        frames = [r[table][[x,y]].dropna().groupby(x)[y].mean().sort_index() for r in selected]
        if x == 'latent_computation_budget':
            # Different L values have disjoint x coordinates. Aggregate each
            # actual recorded budget instead of inventing interpolated MSEs.
            grid = np.unique(np.concatenate([f.index.to_numpy() for f in frames]))
            centers, lows, highs = [], [], []
            for point in grid:
                available = [(r,f) for r,f in zip(selected,frames) if point in f.index]
                center,low,high = bootstrap_interval([[f.loc[point]] for r,f in available],
                    [r['config']['instance_id'] for r,f in available], [r['config']['seed'] for r,f in available],samples=bootstrap_samples)
                centers.append(center[0]); lows.append(low[0]); highs.append(high[0])
            line, = ax.plot(grid,centers,'o-',label=label,linewidth=1.5)
            ax.fill_between(grid,lows,highs,color=line.get_color(),alpha=.17,linewidth=0)
            continue
        lower, upper = max(f.index.min() for f in frames), min(f.index.max() for f in frames)
        if lower > upper:
            continue
        grid = np.unique(np.concatenate([f.index.to_numpy() for f in frames]))
        grid = grid[(grid>=lower)&(grid<=upper)]
        # Keep wall-clock figures bounded in size.
        if len(grid)>300:
            grid = np.linspace(lower,upper,300)
        values = [f.reindex(f.index.union(grid)).sort_index().ffill().reindex(grid).to_numpy() for f in frames]
        center, low, high = bootstrap_interval(values,[r['config']['instance_id'] for r in selected],
                                                [r['config']['seed'] for r in selected],samples=bootstrap_samples)
        line, = ax.step(grid,center,where='post',label=label,linewidth=1.5)
        ax.fill_between(grid,low,high,step='post',color=line.get_color(),alpha=.17,linewidth=0)
    if not ax.lines:
        plt.close(fig)
        return False
    labels = {'fe':'Attempted objective queries (FE)','elapsed':'Wall-clock time (s)',
              'best':'Best-so-far fitness','mean_reward':'Mean sampled reward','grad_var':'Gradient variance (trace)',
              'grad_mse':'Gradient MSE to raw-fitness reference','latent_computation_budget':'Conditional variable predictions per replicate',
              'latent_ess':'Latent posterior ESS','latent_overlap':'Posterior overlap','importance_ess':'Importance ESS'}
    ax.set_xlabel(labels.get(x,x))
    ax.set_ylabel(labels.get(y,y))
    ax.grid(alpha=.2)
    ax.legend(fontsize=7,frameon=False)
    save_figure(fig,out,f"{prefix}-{y}-vs-{x}")
    return True


def final_size_plot(runs,out,prefix,samples):
    for kinds,field,axis in [(('categorical','fixed-permutation'),'num_latents','Finite latent count'),
                             (('continuous',),'latent_dim','Continuous latent dimension')]:
        groups = {}
        for run in runs:
            c = run['config']
            if c['latent'] in kinds and run['metrics']['fe'].iloc[-1] == c['budget']:
                groups.setdefault(method(c,False),{}).setdefault(c[field],[]).append(run)
        if not groups:
            continue
        fig,ax = plt.subplots(figsize=(6.4,4.2))
        for label, sizes in sorted(groups.items()):
            xs, means, lows, highs = [],[],[],[]
            for size, selected in sorted(sizes.items()):
                values = np.array([[r['metrics']['best'].iloc[-1]] for r in selected])
                center,low,high = bootstrap_interval(values,[r['config']['instance_id'] for r in selected],
                                                       [r['config']['seed'] for r in selected],samples=samples)
                xs.append(size); means.append(center[0]); lows.append(low[0]); highs.append(high[0])
            ax.plot(xs,means,'o-',label=label)
            ax.fill_between(xs,lows,highs,alpha=.17)
        ax.set_xlabel(axis); ax.set_ylabel('Final best-so-far fitness'); ax.grid(alpha=.2)
        ax.legend(fontsize=7,frameon=False)
        save_figure(fig,out,f"{prefix}-final-vs-{field}")


def aggregate(inputs, out, bootstrap_samples=1000):
    runs = read_runs(inputs)
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    groups = {}
    for run in runs:
        groups.setdefault(problem_group(run['config']),[]).append(run)
    manifest = []
    for number,(key,selected) in enumerate(sorted(groups.items())):
        prefix = f"{key[0]}-n{key[1]}-k{key[2]}-group{number}"
        for table,x,y in [('metrics','fe','best'),('metrics','fe','mean_reward'),('metrics','elapsed','best'),
                          ('diagnostics','latent_computation_budget','grad_mse'),('diagnostics','fe','grad_var'),
                          ('diagnostics','fe','latent_ess'),('diagnostics','fe','latent_overlap'),('diagnostics','fe','importance_ess')]:
            curves(selected,table,x,y,out,prefix,bootstrap_samples)
        final_size_plot(selected,out,prefix,bootstrap_samples)
        manifest.append({'prefix':prefix,'group_key':list(key),'runs':[str(r['path']) for r in selected]})
    (out/'manifest.json').write_text(json.dumps({'groups':manifest,'ci':'95% hierarchical bootstrap over instances then seeds',
                                               'bootstrap_samples':bootstrap_samples},indent=2),encoding='utf-8')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs='+',help='Run or sweep directories, searched recursively')
    p.add_argument('--out',default='figures',help='New figure directory; must not already exist')
    p.add_argument('--bootstrap-samples',type=int,default=1000)
    args = p.parse_args()
    if args.bootstrap_samples < 1:
        p.error('bootstrap-samples must be positive')
    try:
        path = aggregate(args.inputs,args.out,args.bootstrap_samples)
    except (ValueError,FileExistsError) as error:
        p.error(str(error))
    print(f"PLOTS out={path}")


if __name__ == '__main__':
    main()
