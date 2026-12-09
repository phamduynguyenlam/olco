"""Aggregate continuous OLCO logs with hierarchical instance/seed bootstrap intervals."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
# Historical identifiers are read only to keep plotting archived results.
DIFFUSION_POSTERIOR_OBJECTIVES = ('diffusion-posterior-ppo','diffusion-posterior-ppo-replay')
POSTERIOR_OBJECTIVES = ('continuous-posterior-ppo','continuous-posterior-ppo-replay',*DIFFUSION_POSTERIOR_OBJECTIVES)
REPLAY_OBJECTIVES = ('continuous-posterior-ppo-replay','diffusion-posterior-ppo-replay')
HISTORICAL_RL_EDA_ID = 'rl-eda-per-bit-v1'
HISTORICAL_OBJECTIVE_IDS = {
    'rl-eda':HISTORICAL_RL_EDA_ID,'joint-ratio':'joint-ratio-reverse-kl-v1',
    **{objective:f'{objective}-v1' for objective in (*POSTERIOR_OBJECTIVES,'diffusion-weighted-elbo','prior-ppo')},
}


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
        config = json.loads(path.read_text(encoding='utf-8-sig'))
        baseline = config.get('type_strategy')=='RL_EDA' and 'type_problem' in config
        if baseline:
            config.update(problem=config['type_problem'].lower(),n=config['dim'],
                          epistasis=config['type_instance'],objective='rl-eda',
                          objective_id='rl-eda-baseline',policy_arch='rl-eda-baseline',
                          instance=config.get('instance',config.get('first_instance',0)),
                          instance_source='baseline',
                          hidden=config.get('nh'),layers=config.get('numberHiddenLayersG'),
                          ppo_epochs=config.get('nb_train'),batch_size=config.get('lambda_'))
            config.setdefault('instance_id',config['instance_metadata'].get('source',path.parent.name)
                              if config.get('instance_metadata') else path.parent.name)
            if not (path.parent/'metrics.csv').is_file():
                continue
            frame = pd.read_csv(path.parent/'metrics.csv')
            if not frame.empty:
                runs.append({'config':config,'metrics':frame,'path':path.parent})
            continue
        architecture = config.get('architecture_id',config.get('architecture'))
        if architecture not in ('continuous-ar-v1','masked-diffusion-v1','unconditional-ar-v1'):
            legacy += 1
            continue
        config.setdefault('policy_arch','ar' if architecture=='unconditional-ar-v1' else architecture.removesuffix('-v1'))
        config.setdefault('objective','rl-eda')
        if architecture=='continuous-ar-v1' and config['objective']=='rl-eda' and 'objective_id' not in config and config.get('reward') in (None,'raw'):
            config['reward']='rank'
        config.setdefault('objective_id',HISTORICAL_OBJECTIVE_IDS.get(config['objective'],config['objective']))
        if not (path.parent/'metrics.csv').is_file():
            continue
        frame = pd.read_csv(path.parent/'metrics.csv')
        if frame.empty:
            continue
        runs.append({'config':config,'metrics':frame,'path':path.parent})
    if legacy:
        print(f'SKIP legacy_runs={legacy} reason=incompatible_metric_schema',flush=True)
    if not runs:
        raise ValueError('No nonempty supported continuous OLCO training logs found')
    return runs


def method(config):
    if config.get('objective_id')=='rl-eda-baseline':
        return (f"RL-EDA/{config.get('train_pairing','independent')}"
                f"/h={config.get('hidden')}/L={config.get('layers')}"
                f"/instances={config.get('nb_instances_test')}/restarts={config.get('nb_restarts')}"
                f"/replay={config.get('replay_coef',0)}/history={config.get('history_context',False)}"
                f"/fitness={config.get('instance_metadata',{}).get('fitness','default')}")
    if config.get('algorithm')=='replay-ct-nll':
        return (f"replay-ct-nll/h={config['hidden']}/layers={config['layers']}/d={config['latent_dim']}"
                f"/prior={config['transfer_teacher_normalization']}/T={config['replay_temperature']:g}"
                f"/density={config['transfer_density_lambda']:g}/margin={config['transfer_margin_schedule']}"
                f"/selection={config['replay_selection']}/capacity={config['replay_capacity']}"
                f"/delta={config['transfer_delta']:g}/replay={config['replay_coef']:g}"
                f"/fresh={config['fresh_ppo_coef']:g}/kl={config['ppo_kl_coef']:g}")
    if config.get('algorithm')=='teacher-nll':
        return (f"teacher-nll/{config['classifier_type']}/{config['teacher_score_transform']}"
                f"/power={config.get('teacher_score_power',1):g}/prior={config['teacher_prior']}"
                f"/proposal={config['teacher_proposal']}/margin={config['classifier_margin_schedule']}"
                f"/M={config['teacher_candidates']}/K={config['transfer_samples']}"
                f"/h={config['hidden']}/layers={config['layers']}/kl={config['ppo_kl_coef']:g}")
    margin_label = '/tau=warmup-range' if config.get('classifier_margin_schedule')=='warmup-range' else ''
    power = config.get('teacher_score_power',1.)
    power_label = f'/power={power:g}' if power!=1 else ''
    if config.get('training_objective')=='expert-ppo':
        return f"expert-ppo/value={config['value_expert_lr']:g}/gate={config['gate_expert_lr']:g}"
    if config.get('training_objective')=='grouped-ppo':
        return (f"grouped-ppo/{config['group_ppo_mode']}/K={config['ppo_groups']}"
                f"/clip={config['surrogate_clipping']}/kl={config['ppo_kl_coef']:g}"
                f"/width={config['hidden']}/layers={config['layers']}")
    rank = ''
    if config.get('classifier_signal')=='rank':
        rank = (f"/classifier-rank={config['classifier_rank_window']}"
                f"/rho={config['classifier_rank_rho']:g}/kappa={config['classifier_rank_kappa']:g}")
    if config.get('actor_objective','hybrid')!='hybrid':
        if config.get('actor_objective')=='variational-nll':
            return (f"variational-nll/prior={config['teacher_prior']}"
                    f"/proposal={config.get('variational_proposal','snapshot-mixture')}"
                    f"/M={config['teacher_candidates']}/beta={config['teacher_score_power']:g}"
                    f"/eps={config['variational_proposal_uniform_prob']:g}"
                    f"/updates={config['variational_refreshes']}x{config['variational_steps_per_refresh']}"
                    f"/draws={config['transfer_samples']}/lr={config['lr']:g}{margin_label}")
        if config.get('actor_objective')=='acquisition-ppo':
            return (f"acquisition-ppo/M={config['teacher_candidates']}"
                    f"/sampler={config.get('acquisition_sampler','panel')}"
                    f"/{config.get('teacher_score_transform','power')}={config['teacher_score_power']:g}"
                    f"/floor={config['teacher_prob_floor']:g}/delta={config['transfer_delta']:g}"
                    f"/kl={config['ppo_kl_coef']:g}/clip={config['actor_surrogate_clipping']}"
                    f"/width={config['hidden']}/layers={config['layers']}/lr={config['lr']:g}{margin_label}")
        if config.get('objective_id')=='teacher-ppo-empirical-v1':
            return (f"teacher-ppo/empirical/{config['transfer_teacher_normalization']}"
                    f"/T={config['replay_temperature']:g}/pool={config['replay_pool_size']}"
                    f"/capacity={config['replay_capacity']}/selection={config['replay_selection']}"
                    f"/S={config['teacher_actor_samples']}/margin={config['transfer_margin_schedule']}"
                    f"/delta={config['transfer_delta']:g}/kl={config['ppo_kl_coef']:g}"
                    f"/clip={config['actor_surrogate_clipping']}/lr={config['lr']:g}")
        history = (f"/history={config['history_window']}x{config['history_hidden']}x{config['history_dim']}"
                   if config.get('history_context') else '')
        actor_samples = f"/S={config['teacher_actor_samples']}" if config['actor_objective']=='teacher-ppo' else ''
        prior = (f"prior={config['teacher_prior']}" if config.get('objective_id','').startswith('teacher-nll')
                 and config['objective_id'].endswith('-v3') else f"proposal-uniform={config['teacher_uniform_prob']:g}")
        return (f"{config['actor_objective']}/{prior}"
                f"/M={config['teacher_candidates']}{actor_samples}"
                f"/floor={config['teacher_prob_floor']:g}/draws={config['transfer_samples']}"
                f"/warmup={config['teacher_warmup_actor']}/kl={config['ppo_kl_coef']:g}"
                f"/clip={config['actor_surrogate_clipping']}/lr={config['lr']:g}"
                f"/order={config.get('teacher_order','natural')}/kl-dir={config.get('kl_direction','live||behavior')}"
                f"{rank}{history}{power_label}{margin_label}")
    if config.get('training_objective')=='pairwise':
        mode = config['transfer_scale_mode']
        scale = config['transfer_scale'] if mode=='fixed' else config['transfer_scale_window']
        label = (f"pairwise/{config['pairwise_source']}/eta={config['transfer_eta']:g}/{mode}={scale:g}"
                 f"/width={config['hidden']}/layers={config['layers']}/mix={config['ppo_uniform_mix']:g}")
        if config['pairwise_source']=='fresh-replay':
            label += (f"/pool={config['replay_pool_size']}/capacity={config['replay_capacity']}"
                      f"/selection={config['replay_selection']}")
        return label
    if config.get('replay_variant')=='conditional-transfer':
        loss = config.get('transfer_loss','nll')
        teacher = config.get('transfer_teacher','empirical')
        proposal = (f"prior={config['teacher_prior']}/floor={config['teacher_prob_floor']:g}"
                    f"/evaluation={config.get('teacher_evaluation','synthetic')}"
                    if config.get('objective_id') in ('hybrid-classifier-sampled-nll-v1','hybrid-classifier-verified-nll-v1')
                    else f"u={config.get('teacher_uniform_prob',.1):g}/mass={config.get('teacher_min_mass',.001):g}")
        prior = (f"/teacher=classifier/M={config['teacher_candidates']}/{proposal}"
                 f"/warmup={config['classifier_warmup_fe']}"
                 f"/clf={config['classifier_hidden']}x2/{config['classifier_steps']}x{config['classifier_batch_size']}"
                 f"/clf-lr={config['classifier_lr']:g}{power_label}{margin_label}"
                 if teacher=='classifier' else
                 f"/teacher={config.get('transfer_teacher_normalization','raw')}"
                 f"/T={config.get('replay_temperature',1.):g}")
        if teacher=='empirical' and config.get('transfer_density_lambda',0)>0:
            prior += f"/lambda={config['transfer_density_lambda']:g}/h={config['transfer_density_bandwidth']:g}"
        if config.get('transfer_margin_schedule')=='retained-mass':
            prior += (f"/margin=retained-mass/{config['transfer_margin_retain']:g}"
                      f"/{config['transfer_margin_anchor_fraction']:g}/{config['transfer_margin_rise']:g}"
                      f"/warmup={config['transfer_margin_warmup_fe']}")
        label = (f"conditional-transfer/{loss}/width={config.get('hidden',64)}"
                 f"/pool={config.get('replay_pool_size',512)}/capacity={config['replay_capacity']}"
                 f"/selection={config.get('replay_selection','diverse')}"
                 f"{prior}"
                 f"/fresh={config.get('fresh_ppo_coef',1.):g}/coef={config['replay_coef']:g}"
                 f"/weight={config['transfer_weight']}/target={config['transfer_grad_ratio']:g}"
                 f"/delta={config['transfer_delta']:g}/samples={config['transfer_samples']}"
                 f"/clip={config.get('surrogate_clipping','on')}")
        if loss=='relative':
            scale = config['transfer_scale'] if config['transfer_scale_mode']=='fixed' else config['transfer_scale_window']
            label += f"/eta={config['transfer_eta']:g}/{config['transfer_scale_mode']}={scale:g}"
        return label+rank
    if config.get('objective')=='prior-ppo':
        return f"prior-ppo/{config['prior_mode']}/coef={config['prior_coef']:g}"
    local = ''
    if config.get('objective') in POSTERIOR_OBJECTIVES:
        ratio = config.get('ppo_ratio_reference','training')
        kl = config.get('ppo_kl_reference','training')
        clip = config.get('surrogate_clipping','on')
        local = f'/ratio={ratio}/kl={kl}/clip={clip}'
        if config.get('policy_arch')=='continuous-ar':
            variant = config.get('replay_variant','baseline')
            context = {'fresh-generation':'generation','both-generation':'generation',
                       'latent-off':'zero','replay-only':'none'}.get(variant,'posterior')
            local += f"/fresh={config.get('fresh_training_context',context)}"
    if config.get('objective') in REPLAY_OBJECTIVES:
        variant = config.get('replay_variant','baseline')
        label = (f"{config['objective']}/{variant}/capacity={config['replay_capacity']}/coef={config['replay_coef']}"
                 f"/mh={config['posterior_mh_steps']}/refresh={config['posterior_refresh_every']}")
        label += f"/selection={config.get('replay_selection','diverse')}"
        if config.get('policy_arch')=='continuous-ar':
            conditioning = config.get('latent_conditioning','linear')
            label += f"/{conditioning}/width={config.get('hidden',64)}"
            if conditioning=='bilinear':
                label += f"/rank={config.get('latent_interaction_rank',4)}"
        if variant=='balanced':
            label += f"/eps={config['replay_ot_eps']:g}/iters={config['replay_ot_iters']}"
        if variant=='preference-transfer':
            label += f"/fresh-ppo-coef={config.get('fresh_ppo_coef',1.):g}"
        return label+local
    if config.get('objective') in POSTERIOR_OBJECTIVES:
        return f"{config['objective']}/mh={config['posterior_mh_steps']}/refresh={config['posterior_refresh_every']}{local}"
    if config.get('policy_arch')=='masked-diffusion':
        return f"{config['objective']}/{config['trajectory_training']}/refresh={config['trajectory_refresh_every']}"
    if config.get('objective')=='joint-ratio':
        return (f"joint-ratio/{config['reward']}/prior/reverse-KL={config['ppo_kl_coef']:g}"
                f"/refresh={config['latent_refresh_every']}/floor={config['probability_floor']:g}")
    cross=config.get('cross_training','none')
    pairing=config.get('latent_pairing','random')
    cost=config.get('latent_pairing_cost','logprob')
    kl=config.get('kl_reference',config.get('ppo_kl_reference','generation'))
    label=f"{cross}/{pairing}/{cost}/kl={kl}/floor={config.get('probability_floor',0):g}"
    label+=f"/M={config.get('latent_candidates',40)}/refresh={config.get('latent_refresh_every',5)}"
    if config.get('mi_coef',0)>0:
        label+=f"/mi={config['mi_coef']:g}"
    if config.get('permutation_mode','fixed')!='fixed':
        label+=f"/permutation={config['permutation_mode']}"
    if pairing=='sinkhorn-soft':
        label+=f"/eps={config.get('ot_eps',.1):g}/iters={config.get('ot_max_iters',200)}/chunk={config.get('soft_coupling_chunk_size',1)}"
    if pairing=='lookahead':
        label+=f"/{config.get('lookahead_selector','nonlinear')}/H={config.get('lookahead_steps',1)}/Kc={config.get('lookahead_candidates',8)}"
        label+=f"/ESS={config.get('lookahead_ess_ratio',.5)}/trust={config.get('lookahead_max_probe_kl',.1)}"
    return label


def algorithm_name(config):
    """Short algorithm name for figure legends, independent of grouping."""
    algorithm = config.get('algorithm')
    actor = config.get('actor_objective')
    objective = config.get('objective','')
    if algorithm=='teacher-nll' or actor=='teacher-nll':
        return 'Teacher-NLL'
    if algorithm=='replay-ct-nll' or config.get('replay_variant')=='conditional-transfer':
        return 'CT-NLL' if config.get('transfer_loss','nll')=='nll' else 'CT-Relative'
    names = {'teacher-ppo':'Teacher-PPO','acquisition-ppo':'Acquisition-PPO',
             'variational-nll':'Variational-NLL'}
    if actor in names:
        return names[actor]
    if objective=='rl-eda' or config.get('type_strategy') in ('RL_EDA','RL-EDA'):
        fitness = config.get('instance_metadata',{}).get('fitness','')
        return 'RL-EDA (mean 3 repeats)' if 'mean' in fitness and 'repeat' in fitness else 'RL-EDA'
    if config.get('training_objective')=='expert-ppo':
        return 'Expert-PPO'
    if config.get('training_objective')=='grouped-ppo':
        return 'Grouped-PPO'
    return {'continuous-posterior-ppo':'Posterior-PPO',
            'continuous-posterior-ppo-replay':'Posterior-PPO + replay',
            'joint-ratio':'Joint-ratio','prior-ppo':'Prior-PPO'}.get(objective,objective or algorithm or 'OLCO')


def legend_labels(groups):
    """Keep method grouping intact while distinguishing short-name collisions."""
    families = {}
    for key,runs in groups.items():
        families.setdefault(algorithm_name(runs[0]['config']),[]).append(key)
    labels = {}
    fields = (('hidden','h'),('layers','L'),('latent_dim','z'),
              ('classifier_type','classifier'),('teacher_order','order'),
              ('teacher_score_power','beta'),('transfer_density_lambda','density'),
              ('fresh_ppo_coef','PPO'),('transfer_teacher','teacher'))
    for name,keys in families.items():
        varying = [(field,title) for field,title in fields if len({
            str(groups[key][0]['config'].get(field)) for key in keys})>1]
        candidates = {}
        for key in keys:
            config = groups[key][0]['config']
            suffix = ', '.join(f'{title}={config.get(field,"default")}' for field,title in varying)
            candidates[key] = f'{name} ({suffix})' if suffix else name
        for index,key in enumerate(keys,1):
            label = candidates[key]
            labels[key] = f'{label} [v{index}]' if list(candidates.values()).count(label)>1 else label
    return labels


def problem_group(config):
    keys=('problem','n','epistasis','instance_source','instance_seed','budget','batch_size','lr','grad_clip',
          'ppo_epochs','ppo_kl_coef','latent_dim','hidden','layers','embedding_dim','reward','adam_state','objective_id')
    defaults={'reward':'rank','adam_state':'reset','ppo_kl_coef':1.,'latent_dim':4,
              'objective_id':HISTORICAL_RL_EDA_ID}
    if config.get('problem')=='bot':
        keys = tuple(key for key in keys if key!='epistasis') + ('bot_k','bot_modes')
    if config.get('replay_variant')=='conditional-transfer':
        keys = tuple(key for key in keys if key!='hidden') + ('ppo_clip','ppo_entropy_coef','ppo_uniform_mix','utility_scale')
        return json.dumps([(k,config.get(k,defaults.get(k))) for k in keys],sort_keys=True)
    if config.get('policy_arch')=='masked-diffusion':
        keys = tuple(key for key in keys if key not in ('latent_dim','embedding_dim'))
        keys += ('diffusion_steps','attention_heads','ffn_dim')
        if config['objective'] in DIFFUSION_POSTERIOR_OBJECTIVES or config.get('ratio_scope')=='joint-path':
            keys += ('utility_scale',)
        else:
            keys = tuple(key for key in keys if key!='ppo_kl_coef') + ('reward_temperature',)
    if config.get('objective') in POSTERIOR_OBJECTIVES:
        keys += ('ppo_clip','ppo_entropy_coef','ppo_uniform_mix','posterior_mh_steps','posterior_refresh_every')
        keys += ('posterior_reveal_block',) if config.get('policy_arch')=='masked-diffusion' else ('utility_scale','posterior_pcn_beta')
    if config.get('objective')=='prior-ppo':
        keys += ('ppo_clip','ppo_entropy_coef','ppo_uniform_mix')
    if config.get('objective') in REPLAY_OBJECTIVES:
        keys += ('replay_pool_size','replay_topk','replay_batch_size','replay_latent_candidates','replay_temperature')
    if config.get('objective')=='continuous-posterior-ppo-replay':
        keys = tuple(key for key in keys if key!='hidden')
    return json.dumps([(k,config.get(k,defaults.get(k))) for k in keys],sort_keys=True)


def curves(runs, table, x, y, out, prefix, bootstrap_samples, *, show=False, y_min=None):
    if show and matplotlib.get_backend().lower()=='agg':
        plt.switch_backend('TkAgg')
    groups = {}
    for run in runs:
        frame = run[table]
        if x in frame and y in frame and not frame[[x,y]].dropna().empty:
            groups.setdefault(method(run['config']),[]).append(run)
    if not groups:
        return False
    labels_by_method = legend_labels(groups)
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
        line,=ax.step(grid,center,where='post',label=labels_by_method[label],linewidth=1.5)
        ax.fill_between(grid,low,high,step='post',color=line.get_color(),alpha=.17,linewidth=0)
    if not ax.lines:
        plt.close(fig)
        return False
    labels={'fe':'Attempted objective queries (FE)','elapsed':'Wall-clock time (s)',
            'best':'Best-so-far fitness','mean_reward':'Mean population fitness',
            'kl':'Old-reference vs live-training Bernoulli KL',
            'population_unique_fraction':'Distinct bitstrings / population size',
            'duplicate_rate':'Cumulative duplicate rate'}
    ax.set_xlabel(labels.get(x,x.replace('_',' ')))
    ax.set_ylabel(labels.get(y,y.replace('_',' ')))
    if y_min is not None:
        ax.set_ylim(bottom=y_min)
    if y in ('best','mean_reward') and all(
            run['config'].get('problem')=='nasbench101' for run in runs):
        bottom = .945 if y_min is None else y_min
        step = .0005
        highest = max(float(run[table][y].max()) for group in groups.values() for run in group)
        top = max(.95,(math.floor(highest/step+1e-9)+1)*step,bottom+step)
        ticks = np.arange(math.ceil(bottom/step-1e-9),round(top/step)+1)*step
        ax.set_yticks(ticks)
        ax.set_ylim(bottom=bottom,top=top)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f'{value:.4f}'.rstrip('0').rstrip('.')))
        if x=='fe':
            ax.xaxis.set_major_formatter(FuncFormatter(
                lambda value,_:f'{value/1000:g}k' if value>=1000 else f'{value:g}'))
    ax.grid(alpha=.2)
    ax.legend(fontsize=6,frameon=False)
    fig.tight_layout()
    for extension in ('png','pdf'):
        fig.savefig(out/f'{prefix}-{y}-vs-{x}.{extension}',dpi=300,bbox_inches='tight')
    if show:
        plt.show(block=True)
    plt.close(fig)
    return True


def aggregate(inputs,out,bootstrap_samples=1000, *, show=False):
    runs=read_runs(inputs)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    groups={}
    for run in runs:groups.setdefault(problem_group(run['config']),[]).append(run)
    manifest=[]
    metrics=['best','mean_reward','kl','kl_penalty','grad_norm','policy_loss','population_unique_fraction',
             'duplicate_rate','lookahead_seconds','lookahead_virtual_steps','lookahead_valid_candidates',
             'lookahead_score_gain','lookahead_fallbacks']
    for index,(key,selected) in enumerate(sorted(groups.items())):
        config=selected[0]['config']
        prefix=f"{config['problem']}-n{config['n']}-t{config['epistasis']}-group{index}"
        for metric in metrics:curves(selected,'metrics','fe',metric,out,prefix,bootstrap_samples,show=show)
        curves(selected,'metrics','elapsed','best',out,prefix,bootstrap_samples,show=show)
        manifest.append({'prefix':prefix,'group_key':json.loads(key),'runs':[str(r['path']) for r in selected],
                         'methods':sorted({method(r['config']) for r in selected})})
    (out/'manifest.json').write_text(json.dumps({'groups':manifest,'ci':'95% hierarchical instance/seed bootstrap',
        'bootstrap_samples':bootstrap_samples},indent=2),encoding='utf-8')
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs='+')
    p.add_argument('--out',default='figures')
    p.add_argument('--bootstrap-samples',type=int,default=1000)
    p.add_argument('--show',action='store_true',help='Open each plot in an interactive window; close it to continue')
    args=p.parse_args()
    if args.bootstrap_samples<1:
        p.error('bootstrap-samples must be positive')
    try:
        out=aggregate(args.inputs,args.out,args.bootstrap_samples,show=args.show)
    except (ValueError,FileExistsError) as error:
        p.error(str(error))
    print(f'PLOTS out={out}')


if __name__=='__main__':
    main()
