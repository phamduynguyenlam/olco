"""Portable experiment names shared by OLCO, sweeps, and the RL-EDA adapter."""
from datetime import datetime, timedelta, timezone
import hashlib
import re


RUN_TIMEZONE = timezone(timedelta(hours=7), "Asia/Saigon")


def run_start_time():
    return datetime.now(RUN_TIMEZONE)


def slug(value, limit=48):
    text = re.sub(r"[^a-zA-Z0-9.-]+", "-", str(value)).strip(".-").lower() or "run"
    if len(text) > limit:
        digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:6]
        text = text[:limit-7] + "-" + digest
    return text


def experiment_name(algorithm, problem, started_at=None):
    when = started_at or run_start_time()
    if when.tzinfo is None:
        when = when.replace(tzinfo=RUN_TIMEZONE)
    stamp = when.astimezone(RUN_TIMEZONE).strftime("%Y%m%d-%H%M%S-%f")
    return f"{slug(algorithm)}_{slug(problem, 64)}_{stamp}"


def problem_label(problem, n, epistasis, source, instance=None, seed=None, *, bot_k=None, bot_modes=None):
    problem = problem.lower()
    if problem == "nasbench101":
        label = "nasbench101-cifar10-e108"
    elif problem == "bot":
        label = f"bot{n}-k{bot_k}-m{bot_modes}"
        if source == "generated":
            label += "-gen"
    else:
        kind = "t" if problem == "qubo" else "k"
        source_tag = "puboi" if problem == "qubo" and source == "rl-eda" else {"generated": "gen", "rl-eda": "rleda"}.get(source, source)
        label = f"{problem}{n}-{kind}{epistasis}-{source_tag}"
    if instance is not None:
        label += "-i" + slug(instance, 16)
    if seed is not None:
        label += "-s" + slug(seed, 16)
    return label


def run_directory_name(config, started_at=None):
    bot = dict(bot_k=config.bot_k,bot_modes=config.bot_modes) if config.problem=='bot' else {}
    problem = problem_label(config.problem,config.n,config.epistasis,
                            config.instance_source,config.instance,config.seed,**bot)
    if config.training_objective=='expert-ppo':
        fields = (config.value_expert_lr,config.gate_expert_lr,config.ppo_kl_coef,config.ppo_clip,config.resolved_surrogate_clipping,config.ppo_entropy_coef,
                  config.ppo_epochs,config.ppo_uniform_mix,config.lr,config.hidden,config.layers,config.latent_dim)
        tag = hashlib.sha256(repr(fields).encode()).hexdigest()[:6]
        return experiment_name(f'olco-expert-ppo-{tag}',problem,started_at)
    if config.uses_teacher_actor:
        fields = ('transfer_samples','transfer_delta','ppo_kl_coef','ppo_uniform_mix',
                  'ppo_epochs','hidden','layers','lr','grad_clip','batch_size')
        settings = tuple((key,value) for key,value in config.to_dict().items()
                         if key in fields or key.startswith(('classifier_','teacher_','variational_')) and
                         key!='teacher_order')
        settings += (config.trainer_objective_id,)
        if getattr(config,'acquisition_sampler','panel')=='rejection':
            settings += (config.acquisition_sampler,config.acquisition_max_blocks)
        if config.uses_empirical_teacher_ppo:
            settings += tuple((key,value) for key,value in config.to_dict().items() if
                key.startswith(('replay_','transfer_density_','transfer_margin_')) or key=='transfer_teacher_normalization')
        if config.history_context:
            settings += (config.history_window,config.history_hidden,config.history_dim)
        if config.actor_objective=='teacher-ppo' or config.teacher_warmup_actor=='fresh-ppo':
            settings += (config.resolved_surrogate_clipping,config.ppo_clip)
        tag = hashlib.sha256(repr(settings).encode()).hexdigest()[:6]
        order = '-random-order' if config.teacher_order=='random' else ''
        prior = '-empirical' if config.uses_empirical_teacher_ppo else (
            f'-{config.teacher_prior}' if config.actor_objective=='teacher-nll' else '')
        history = '-history' if config.history_context else ''
        return experiment_name(f'olco-{config.actor_objective}{order}{prior}{history}-{tag}',problem,started_at)
    if config.training_objective=='pairwise':
        fields = ('transfer_eta','transfer_scale_mode','transfer_scale_window','transfer_scale_eps',
                  'transfer_scale_fallback','transfer_scale','hidden','layers','ppo_uniform_mix')
        if config.uses_replay_buffer:
            fields += ('replay_pool_size','replay_capacity','replay_selection','replay_topk')
        settings = tuple(getattr(config,key) for key in fields)
        tag = hashlib.sha256(repr(settings).encode()).hexdigest()[:6]
        return experiment_name(f'olco-pairwise-{config.pairwise_source}-{tag}',problem,started_at)
    ignored = {'transfer_teacher'}
    if config.transfer_margin_schedule=='fixed':
        ignored.update(key for key in config.to_dict() if key.startswith('transfer_margin_'))
    if config.transfer_density_lambda==0:
        ignored.update(('transfer_density_lambda','transfer_density_bandwidth'))
    if config.transfer_teacher=='classifier':
        ignored.update(('replay_temperature','transfer_teacher_normalization'))
    settings = tuple((key,value) for key,value in config.to_dict().items()
                     if key.startswith(('replay_','transfer_')) and key not in ignored)
    if config.transfer_teacher=='classifier':
        settings += tuple((key,value) for key,value in config.to_dict().items()
                          if key.startswith(('classifier_','teacher_')) and
                          key not in ('teacher_actor_samples','teacher_warmup_actor','teacher_order'))
    tag = hashlib.sha256(repr(settings).encode()).hexdigest()[:6]
    mode = 'ct-relative' if config.transfer_loss=='relative' else 'replay-conditional-transfer'
    if config.transfer_teacher=='classifier':
        sampling = 'verified' if config.teacher_evaluation=='verified' else 'sampled'
        mode = f'ct-classifier-{sampling}-{config.teacher_prior}'
    elif config.transfer_density_lambda>0:
        mode = f'{mode}-density' if config.transfer_loss=='relative' else 'ct-nll-density'
    if config.transfer_margin_schedule=='retained-mass':
        mode = f'ct-{config.transfer_loss}-margin'
    prefix = 'olco-pv'
    if config.fresh_ppo_coef!=1:
        prefix += f'-ppo{config.fresh_ppo_coef:g}'
    if config.resolved_surrogate_clipping=='off':
        prefix += '-nc'
    algorithm = f'{prefix}-{mode}-d{config.latent_dim}-{tag}'
    if config.hidden!=64:
        algorithm += f'-h{config.hidden}'
    return experiment_name(algorithm,problem,started_at)


def rl_eda_algorithm(config):
    """Compact soft label; digest distinguishes iteration/chunk settings on Windows."""
    if getattr(config,'history_context',False):
        return f'rl-eda-history-w{config.history_window}-h{config.history_hidden}-d{config.history_dim}'
    if getattr(config,'replay_coef',0)>0:
        return 'rl-eda-preference-transfer'
    if config.train_pairing!='sinkhorn-soft':
        return 'rl-eda'
    cost={'conditional-kl':'ckl','alignment':'aln','upper-tail-alignment':'tail',
          'ei-alignment':'ei','best-of-two-alignment':'b2'}.get(config.pairing_cost,config.pairing_cost)
    digest=hashlib.sha256(f'{config.ot_max_iters}/{config.soft_coupling_chunk_size}'.encode()).hexdigest()[:4]
    return f'rl-eda-sinkhorn-soft-{cost}-e{config.ot_eps:g}-{digest}'
