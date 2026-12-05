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
    if config.objective=='prior-ppo':
        algorithm = f'olco-prior-ppo-{config.prior_mode}-c{config.prior_coef:g}'
        return experiment_name(algorithm,problem,started_at)
    if config.uses_posterior_ppo:
        model = (f'diffusion-t{config.diffusion_steps}-b{config.posterior_reveal_block}'
                 if config.policy_arch=='masked-diffusion' else
                 f'continuous-d{config.latent_dim}-pcn{config.posterior_pcn_beta:g}')
        algorithm = f'olco-post-ppo-{model}-mh{config.posterior_mh_steps}-r{config.posterior_refresh_every}'
        if config.uses_replay:
            settings = tuple((key,value) for key,value in config.to_dict().items() if key.startswith('replay_'))
            if config.replay_variant=='conditional-transfer':
                settings += tuple((key,value) for key,value in config.to_dict().items() if key.startswith('transfer_'))
            tag = hashlib.sha256(repr(settings).encode()).hexdigest()[:6]
            algorithm = f'olco-replay-{config.replay_variant}-d{config.latent_dim}-{tag}'
            if config.replay_variant=='conditional-transfer' and config.transfer_loss=='relative':
                algorithm = f'olco-ct-relative-d{config.latent_dim}-{tag}'
            if config.policy_arch=='masked-diffusion':
                mode = 'preference-transfer' if config.replay_variant=='preference-transfer' else 'replay'
                algorithm = f'olco-diffusion-{mode}-t{config.diffusion_steps}-{tag}'
        if config.policy_arch=='continuous-ar':
            algorithm = algorithm.replace('olco-','olco-pv-',1)
            if config.fresh_ppo_coef!=1:
                algorithm = algorithm.replace('olco-pv-',f'olco-pv-ppo{config.fresh_ppo_coef:g}-',1)
            if config.fresh_latent!='auto':
                tag = 'fg' if config.fresh_generation_latent else 'fmh'
                algorithm = algorithm.replace('olco-pv-',f'olco-pv-{tag}-',1)
            if config.latent_conditioning=='bilinear':
                algorithm += f'-bilin-r{config.latent_interaction_rank}'
            if config.hidden!=64:
                algorithm += f'-h{config.hidden}'
        refs = (config.resolved_ratio_reference,config.resolved_kl_reference,config.resolved_surrogate_clipping)
        if refs!=('training','training','on') and config.replay_variant!='replay-only':
            ratio,kl,clip = refs
            tag = f'r{ratio[0]}-k{kl[0]}-{"nc" if clip=="off" else "clip"}'
            prefix = 'olco-pv-' if config.policy_arch=='continuous-ar' else 'olco-'
            algorithm = algorithm.replace(prefix,f'{prefix}{tag}-',1)
        return experiment_name(algorithm,problem,started_at)
    if config.policy_arch=='masked-diffusion':
        training = config.resolved_trajectory_training
        algorithm = f'olco-{config.objective}-t{config.diffusion_steps}-{training}'
        if training=='cross':
            algorithm += f'-r{config.trajectory_refresh_every}'
        return experiment_name(algorithm,problem,started_at)
    if config.objective=='joint-ratio':
        algorithm = (f'olco-pv-joint-ratio-d{config.latent_dim}-kl{config.ppo_kl_coef:g}'
                     f'-r{config.latent_refresh_every}-pf{config.probability_floor:g}')
        return experiment_name(algorithm,problem,started_at)
    if config.policy_arch == 'continuous-ar':
        algorithm = f'olco-continuous-ar-d{config.latent_dim}-{config.resolved_cross_training}-rl-eda'
        if config.resolved_kl_reference != 'generation':
            algorithm = f'olco-continuous-ar-d{config.latent_dim}-{config.resolved_cross_training}-klt'
        if config.probability_floor:
            mode = {'none':'none','prior':'prior','low-pop-likelihood':'lowpop'}[config.resolved_cross_training]
            reference = 't' if config.resolved_kl_reference == 'training' else 'g'
            algorithm = f'olco-continuous-ar-d{config.latent_dim}-{mode}-kl{reference}-pf{config.probability_floor:g}'
        if config.latent_pairing == 'hungarian':
            mode = {'prior':'prior','low-pop-likelihood':'lowpop'}[config.resolved_cross_training]
            reference = 't' if config.resolved_kl_reference == 'training' else 'g'
            algorithm = f'olco-continuous-ar-hung-d{config.latent_dim}-{mode}-kl{reference}'
            if config.probability_floor:
                algorithm += f'-pf{config.probability_floor:g}'
        if config.latent_pairing_cost == 'alignment':
            mode = {'prior':'prior','low-pop-likelihood':'lowpop'}[config.resolved_cross_training]
            solver = 'hung' if config.latent_pairing == 'hungarian' else 'rand'
            reference = 't' if config.resolved_kl_reference == 'training' else 'g'
            algorithm = f'olco-continuous-ar-aln-{solver}-{mode}-kl{reference}-d{config.latent_dim}'
            if config.probability_floor:
                algorithm += f'-pf{config.probability_floor:g}'
        if config.latent_pairing == 'lookahead':
            mode = 'prior' if config.resolved_cross_training=='prior' else 'lowpop'
            selector = 'nl' if config.lookahead_selector=='nonlinear' else 'lin'
            reference = 't' if config.resolved_kl_reference=='training' else 'g'
            algorithm = f'olco-lookahead-{selector}-h{config.lookahead_steps}-k{config.lookahead_candidates}-d{config.latent_dim}-{mode}-kl{reference}'
            if config.probability_floor:
                algorithm += f'-pf{config.probability_floor:g}'
        if config.permutation_mode == 'independent':
            algorithm = algorithm.replace('continuous-ar','hybrid-ar')
        if config.latent_pairing=='sinkhorn-soft':
            mode='prior' if config.resolved_cross_training=='prior' else 'lowpop'
            ref='t' if config.resolved_kl_reference=='training' else 'g'
            algorithm=f'olco-sinkhorn-soft-{config.latent_pairing_cost}-d{config.latent_dim}-{mode}-kl{ref}-eps{config.ot_eps:g}-it{config.ot_max_iters}-c{config.soft_coupling_chunk_size}-pf{config.probability_floor:g}'
        if config.mi_coef>0:
            ref='t' if config.resolved_kl_reference=='training' else 'g'
            algorithm=f'olco-mi{config.mi_coef:g}-d{config.latent_dim}-kl{ref}-pf{config.probability_floor:g}'
        algorithm = algorithm.replace('olco-','olco-pv-',1)
        return experiment_name(algorithm,problem,started_at)
    raise ValueError(f'Unsupported policy architecture: {config.policy_arch}')


def rl_eda_algorithm(config):
    """Compact soft label; digest distinguishes iteration/chunk settings on Windows."""
    if getattr(config,'replay_coef',0)>0:
        return 'rl-eda-preference-transfer'
    if config.train_pairing!='sinkhorn-soft':
        return 'rl-eda'
    cost={'conditional-kl':'ckl','alignment':'aln','upper-tail-alignment':'tail',
          'ei-alignment':'ei','best-of-two-alignment':'b2'}.get(config.pairing_cost,config.pairing_cost)
    digest=hashlib.sha256(f'{config.ot_max_iters}/{config.soft_coupling_chunk_size}'.encode()).hexdigest()[:4]
    return f'rl-eda-sinkhorn-soft-{cost}-e{config.ot_eps:g}-{digest}'
