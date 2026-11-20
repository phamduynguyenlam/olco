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


def problem_label(problem, n, epistasis, source, instance=None, seed=None):
    kind = "t" if problem.lower() == "qubo" else "k"
    source_tag = "puboi" if problem.lower() == "qubo" and source == "rl-eda" else {"generated": "gen", "rl-eda": "rleda"}.get(source, source)
    label = f"{problem.lower()}{n}-{kind}{epistasis}-{source_tag}"
    if instance is not None:
        label += "-i" + slug(instance, 16)
    if seed is not None:
        label += "-s" + slug(seed, 16)
    return label


def run_directory_name(config, started_at=None):
    if config.policy_arch == 'continuous-ar':
        algorithm = f'olco-continuous-ar-d{config.latent_dim}-{config.resolved_cross_training}-{config.optimizer}'
        if config.kl_reference != 'generation':
            algorithm = f'olco-continuous-ar-d{config.latent_dim}-{config.resolved_cross_training}-klt'
        if config.probability_floor:
            mode = {'none':'none','prior':'prior','low-pop-likelihood':'lowpop'}[config.resolved_cross_training]
            reference = 't' if config.kl_reference == 'training' else 'g'
            algorithm = f'olco-continuous-ar-d{config.latent_dim}-{mode}-kl{reference}-pf{config.probability_floor:g}'
        if config.latent_pairing == 'hungarian':
            mode = {'prior':'prior','low-pop-likelihood':'lowpop'}[config.resolved_cross_training]
            reference = 't' if config.kl_reference == 'training' else 'g'
            algorithm = f'olco-continuous-ar-hung-d{config.latent_dim}-{mode}-kl{reference}'
            if config.probability_floor:
                algorithm += f'-pf{config.probability_floor:g}'
        if config.latent_pairing_cost == 'alignment':
            mode = {'prior':'prior','low-pop-likelihood':'lowpop'}[config.resolved_cross_training]
            solver = 'hung' if config.latent_pairing == 'hungarian' else 'rand'
            reference = 't' if config.kl_reference == 'training' else 'g'
            algorithm = f'olco-continuous-ar-aln-{solver}-{mode}-kl{reference}-d{config.latent_dim}'
            if config.probability_floor:
                algorithm += f'-pf{config.probability_floor:g}'
        if config.latent_pairing == 'lookahead':
            mode = 'prior' if config.resolved_cross_training=='prior' else 'lowpop'
            selector = 'nl' if config.lookahead_selector=='nonlinear' else 'lin'
            reference = 't' if config.kl_reference=='training' else 'g'
            algorithm = f'olco-lookahead-{selector}-h{config.lookahead_steps}-k{config.lookahead_candidates}-d{config.latent_dim}-{mode}-kl{reference}'
            if config.probability_floor:
                algorithm += f'-pf{config.probability_floor:g}'
        return experiment_name(algorithm,problem_label(config.problem,config.n,config.epistasis,
            config.instance_source,config.instance,config.seed),started_at)
    algorithm = "olco-" + config.policy_arch
    if getattr(config, "resolved_cross_training", "none") == "prior":
        algorithm += "-prior"
    if config.policy_mode != "hybrid":
        algorithm += "-" + config.policy_mode
    if config.graph_mode == "learned":
        algorithm += "-glearned"
    if config.optimizer != "ppo":
        algorithm += "-" + config.optimizer
    if getattr(config, "mode", "train") != "train":
        algorithm += "-" + config.mode
    problem = problem_label(config.problem, config.n, config.epistasis, config.instance_source, config.instance, config.seed)
    return experiment_name(algorithm, problem, started_at)
