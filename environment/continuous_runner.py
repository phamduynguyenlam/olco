"""Budgeted continuous latent pilot; no graph-specific state or metrics."""
import json
import torch
from environment import make_benchmark
from benchmark_functions.bot import BOT_METRICS, OptimumCoverage
from eda_strategies.FactoryStrategyEA import FactoryStrategyEA
from utils.olco_utils import policy_metadata
from conditional_transfer.teacher import TRANSFER_FIELDS
from utils.run_naming import run_start_time
from utils.benchmark_protocol import REPORT_FES
from utils.console_logging import config_log_values,train_log_values,done_log_values
from utils.logging_utils import (EvaluationCounter,CSVLogger,output_directory,seed_all,
    resolve_device,write_json,line,save_checkpoint,rng_state,perf_counter)


METRICS=['policy_arch','step','best','mean_reward','policy_loss','kl','kl_penalty',
         'grad_norm','generator_updates','population_unique_fraction','elapsed']

def train_continuous(config):
    if config.replay_variant=='conditional-transfer':
        from conditional_transfer.strategy import REPLAY_METRICS
        return run_populations(config,(*REPLAY_METRICS,*TRANSFER_FIELDS,
            'posterior_mh_acceptance','posterior_refreshes','posterior_proposals','ppo_clip_fraction',
            'ppo_entropy','ppo_actor_loss','advantage_mean','advantage_std','ratio_mean','ratio_max'))
    from legacy.latent.continuous_lookahead import LOOKAHEAD_FIELDS
    from utils.soft_coupling import SOFT_FIELDS
    from legacy.latent.latent_specialization import MI_FIELDS
    from legacy.latent.estimators import JOINT_RATIO_FIELDS
    from utils.rewards import HISTORICAL_UTILITY_FIELDS
    from legacy.posterior_ppo import POSTERIOR_PPO_FIELDS
    from legacy.replay import REPLAY_FIELDS
    fields = []
    if config.objective=='prior-ppo':
        from eda_strategies.PriorPPO import PRIOR_PPO_FIELDS
        fields.extend(PRIOR_PPO_FIELDS)
    if config.uses_posterior_ppo:
        fields.extend((*POSTERIOR_PPO_FIELDS,'posterior_latent_l2','latent_context_sensitivity','ratio_mean','ratio_max'))
    if config.uses_replay:
        fields.extend(REPLAY_FIELDS)
    if config.objective=='joint-ratio':
        fields.extend(JOINT_RATIO_FIELDS)
        if config.resolved_reward=='raw':
            fields.extend(HISTORICAL_UTILITY_FIELDS)
    elif config.objective=='rl-eda':
        fields.extend(('ratio_mean','ratio_max'))
    if config.mi_coef>0:
        fields.extend(MI_FIELDS)
    if config.latent_pairing=='lookahead':
        fields.extend(LOOKAHEAD_FIELDS)
    if config.latent_pairing=='sinkhorn-soft':
        fields.extend((*SOFT_FIELDS,'pairing_marginal_error','pairing_iters','pairing_seconds','pairing_live_pairs','policy_term'))
    return run_populations(config,fields)


def run_populations(config,extra_fields):
    started_at = run_start_time()
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    seed_all(config.seed)
    benchmark = make_benchmark(config)
    nasbench = config.problem=='nasbench101'
    invalid_evaluations = 0
    coverage = OptimumCoverage(benchmark) if config.problem=='bot' else None
    benchmark_meta = ({'bot_k':benchmark.k,'bot_modes':benchmark.modes,'n':benchmark.dimension,
                       'instance_seed':benchmark.instance_seed,
                       'raw_optimum':benchmark.dimension,'instance_sha256':benchmark.instance_metadata['sha256']}
                      if coverage is not None else {})
    strategy = FactoryStrategyEA().createStrategyEA('OLCO',config,benchmark.alphabet_size,device)
    policy = strategy.policy
    counter = EvaluationCounter(benchmark,config.budget,cache=False)
    out = output_directory(config,started_at)
    metadata = {**policy_metadata(policy,config),**benchmark_meta,
                'started_at':started_at.isoformat(),'time_zone':'Asia/Saigon'}
    architecture = metadata['architecture_id']
    run_config = {**config.to_dict(),**metadata,'architecture':architecture,
        'parameters':policy.parameter_counts(),'resolved_device':str(device),'out':str(out),
        'instance_id':benchmark.instance_id,'instance_source':config.instance_source,
        'instance_metadata':benchmark.instance_metadata,
        'full_batch_updates':True,'adam_reset':'once per population',
        'budget_convention':'one evaluation per attempted solution'}
    write_json(out/'config.json',run_config,text_copy=True)
    nas_fields = ('invalid_architectures','invalid_evaluations','invalid_rate') if nasbench else ()
    fields = [*counter.state(),*METRICS,*extra_fields,*nas_fields,*(BOT_METRICS if coverage is not None else ())]
    logger = CSVLogger(out/'metrics.csv',fields)
    terminal = out/'metrics.txt'
    line('CONFIG',config_log_values(run_config,out),path=terminal)
    best,best_solution,step = -float('inf'),None,0
    best_by_fe = {}
    start = perf_counter()

    def checkpoint():
        save_checkpoint(out/'checkpoint.pt',{'architecture':architecture,**metadata,'config':config.to_dict(),
            'policy':policy.state_dict(),'generator_optimizer':strategy.optimizer.state_dict(),
            'benchmark':benchmark,'instance_id':benchmark.instance_id,'instance_metadata':benchmark.instance_metadata,
            'counter':counter,'step':step,'generator_updates':strategy.generator_updates,
            **strategy.checkpoint_state(),
            'best':best,'best_solution':best_solution,**rng_state()})
    try:
        while counter.remaining:
            step += 1
            X = strategy.sample_solutions(min(config.batch_size,counter.remaining))
            rewards = counter.evaluate(X)
            index = rewards.argmax().item()
            if rewards[index].item()>best:
                best,best_solution = rewards[index].item(),X[index].cpu().tolist()
            update = strategy.updateDistribution(X,rewards)
            row = {**counter.state(),'policy_arch':config.policy_arch,'step':step,'best':best,
                   'mean_reward':rewards.mean().item(),**update,'elapsed':perf_counter()-start}
            if coverage is not None:
                row.update(coverage.observe(X,rewards,counter.queries-len(X),best))
            if nasbench:
                invalid_evaluations += benchmark.last_invalid
                row.update(invalid_architectures=benchmark.last_invalid,invalid_evaluations=invalid_evaluations,
                           invalid_rate=invalid_evaluations/counter.queries)
            logger.write(row)
            if counter.queries in REPORT_FES:
                best_by_fe[str(counter.queries)] = best
            if records := getattr(strategy,'latent_records',None):
                with (out/'latents.jsonl').open('a',encoding='utf-8') as stream:
                    for record in records:
                        stream.write(json.dumps({'fe':counter.queries,**record},allow_nan=False)+'\n')
            if step%config.log_every==0 or not counter.remaining:
                line('TRAIN',train_log_values(row),path=terminal)
            if step%config.save_every==0:
                checkpoint()
        checkpoint()
        summary = {**row,**metadata,'architecture':architecture,'out':str(out),'best_solution':best_solution,
                   'best_by_fe':best_by_fe,
                   'native_objective_score':best,'instance_id':benchmark.instance_id,'elapsed':perf_counter()-start}
        write_json(out/'summary.json',summary,text_copy=True)
        line('DONE',done_log_values(summary),path=terminal)
        return summary
    finally:
        logger.close()
