"""Budgeted same-generation conditional-transfer training."""
from copy import copy
from random import Random

import torch
from benchmarks import make_benchmark
from benchmarks.bot import BOT_METRICS, OptimumCoverage
from conditional_transfer.classifier import CLASSIFIER_FIELDS
from utils.expert_policy import EXPERT_FIELDS
from conditional_transfer.improvement_teacher import (ACQUISITION_FIELDS, VARIATIONAL_FIELDS, TEACHER_FIELDS,
                                                      TEACHER_NLL_FIELDS, TEACHER_PPO_FIELDS)
from conditional_transfer.strategy import AUDIT_METRICS, CLASSIFIER_METRICS, VERIFIED_TEACHER_METRICS, ConditionalOLCO, REPLAY_METRICS
from conditional_transfer.margin import MARGIN_FIELDS
from conditional_transfer.trainer import PAIRWISE_METRICS
from main_olco import EXPERT_OBJECTIVE, POLICY_ARCH
from history_context import HISTORY_FIELDS
from utils.olco_utils import policy_metadata
from conditional_transfer.teacher import TRANSFER_FIELDS
from utils.run_naming import run_start_time
from utils.benchmark_protocol import REPORT_FES
from utils.console_logging import config_log_values,train_log_values,done_log_values
from utils.logging_utils import (EvaluationCounter,CSVLogger,output_directory,seed_all,
    resolve_device,write_json,line,save_checkpoint,rng_state,perf_counter)


METRICS=['policy_arch','step','best','mean_reward','policy_loss','kl','kl_penalty',
         'grad_norm','generator_updates','population_unique_fraction','elapsed']

PPO_METRICS = ('ppo_clip_fraction','ppo_entropy','ppo_actor_loss','advantage_mean',
               'advantage_std','ratio_mean','ratio_max')


def train_continuous(config):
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
    strategy = ConditionalOLCO(config,benchmark.alphabet_size,device)
    if strategy.classifier is not None and not config.uses_variational_nll:
        audit_benchmark = copy(benchmark)
        if getattr(audit_benchmark,'_repeat_rng',None) is not None:
            audit_benchmark._repeat_rng = Random(config.seed+1000000007*47)
        strategy.audit_evaluate = audit_benchmark.evaluate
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
        'full_batch_updates':True,
        'adam_reset':'once per population',
        'budget_convention':'one evaluation per attempted solution'}
    write_json(out/'config.json',run_config,text_copy=True)
    nas_fields = ('invalid_architectures','invalid_evaluations','invalid_rate') if nasbench else ()
    if config.training_objective=='pairwise':
        objective_fields = (*PAIRWISE_METRICS,'replay_enabled','replay_pool_size','replay_buffer_size')
    elif config.training_objective==EXPERT_OBJECTIVE:
        objective_fields = (*EXPERT_FIELDS,*PPO_METRICS)
    elif config.uses_variational_nll:
        objective_fields = ('actor_objective',*CLASSIFIER_FIELDS,*VARIATIONAL_FIELDS,*PPO_METRICS)
    elif config.uses_acquisition_ppo:
        objective_fields = ('actor_objective',*CLASSIFIER_FIELDS,*ACQUISITION_FIELDS,*PPO_METRICS)
    elif config.uses_teacher_actor:
        actor_fields = TEACHER_PPO_FIELDS if config.actor_objective=='teacher-ppo' else TEACHER_NLL_FIELDS
        objective_fields = (*CLASSIFIER_FIELDS,*TEACHER_FIELDS,*actor_fields,*PPO_METRICS)
        if config.uses_empirical_teacher_ppo:
            objective_fields += ('teacher_archive_unique','transfer_prior_ess','transfer_valid_anchors',
                                 'transfer_valid_anchor_fraction','transfer_fitness_gap_mean',*MARGIN_FIELDS)
    else:
        teacher_fields = CLASSIFIER_METRICS if config.uses_hybrid_classifier else ()
        margin_fields = MARGIN_FIELDS if config.transfer_margin_schedule=='retained-mass' else ()
        objective_fields = (*REPLAY_METRICS,*TRANSFER_FIELDS,*PPO_METRICS,*teacher_fields,*margin_fields)
    if config.teacher_evaluation=='verified':
        objective_fields = (*objective_fields,*VERIFIED_TEACHER_METRICS)
    if config.history_context:
        objective_fields = (*objective_fields,*HISTORY_FIELDS)
    if strategy.audit_evaluate is not None:
        objective_fields = (*objective_fields,*AUDIT_METRICS,'teacher_audit_oracle_evaluations_total')
    fields = [*counter.state(),*METRICS,*objective_fields,*nas_fields,
              *(BOT_METRICS if coverage is not None else ())]
    logger = CSVLogger(out/'metrics.csv',fields)
    terminal = out/'metrics.txt'
    line('CONFIG',config_log_values(run_config,out),path=terminal)
    best,best_solution,step = -float('inf'),None,0
    best_by_fe = {}
    audit_total = audit_pairs = audit_correct = 0
    start = perf_counter()

    def evaluate(X):
        nonlocal best,best_solution,invalid_evaluations
        previous_fe = counter.queries
        rewards = counter.evaluate(X)
        if nasbench:
            invalid_evaluations += benchmark.last_invalid
        for milestone in REPORT_FES:
            if previous_fe<milestone<=counter.queries:
                best_by_fe[str(milestone)] = max(best,rewards[:milestone-previous_fe].max().item())
        index = rewards.argmax().item()
        if rewards[index].item()>best:
            best,best_solution = rewards[index].item(),X[index].cpu().tolist()
        return rewards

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
            invalid_before = invalid_evaluations
            if config.teacher_evaluation=='verified':
                total = min(2*config.batch_size,counter.remaining)
                fresh_count = (total+1)//2
                X = strategy.sample_solutions(fresh_count)
                rewards = evaluate(X)
                evaluated = [(X,rewards)]

                def evaluate_teacher(endpoints):
                    fitness = evaluate(endpoints)
                    evaluated.append((endpoints,fitness))
                    return fitness

                update = strategy.updateDistribution(X,rewards,teacher_count=total-fresh_count,
                                                     evaluate_teacher=evaluate_teacher)
                X = torch.cat([xs for xs,_ in evaluated])
                rewards = torch.cat([fs for _,fs in evaluated])
            else:
                # Acquisition and variational actors return only the population destined for evaluation.
                X = strategy.sample_solutions(min(config.batch_size,counter.remaining))
                rewards = evaluate(X)
                update = strategy.updateDistribution(X,rewards)
            if strategy.audit_evaluate is not None:
                audit_total += update.get('teacher_audit_oracle_evaluations',0)
                audit_pairs += update.get('teacher_audit_pairs',0)
                audit_correct += update.get('teacher_audit_correct',0)
                update['teacher_audit_oracle_evaluations_total'] = audit_total
            row = {**counter.state(),'policy_arch':POLICY_ARCH,'step':step,'best':best,
                   'mean_reward':rewards.mean().item(),**update,'elapsed':perf_counter()-start}
            if coverage is not None:
                row.update(coverage.observe(X,rewards,counter.queries-len(X),best))
            if nasbench:
                row.update(invalid_architectures=invalid_evaluations-invalid_before,invalid_evaluations=invalid_evaluations,
                           invalid_rate=invalid_evaluations/counter.queries)
            logger.write(row)
            if step%config.log_every==0 or not counter.remaining:
                line('TRAIN',train_log_values(row),path=terminal)
            if step%config.save_every==0:
                checkpoint()
        checkpoint()
        summary = {**row,**metadata,'architecture':architecture,'out':str(out),'best_solution':best_solution,
                   'best_by_fe':best_by_fe,
                   'native_objective_score':best,'instance_id':benchmark.instance_id,'elapsed':perf_counter()-start}
        if audit_pairs:
            summary.update(teacher_audit_pairs_total=audit_pairs,teacher_audit_accuracy_overall=audit_correct/audit_pairs)
        write_json(out/'summary.json',summary,text_copy=True)
        line('DONE',done_log_values(summary),path=terminal)
        return summary
    finally:
        logger.close()
