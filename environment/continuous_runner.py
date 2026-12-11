"""Run evaluated populations and persist round-boundary state."""
from copy import copy
from random import Random

import torch

from benchmarks import make_benchmark
from benchmarks.bot import BOT_METRICS, OptimumCoverage
from conditional_transfer.acquisition import ACQUISITION_ALGORITHMS, ACQUISITION_FIELDS, AcquisitionOLCO
from conditional_transfer.classifier import (CLASSIFIER_FIELDS, DISTANCE_FIELDS, EXTRA_CANDIDATE_FIELDS,
                                             PANEL_CAP_FIELDS)
from conditional_transfer.kernel import KERNEL_EVALUATE_FIELDS, KERNEL_FIELDS, KERNEL_TRAIN_FIELDS
from conditional_transfer.margin import MARGIN_FIELDS
from conditional_transfer.strategy import AUDIT_FIELDS, DEDUP_FIELDS, REUSE_FIELDS, TEACHER_FIELDS, ConditionalOLCO
from conditional_transfer.teacher import REPLAY_FIELDS
from conditional_transfer.trainer import LOSS_FIELDS, SEQUENTIAL_KL_FIELDS
from utils.benchmark_protocol import REPORT_FES
from utils.checkpoints import SCHEMA_VERSION
from utils.console_logging import progress_fields
from utils.logging_utils import (CSVLogger, EvaluationCounter, line, output_directory, perf_counter,
                                 resolve_device, rng_state, save_checkpoint, seed_all, write_json)
from utils.olco_utils import policy_metadata
from utils.run_naming import run_start_time
from utils.update_profile import PROFILE_FIELDS


METRICS = ('policy_arch','step','best','mean_reward','generator_updates','population_unique_fraction','elapsed',
           'sampling_seconds','evaluation_seconds','teacher_status','teacher_fallback')


def train_continuous(config, resume=None, *, strategy_factory=None, extra_columns=(),
                     extra_metadata=None, run_name=None):
    """Optional keywords let add-on packages reuse this loop; defaults keep OLCO unchanged."""
    started_at = run_start_time()
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    seed_all(config.seed)
    benchmark = make_benchmark(config) if resume is None else resume['benchmark']
    nasbench = config.problem=='nasbench101'
    coverage = OptimumCoverage(benchmark) if config.problem=='bot' else None
    default_factory = AcquisitionOLCO if config.algorithm in ACQUISITION_ALGORITHMS else ConditionalOLCO
    strategy = (strategy_factory or default_factory)(config,benchmark.alphabet_size,device)
    audit_benchmark = None
    if (strategy.classifier is not None and config.teacher_audit
            and getattr(strategy,'supports_teacher_audit',True)):
        audit_benchmark = copy(benchmark) if resume is None else resume['audit_benchmark']
        if resume is None and getattr(audit_benchmark,'_repeat_rng',None) is not None:
            audit_benchmark._repeat_rng = Random(config.seed+1000000007*47)
        strategy.audit_evaluate = audit_benchmark.evaluate
    counter = EvaluationCounter(benchmark,config.budget,cache=False)
    state = dict(best=-float('inf'),best_solution=None,best_by_fe={},step=0,invalid_evaluations=0,
                 audit_total=0,audit_pairs=0,audit_correct=0,elapsed=0.)
    if resume is not None:
        counter = resume['counter']
        state.update(resume['runner_state'])
        coverage = resume['coverage']
        strategy.load_round_state(resume)
        if not counter.remaining:
            raise ValueError('Checkpoint already reached its evaluation budget')
    out = output_directory(config,started_at,run_name)
    metadata = {**policy_metadata(strategy.policy,config),**(extra_metadata or {}),'schema_version':SCHEMA_VERSION,
                'started_at':started_at.isoformat(),'time_zone':'Asia/Saigon'}
    if coverage is not None:
        metadata.update(bot_k=benchmark.k,bot_modes=benchmark.modes,
                        raw_optimum=benchmark.dimension,instance_sha256=benchmark.instance_metadata['sha256'])
    run_config = {**config.to_dict(),**metadata,'resolved_device':str(device),'out':str(out),
        'instance_id':benchmark.instance_id,'instance_source':config.instance_source,
        'instance_metadata':benchmark.instance_metadata,'adam_reset':'once per population',
        'budget_convention':'one FE per attempted solution'}
    write_json(out/'config.json',run_config,text_copy=True)
    columns = [*counter.state(),*METRICS,*LOSS_FIELDS,*SEQUENTIAL_KL_FIELDS,
               'sequential_ppo_updates','sequential_nll_updates']
    if config.debug and config.algorithm=='replay-ct-nll':
        columns += PROFILE_FIELDS
    if strategy.classifier is None:
        columns += [*REPLAY_FIELDS,*MARGIN_FIELDS]
    else:
        columns += [*CLASSIFIER_FIELDS,*TEACHER_FIELDS]
        if config.classifier_distance_schedule=='adaptive':
            columns += DISTANCE_FIELDS
        if config.classifier_distance_panel_quantile:
            columns += PANEL_CAP_FIELDS
        if config.teacher_perturb_candidates or config.teacher_best_neighbors:
            columns += EXTRA_CANDIDATE_FIELDS
        if config.kernel_mode!='off':
            columns += KERNEL_FIELDS
            if config.kernel_train=='archive':
                columns += KERNEL_TRAIN_FIELDS
            if config.kernel_mode=='evaluate':
                columns += KERNEL_EVALUATE_FIELDS
        if config.algorithm in ACQUISITION_ALGORITHMS:
            columns += ACQUISITION_FIELDS
        if audit_benchmark is not None:
            columns += [*AUDIT_FIELDS,'teacher_audit_oracle_evaluations_total']
    if config.dedup_evaluations!='off':
        columns += DEDUP_FIELDS
    if config.dedup_evaluations=='reuse':
        columns += REUSE_FIELDS
    if nasbench:
        columns += ['invalid_architectures','invalid_evaluations','invalid_rate']
    if coverage is not None:
        columns += BOT_METRICS
    columns += list(extra_columns)
    if not config.debug:
        columns = [key for key in columns if not key.endswith('_seconds')]
    logger = CSVLogger(out/'metrics.csv',list(dict.fromkeys(('fe','best','mean_reward',*columns))))
    terminal = out/'metrics.txt'
    line('CONFIG',run_config,path=terminal)
    started = perf_counter()
    previous_elapsed = state['elapsed']

    def checkpoint():
        save_checkpoint(out/'checkpoint.pt', {**metadata,'config':config.to_dict(),
            'policy':strategy.policy.state_dict(),'generator_optimizer':strategy.optimizer.state_dict(),
            'benchmark':benchmark,'instance_id':benchmark.instance_id,'instance_metadata':benchmark.instance_metadata,
            'counter':counter,'coverage':coverage,'audit_benchmark':audit_benchmark,
            'runner_state':state,'step':state['step'],'generator_updates':strategy.generator_updates,
            'best':state['best'],'best_solution':state['best_solution'],
            **strategy.checkpoint_state(),**rng_state()})

    try:
        while counter.remaining:
            state['step'] += 1
            sampling_started = perf_counter() if config.debug else None
            X = strategy.sample_solutions(min(config.batch_size,counter.remaining))
            if config.debug and X.is_cuda:
                torch.cuda.synchronize(X.device)
            evaluation_started = perf_counter() if config.debug else None
            old_fe = counter.queries
            rewards = counter.evaluate(X)
            if config.debug and X.is_cuda:
                torch.cuda.synchronize(X.device)
            evaluation_seconds = perf_counter()-evaluation_started if config.debug else None
            for milestone in REPORT_FES:
                if old_fe<milestone<=counter.queries:
                    state['best_by_fe'][str(milestone)] = max(state['best'],rewards[:milestone-old_fe].max().item())
            index = rewards.argmax().item()
            if rewards[index].item()>state['best']:
                state['best'],state['best_solution'] = rewards[index].item(),X[index].cpu().tolist()
            update = strategy.updateDistribution(X,rewards)
            if audit_benchmark is not None:
                state['audit_total'] += update.get('teacher_audit_oracle_evaluations',0)
                state['audit_pairs'] += update.get('teacher_audit_pairs',0)
                state['audit_correct'] += update.get('teacher_audit_correct',0)
                update['teacher_audit_oracle_evaluations_total'] = state['audit_total']
            state['elapsed'] = previous_elapsed+perf_counter()-started
            row = {**counter.state(),**update,'policy_arch':'continuous-ar','step':state['step'],
                   'best':state['best'],'mean_reward':rewards.mean().item(),'elapsed':state['elapsed']}
            if config.debug:
                row.update(sampling_seconds=evaluation_started-sampling_started,evaluation_seconds=evaluation_seconds)
            else:
                row = {key:value for key,value in row.items() if not key.endswith('_seconds')}
            if coverage is not None:
                row.update(coverage.observe(X,rewards,old_fe,state['best']))
            if nasbench:
                state['invalid_evaluations'] += benchmark.last_invalid
                row.update(invalid_architectures=benchmark.last_invalid,invalid_evaluations=state['invalid_evaluations'],
                           invalid_rate=state['invalid_evaluations']/counter.queries)
            logger.write(row)
            if state['step']%config.log_every==0 or not counter.remaining:
                line('TRAIN',progress_fields(row),path=terminal)
            if state['step']%config.save_every==0:
                checkpoint()
        checkpoint()
        summary = {**row,**metadata,'out':str(out),'best_solution':state['best_solution'],
                   'best_by_fe':state['best_by_fe'],'native_objective_score':state['best'],
                   'instance_id':benchmark.instance_id}
        if state['audit_pairs']:
            summary.update(teacher_audit_pairs_total=state['audit_pairs'],
                           teacher_audit_accuracy_overall=state['audit_correct']/state['audit_pairs'])
        write_json(out/'summary.json',summary,text_copy=True)
        line('DONE',progress_fields({key:value for key,value in summary.items() if key!='best_solution'}),path=terminal)
        return summary
    finally:
        logger.close()
