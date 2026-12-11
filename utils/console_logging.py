"""Shared line formatting and conditional-transfer log fields."""


def progress_fields(row):
    """Keep the evaluation milestone and scores at the start of the line."""
    first = {key:row[key] for key in ('fe','best','mean_reward') if key in row}
    return {**first,**row}


def format_line(prefix, values):
    return prefix + " " + " ".join(f"{key}={value:.6g}" if isinstance(value, float) else f"{key}={value}"
                                    for key, value in values.items())


def config_log_values(config, out):
    values = {'problem':config['problem'],'instance':config.get('instance_id',config.get('instance'))}
    if config.get('classifier_distance_mode')=='train-filter':
        values.update(classifier_distance_mode='train-filter',
                      classifier_training_filter=config.get('classifier_training_filter'),
                      improvement_label=config.get('improvement_label'))
    if config.get('history_context'):
        values.update({key:config[key] for key in ('history_context','history_window','history_hidden','history_dim')})
    if config['problem']=='bot':
        values.update({key:config[key] for key in ('n','bot_k','bot_modes','raw_optimum','instance_sha256')})
    if config.get('training_objective')=='expert-ppo':
        fields = ('optimizer','objective_id','value_expert_lr','gate_expert_lr',
                  'ratio_scope','reward','policy_arch','latent_dim','hidden','layers','surrogate_clipping',
                  'ppo_clip','ppo_kl_coef','ppo_entropy_coef','ppo_uniform_mix','ppo_epochs','lr','grad_clip',
                  'batch_size','budget')
        values.update({key:config[key] for key in fields})
        return dict(values,device=config['resolved_device'],parameters=config['parameter_count'],out=str(out))
    if config.get('transfer_teacher')=='classifier':
        values['classifier_signal'] = config.get('classifier_signal','fitness')
        values['classifier_margin_schedule'] = config.get('classifier_margin_schedule','fixed')
        if values['classifier_signal']=='rank':
            values.update({key:config[key] for key in
                           ('classifier_rank_window','classifier_rank_rho','classifier_rank_kappa')})
    if config.get('actor_objective','hybrid')!='hybrid':
        fields = ('optimizer','objective_id','actor_objective','teacher_order','ratio_scope','kl_direction','kl_scope',
                  'kl_estimator','kl_reduction',
                  'actor_surrogate_clipping','teacher_warmup_actor','warmup_kl_direction','policy_arch',
                  'latent_dim','hidden','layers','ppo_uniform_mix','ppo_epochs','lr','grad_clip','ppo_kl_coef',
                  'transfer_teacher','transfer_delta','batch_size','budget')
        if config['actor_objective']=='variational-nll':
            fields += ('actor_estimator','classifier_type','teacher_prior','teacher_candidates','teacher_score_power',
                       'transfer_samples','variational_proposal','variational_proposal_uniform_prob','variational_refreshes',
                       'variational_steps_per_refresh','classifier_steps','classifier_warmup_fe')
        elif config['actor_objective']=='acquisition-ppo':
            fields += ('actor_estimator','classifier_type','teacher_prior','teacher_candidates','teacher_score_power','teacher_score_transform',
                       'teacher_prob_floor','classifier_hidden','classifier_steps','classifier_batch_size',
                       'classifier_lr','classifier_warmup_fe')
            if config.get('acquisition_sampler')=='rejection':
                fields += ('acquisition_sampler','acquisition_max_blocks')
        elif config.get('actor_estimator')=='exact-support-plus-behavior-complement':
            fields += ('actor_estimator','teacher_actor_samples','teacher_prior','replay_pool_size',
                       'replay_capacity','replay_selection','replay_temperature','transfer_teacher_normalization',
                       'transfer_density_lambda','transfer_margin_schedule')
        else:
            fields += ('teacher_candidates','teacher_prob_floor','transfer_samples','classifier_hidden',
                       'classifier_steps','classifier_batch_size','classifier_lr','classifier_warmup_fe')
        if config['actor_objective']=='teacher-ppo' and config['transfer_teacher']=='classifier':
            fields += ('teacher_actor_samples','teacher_uniform_prob')
        elif config['actor_objective']=='teacher-nll':
            fields += ('teacher_prior',)
        if config['actor_objective']=='teacher-ppo' or config['teacher_warmup_actor']=='fresh-ppo':
            fields += ('ppo_clip',)
        if config['teacher_warmup_actor']=='fresh-ppo':
            fields += ('reward','surrogate_clipping')
        values.update({key:config[key] for key in fields})
        if config['actor_objective']=='teacher-nll':
            values['teacher_score_power'] = config.get('teacher_score_power',1.)
        return dict(values,device=config['resolved_device'],parameters=config['parameter_count'],out=str(out))
    if config.get('training_objective')=='pairwise':
        fields = ('optimizer','objective_id','ratio_scope','kl_direction','surrogate_clipping','reward',
                  'pairwise_source','replay_variant','policy_arch','latent_dim','hidden','layers',
                  'ppo_uniform_mix','ppo_epochs','lr','grad_clip','transfer_eta','transfer_scale_mode',
                  'transfer_scale_window','transfer_scale_eps','transfer_scale_fallback','transfer_scale',
                  'batch_size','budget')
        if config['pairwise_source']=='fresh-replay':
            fields += ('replay_pool_size','replay_capacity','replay_selection')
        values.update({key:config[key] for key in fields if config.get(key) is not None})
        return dict(values,device=config['resolved_device'],parameters=config['parameter_count'],out=str(out))
    fields = ('optimizer','objective_id','ratio_scope','kl_direction','surrogate_clipping',
              'fresh_training_context','ppo_ratio_reference','ppo_kl_reference')
    values.update({key:config[key] for key in fields if key in config})
    if 'transfer_margin_schedule' in config:
        values['transfer_margin_schedule'] = config['transfer_margin_schedule']
        if config['transfer_margin_schedule']=='retained-mass':
            values.update({key:value for key,value in config.items() if key.startswith('transfer_margin_')})
    values.update(reward=config['reward'],baseline=config.get('effective_baseline','none'))
    fields = ('policy_arch','latent_dim','hidden','layers','ppo_clip','ppo_entropy_coef',
              'ppo_uniform_mix','ppo_epochs','lr','grad_clip','fresh_ppo_coef','replay_pool_size',
              'replay_capacity','replay_topk','replay_selection','replay_temperature','replay_coef',
              'replay_variant','transfer_weight','transfer_grad_ratio','transfer_delta','transfer_samples',
              'replay_coef_role','teacher_prior','teacher_condition','transfer_projection','transfer_loss',
              'transfer_loss_id','context_mode','effective_latent_dim','transfer_teacher_normalization',
              'transfer_teacher','threshold_mode','transfer_density_lambda','transfer_density_bandwidth')
    if config['reward']=='raw':
        values['utility_scale'] = config['utility_scale']
    values.update({key:config[key] for key in fields if key in config})
    if config.get('transfer_teacher')=='classifier':
        values.pop('transfer_teacher_normalization',None)
        values.pop('replay_temperature',None)
        values.pop('transfer_density_lambda',None)
        values.pop('transfer_density_bandwidth',None)
        classifier_fields = ('classifier_hidden','classifier_steps','classifier_batch_size','classifier_lr',
                             'classifier_warmup_fe','teacher_candidates','teacher_prob_floor','actor_objective',
                             'teacher_evaluation')
        values.update({key:config[key] for key in classifier_fields})
        values['teacher_score_power'] = config.get('teacher_score_power',1.)
    if config.get('transfer_loss')=='relative':
        relative = ('transfer_eta','transfer_scale_mode','transfer_scale_window','transfer_scale_eps',
                    'transfer_scale_fallback','transfer_scale')
        values.update({key:config[key] for key in relative if config.get(key) is not None})
    values.update(kl_coef=config['ppo_kl_coef'],budget=config['budget'],
                  device=config.get('resolved_device',config.get('device')))
    counts = config.get('parameters',{})
    count = config.get('parameter_count',counts.get('total') if isinstance(counts,dict) else counts)
    if count is not None:
        values['parameters'] = count
    values['out'] = str(out)
    return values


def train_log_values(row):
    fields = ('fe','objective_evaluations','best','mean_reward','policy_loss','kl','kl_penalty',
              'grad_norm','generator_updates','population_unique_fraction','duplicate_rate','elapsed',
              'invalid_architectures','invalid_evaluations','invalid_rate')
    values = {key:row[key] for key in fields if key in row}
    values.update({key:row[key] for key in ('fresh_evaluations','fresh_mean_reward') if key in row})
    values.update({key:value for key,value in row.items() if key.startswith('ratio_')})
    if 'unique_solutions' in row:
        values['unique_solutions'] = row['unique_solutions']
    values.update({key:value for key,value in row.items() if key.startswith(('ppo_','advantage_'))})
    values.update({key:row[key] for key in ('fresh_policy_loss',) if key in row})
    values.update({key:value for key,value in row.items()
                   if key.startswith(('replay_','transfer_','relative_','pairwise_','teacher_','expert_','history_','acquisition_','variational_'))})
    if 'actor_objective' in row:
        values['actor_objective'] = row['actor_objective']
    bot_fields = ('best_normalized','optimal_modes_seen','optimal_mode_coverage','first_optimum_fe','all_optima_fe')
    values.update({key:row[key] for key in bot_fields if key in row})
    return values


def done_log_values(summary):
    fields = ('fe','best','mean_reward','grad_norm','elapsed','out','transfer_effective_coef','transfer_balance_status',
              'actor_objective','teacher_status','teacher_actor_loss_total','acquisition_status','variational_status')
    return {key:summary[key] for key in fields if key in summary}
