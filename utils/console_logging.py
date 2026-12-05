"""Shared CONFIG/TRAIN/DONE formatting for continuous OLCO and baseline adapters."""


def format_line(prefix, values):
    return prefix + " " + " ".join(f"{key}={value:.6g}" if isinstance(value, float) else f"{key}={value}"
                                    for key, value in values.items())


def config_log_values(config,out):
    values={'problem':config['problem'],'instance':config.get('instance_id',config.get('instance'))}
    if config['problem']=='bot':
        values.update({key:config[key] for key in ('n','bot_k','bot_modes','raw_optimum','instance_sha256')})
    diffusion = config.get('policy_arch')=='masked-diffusion'
    for key in (('optimizer','adam_state') if diffusion else ('optimizer','adam_state','cross_training')):
        if key in config:values[key]=config[key]
    for key in ('objective_id','ratio_scope','kl_direction','utility','surrogate_clipping','fresh_training_context'):
        if key in config:values[key]=config[key]
    for key in ('ppo_ratio_reference','ppo_kl_reference'):
        if key in config:values[key]=config[key]
    if 'reward' in config:
        values.update(reward=config['reward'],baseline=config.get('effective_baseline','none'))
    if 'policy_arch' in config:values['policy_arch']=config['policy_arch']
    if config.get('permutation_mode')=='independent':
        values.update(permutation_mode='independent',training_permutation_refresh_every=1)
    joint = config.get('objective')=='joint-ratio'
    posterior = config.get('objective','').endswith(('-posterior-ppo','-posterior-ppo-replay'))
    if config.get('objective')=='prior-ppo':
        settings = ('hidden','layers','embedding_dim','ppo_clip','ppo_entropy_coef','ppo_uniform_mix',
                    'ppo_epochs','lr','grad_clip','prior_mode','prior_coef','prior_warmup_fe',
                    'prior_capacity','prior_every','prior_steps','prior_batch_size','prior_samples','prior_lr',
                    'policy_parameter_count','prior_parameter_count','total_trainable_model_parameters')
    elif posterior:
        model = ('diffusion_steps','hidden','layers','attention_heads','ffn_dim','trajectory_training',
                 'posterior_reveal_block') if diffusion else ('latent_dim','latent_conditioning',
                     'latent_interaction_rank','hidden','posterior_pcn_beta')
        scale = ('utility_scale',) if config.get('reward')=='raw' else ()
        settings = (*model,'posterior_refresh_every','posterior_mh_steps',*scale,
                    'ppo_clip','ppo_entropy_coef','ppo_uniform_mix','ppo_epochs','lr','grad_clip')
    elif diffusion:
        settings = ('diffusion_steps','hidden','layers','attention_heads','ffn_dim',
                    'trajectory_training','trajectory_refresh_every','reward_temperature','ppo_epochs')
    elif joint:
        settings = ('latent_dim','latent_refresh_every','ppo_epochs')
    else:
        settings = ('latent_dim','latent_candidates','latent_refresh_every','ppo_epochs')
    for key in settings:
        if key in config:values[key]=config[key]
    if config.get('objective','').endswith('-posterior-ppo-replay'):
        if config.get('replay_variant') in ('preference-transfer','conditional-transfer') and 'fresh_ppo_coef' in config:
            values['fresh_ppo_coef'] = config['fresh_ppo_coef']
        diffusion_preference = diffusion and config.get('replay_variant')=='preference-transfer'
        conditional = config.get('replay_variant')=='conditional-transfer'
        replay_settings = ('replay_variant','replay_pool_size','replay_capacity','replay_topk','replay_selection',
                           'replay_temperature','replay_coef')
        values.update({key:value for key,value in config.items()
                       if (key in ('replay_variant','replay_selection') or key.startswith('replay_') and isinstance(value,(int,float)))
                       and (not (diffusion_preference or conditional) or key in replay_settings)})
        if conditional:
            fields = ('transfer_weight','transfer_grad_ratio','transfer_delta','transfer_samples',
                      'replay_coef_role','teacher_prior','teacher_condition','transfer_projection','transfer_loss',
                      'transfer_loss_id','context_mode','effective_latent_dim','transfer_teacher_normalization')
            values.update({key:config[key] for key in fields})
            if config['transfer_loss']=='relative':
                values.update({key:config[key] for key in ('transfer_eta','transfer_scale_mode','transfer_scale_window',
                    'transfer_scale_eps','transfer_scale_fallback','transfer_scale') if config.get(key) is not None})
        if diffusion and not diffusion_preference and 'likelihood_chunk_size' in config:
            values['likelihood_chunk_size'] = config['likelihood_chunk_size']
    if 'ppo_kl_coef' in config and config.get('objective')!='diffusion-weighted-elbo':
        values['kl_coef']=config['ppo_kl_coef']
    if config.get('mi_coef',0)>0:values['mi_coef']=config['mi_coef']
    if config.get('policy_arch')=='continuous-ar' and not posterior:
        values['probability_floor']=config.get('probability_floor',0.)
        if not joint:
            values.update(latent_pairing=config.get('latent_pairing','random'),
                          latent_pairing_cost=config.get('latent_pairing_cost','logprob'))
    if config.get('latent_pairing')=='lookahead':
        for key in ('lookahead_selector','lookahead_candidates','lookahead_steps','lookahead_ess_ratio','lookahead_max_probe_kl'):
            values[key]=config[key]
    if config.get('latent_pairing')=='sinkhorn-soft':
        for key in ('ot_eps','ot_max_iters','soft_coupling_chunk_size'):
            values[key]=config[key]
    values.update(budget=config['budget'],device=config.get('resolved_device',config.get('device')))
    counts=config.get('parameters',{})
    count=config.get('parameter_count',counts.get('total') if isinstance(counts,dict) else counts)
    if count is not None:values['parameters']=count
    values['out']=str(out)
    return values


def train_log_values(row,gate_name=None):
    fields=('fe','objective_evaluations','best','mean_reward','policy_loss','policy_term','loss','kl','kl_penalty',
            'grad_norm','generator_updates','population_unique_fraction','duplicate_rate','elapsed',
            'latent_context_sensitivity','invalid_architectures','invalid_evaluations','invalid_rate')
    values={key:row[key] for key in fields if key in row}
    values.update({k:v for k,v in row.items() if k.startswith('lookahead_')})
    values.update({k:v for k,v in row.items() if k.startswith(('pairing_','alpha_'))})
    values.update({k:v for k,v in row.items() if k.startswith('mi_')})
    values.update({k:v for k,v in row.items() if k.startswith(('ratio_','log_ratio_','utility_')) or k=='estimated_reverse_kl'})
    if row.get('policy_arch')=='masked-diffusion':
        diffusion = ('unique_solutions','token_entropy','generation_seconds','update_seconds','denoiser_forwards',
                     'generation_denoiser_forwards','update_denoiser_forwards','generation_active_steps',
                     'training_active_steps','target_weight_ess')
        values.update({key:row[key] for key in diffusion if key in row})
    if 'posterior_mh_acceptance' in row:
        values['unique_solutions'] = row['unique_solutions']
        values.update({key:value for key,value in row.items() if key.startswith(('posterior_','ppo_','advantage_'))})
    if 'replay_enabled' in row:
        values['fresh_policy_loss'] = row['fresh_policy_loss']
        values.update({key:value for key,value in row.items() if key.startswith(('replay_','transfer_','relative_'))})
    if 'prior_mode' in row:
        values['fresh_policy_loss'] = row['fresh_policy_loss']
        values.update({key:value for key,value in row.items() if key.startswith(('prior_','ppo_','advantage_'))})
    if 'best_normalized' in row:
        values.update({key:row[key] for key in ('unique_solutions','best_normalized','optimal_modes_seen',
                                              'optimal_mode_coverage','first_optimum_fe','all_optima_fe')})
    return values


def done_log_values(summary):
    fields = ('fe','best','mean_reward','grad_norm','elapsed','out','transfer_effective_coef','transfer_balance_status')
    return {key:summary[key] for key in fields if key in summary}
