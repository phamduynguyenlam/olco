"""Shared CONFIG/TRAIN/DONE formatting for continuous OLCO and baseline adapters."""


def format_line(prefix, values):
    return prefix + " " + " ".join(f"{key}={value:.6g}" if isinstance(value, float) else f"{key}={value}"
                                    for key, value in values.items())


def config_log_values(config,out):
    values={'problem':config['problem'],'instance':config.get('instance_id',config.get('instance'))}
    diffusion = config.get('policy_arch')=='masked-diffusion'
    for key in (('optimizer','adam_state') if diffusion else ('optimizer','adam_state','cross_training')):
        if key in config:values[key]=config[key]
    for key in ('objective_id','ratio_scope','kl_direction','utility'):
        if key in config:values[key]=config[key]
    for source,target in [('ppo_ratio_reference','ratio_reference'),('ppo_kl_reference','kl_reference')]:
        if source in config:values[target]=config[source]
    if 'reward' in config:
        values.update(reward=config['reward'],baseline=config.get('effective_baseline','none'))
    if 'policy_arch' in config:values['policy_arch']=config['policy_arch']
    if config.get('permutation_mode')=='independent':
        values.update(permutation_mode='independent',training_permutation_refresh_every=1)
    joint = config.get('objective')=='joint-ratio'
    posterior = config.get('objective','').endswith(('-posterior-ppo','-posterior-ppo-replay'))
    residual = config.get('objective')=='residual-additive'
    if residual:
        values.pop('adam_state',None)
        settings = ('batch_size','hidden','layers',*(key for key in config if key.startswith('residual_')))
    elif posterior:
        model = ('diffusion_steps','hidden','layers','attention_heads','ffn_dim','trajectory_training',
                 'posterior_reveal_block') if diffusion else ('latent_dim','latent_conditioning',
                     'latent_interaction_rank','hidden','posterior_pcn_beta')
        settings = (*model,'posterior_refresh_every','posterior_mh_steps','utility_scale',
                    'ppo_clip','ppo_entropy_coef','ppo_uniform_mix','ppo_epochs','lr','grad_clip')
    elif diffusion:
        settings = ('diffusion_steps','hidden','layers','attention_heads','ffn_dim',
                    'trajectory_training','trajectory_refresh_every','utility_scale'
                    if config['objective']=='diffusion-path-ratio' else 'reward_temperature','ppo_epochs')
    elif joint:
        settings = ('latent_dim','latent_refresh_every','ppo_epochs')
    else:
        settings = ('latent_dim','latent_candidates','latent_refresh_every','ppo_epochs')
    for key in settings:
        if key in config:values[key]=config[key]
    if config.get('objective','').endswith('-posterior-ppo-replay'):
        values.update({key:value for key,value in config.items()
                       if key=='replay_variant' or key.startswith('replay_') and isinstance(value,(int,float))})
        if diffusion and 'likelihood_chunk_size' in config:
            values['likelihood_chunk_size'] = config['likelihood_chunk_size']
    if 'ppo_kl_coef' in config and config.get('objective')!='diffusion-weighted-elbo' and not residual:
        values['kl_coef']=config['ppo_kl_coef']
    if config.get('mi_coef',0)>0:values['mi_coef']=config['mi_coef']
    if config.get('policy_arch')=='continuous-ar' and not posterior:
        values['probability_floor']=config.get('probability_floor',0.)
        if not joint:
            values.update(latent_pairing=config.get('latent_pairing','random'),
                          latent_pairing_cost=config.get('latent_pairing_cost','logprob'))
    if config.get('latent_pairing')=='lookahead':
        for key in ('lookahead_selector','lookahead_candidates','lookahead_steps','lookahead_bestof','lookahead_ess_ratio','lookahead_max_probe_kl'):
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
            'latent_context_sensitivity')
    values={key:row[key] for key in fields if key in row}
    values.update({k:v for k,v in row.items() if k.startswith('lookahead_')})
    values.update({k:v for k,v in row.items() if k.startswith(('pairing_','alpha_'))})
    values.update({k:v for k,v in row.items() if k.startswith('mi_')})
    values.update({k:v for k,v in row.items() if k.startswith('residual_')})
    if 'residual_phase' in row:
        values['unique_solutions'] = row['unique_solutions']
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
        values.update({key:value for key,value in row.items() if key.startswith('replay_')})
    return values


def done_log_values(summary):
    return {key:summary[key] for key in ('fe','best','mean_reward','grad_norm','elapsed','out') if key in summary}
