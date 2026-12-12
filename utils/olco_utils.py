"""Create the same packed per-variable autoregressive policy for both actors."""
from .continuous_policy import ContinuousARPolicy

ARCHITECTURE = 'continuous-ar-v1'


def make_policy(config, alphabet_size, device='cpu'):
    sizes = None
    if config.problem=='nasbench101':
        from benchmarks.nasbench101 import ACTION_SIZES
        sizes = ACTION_SIZES
    elif config.problem=='nk3':
        sizes = (alphabet_size,)*config.n
    elif alphabet_size!=2:
        raise ValueError('This benchmark requires binary actions')
    return ContinuousARPolicy(config.n,config.latent_dim,config.hidden,config.layers,
        config.embedding_dim,uniform_mix=config.ppo_uniform_mix,conditioning_seed=config.seed,
        action_sizes=sizes,random_order=config.generation_order=='random').to(device)


def policy_metadata(policy, config):
    replay = config.algorithm=='replay-ct-nll'
    hybrid = config.algorithm in ('classifier-ct-nll','sequential-ct-nll')
    result = dict(architecture_id=ARCHITECTURE,policy_arch='continuous-ar',
        algorithm=config.algorithm,objective=config.algorithm,
        objective_id=config.algorithm+('-v3' if config.algorithm=='sequential-ct-nll' else '-v2'),
        parameter_count=policy.parameter_counts()['total'],action_sizes=policy.action_sizes,
        ratio_scope='per-variable' if replay or hybrid else 'none',kl_direction='behavior||live',
        kl_reduction='mean-variables-mean-batch' if replay or hybrid else 'sum-variables-mean-batch',
        nll_reduction='mean-variables-mean-endpoints' if replay or hybrid else 'sum-variables-mean-endpoints',
        improvement_convention='>',
        effective_reward=config.reward if replay or hybrid else 'classifier-teacher',
        effective_baseline='none',
        warmup_kl_reduction='mean-variables-mean-batch' if not replay and config.teacher_warmup_actor=='fresh-ppo' else None,
        order='fixed-natural',effective_latent_dim=config.latent_dim)
    if config.generation_order=='random':
        result.update(order='random-per-sample-argsort-of-gaussian-keys',
                      order_keys='n keys appended to the latent; every latent draw or refresh also draws a new order')
    if replay:
        result.update(training_latent=config.cross_training,
                      ratio_reference='generation',kl_reference='generation',
                      replay_latent=('uniform-training-batch-per-endpoint-per-step'
                                     if config.replay_latent_sampling=='uniform-batch' else
                                     'training-anchor' if config.cross_training=='prior' else 'generation-anchor'))
    if hybrid:
        result.update(teacher_target='behavior-times-exp-beta-classifier',
                      teacher_panel='frozen-behavior-per-population',
                      teacher_endpoint_sampling='with-replacement-each-adam-step',
                      fresh_actor='per-variable-ppo',
                      kl_scope='once-on-fresh-generation-prefixes')
    if config.algorithm in ('acquisition-ppo','acquisition-nll'):
        ppo = config.algorithm=='acquisition-ppo'
        # v1 of acquisition-ppo was a different, removed design; v2 is evaluated teacher acquisition.
        result.update(objective_id='acquisition-ppo-v2' if ppo else 'acquisition-nll-v2',
            ratio_scope='per-variable' if ppo else 'none',kl_reduction='mean-variables-mean-batch',
            nll_reduction=None if ppo else 'rank-weighted-sum-endpoints-mean-variables',
            effective_reward=('rank-of-evaluated-teacher-endpoints' if ppo else 'elite-archive-fitness-percentile'),warmup_kl_reduction=None,
            training_phases='acquire-evaluate-update',
            anchors='unevaluated-behavior-samples-not-in-any-loss',
            teacher_target='behavior-times-classifier-score-transform',
            teacher_panel='shared-frozen-behavior-panel-per-round',
            teacher_endpoint_sampling='one-per-anchor-fixed-for-the-round',
            teacher_fallback='independent-behavior-sample',
            acquisition_warmup=f'uniform-panel-selection-{config.acquisition_warmup_update}-generator-update',
            kl_scope='forward-prefix-kl-behavior-on-evaluated-endpoints',
            actor=('teacher-guided-off-policy-clipped-surrogate-per-variable-ratio' if ppo
                   else 'exponential-elite-archive-percentile-weighted-joint-nll'))
    if config.algorithm in ('acquisition-ppo','acquisition-nll') and config.teacher_prior=='uniform':
        result.update(anchors='unevaluated-product-uniform-samples-not-in-any-loss',
            teacher_target='uniform-times-classifier-score-transform',
            teacher_panel='shared-product-uniform-panel-per-round',
            teacher_fallback='independent-product-uniform-sample',
            acquisition_prior='uniform',acquisition_warmup_source='product-uniform',
            acquisition_policy_reference='frozen-policy-for-ratio-and-KL-only')
    if config.classifier_min_distance:
        result.update(improvement_label=f'f(x\')>f(x)+tau and hamming(x\',x)>={config.classifier_min_distance}',
                      classifier_distance_feature='normalized-hamming-input-to-pair-head')
    if config.classifier_distance_schedule=='adaptive':
        n = config.n
        result.update(improvement_label="f(x')>f(x)+tau and hamming(x',x)>=D_t",
            classifier_distance_feature='normalized-hamming-and-D_t/n-inputs-to-pair-head',
            classifier_distance_rule=(f'D_t=min(round({config.classifier_distance_max_fraction}*{n}),'
                f'floor({config.classifier_distance_fe_fraction}*{n}*FE/budget)'
                f'+stall_level*round({config.classifier_distance_step_fraction}*{n})); stall_level+=1 every '
                f'{config.classifier_distance_stall_fe} FE without best improvement, reset to 0 on improvement'))
    if config.classifier_distance_panel_quantile:
        result.update(classifier_distance_cap=(f'D=min(scheduled D, floor(q{config.classifier_distance_panel_quantile:g} '
                                               "of hamming(panel candidate, anchor) on the latest panel))"),
                      classifier_distance_feature='normalized-hamming-and-D/n-inputs-to-pair-head')
    if config.classifier_distance_mode=='train-filter':
        result.update(improvement_label="f(x')>f(x)+tau",
                      classifier_training_filter=f"hamming(x',x)>={config.classifier_min_distance}",
                      classifier_validation_filter='same as training',
                      classifier_distance_mode='train-filter')
    if config.teacher_best_neighbors:
        result.update(teacher_best_neighbors='unevaluated-1-flip-neighbours-of-best-appended-to-panel')
    if config.teacher_perturb_candidates:
        result.update(teacher_perturbation=(f'{config.teacher_perturb_candidates} copies of uniformly chosen top-10 '
                                            'elites with max(1,D) random bit flips appended to panel'
                                            +(' once stall_level>0' if config.classifier_distance_schedule=='adaptive'
                                              else '')))
    if config.teacher_best_neighbors or config.teacher_perturb_candidates:
        result.update(teacher_extra_candidate_weight='classifier-score-only, self-normalized with the behavior draws')
        if config.problem=='nasbench101':
            if config.teacher_best_neighbors:
                result['teacher_best_neighbors'] = 'unevaluated-hamming-1-categorical-neighbours-of-best-appended-to-panel'
            if config.teacher_perturb_candidates:
                result['teacher_perturbation'] = result['teacher_perturbation'].replace(
                    'random bit flips','distinct random variable changes to uniformly chosen alternative categories')
    if config.dedup_evaluations!='off':
        result.update(evaluation_dedup=('acquisition-panel-masked-then-behavior-rejection'
                                        if config.algorithm in ('acquisition-ppo','acquisition-nll')
                                        else 'behavior-rejection')+'-against-archive-and-batch')
    if config.dedup_evaluations=='reuse':
        result.update(dedup_reuse='archived-proposals-join-update-with-stored-fitness-no-fe')
    if config.algorithm=='sequential-ct-nll':
        result.update(training_phases='ppo-then-nll',teacher_source=config.sequential_teacher,
                      teacher_proposal_snapshot='post-ppo',
                      nll_phase_kl='frozen-post-ppo-sampled-prefixes',
                      teacher_target=('post-ppo-times-classifier-score' if config.sequential_teacher=='classifier'
                                      else 'post-ppo-restricted-to-known-improving-fitness'))
        if config.latent_dim or config.generation_order=='random':
            result.update(teacher_panel_latent='fresh-gaussian-per-candidate',
                          teacher_endpoint_latent={'anchor':'generation-anchor','panel':'panel-candidate',
                                                   'training':'ppo-cross-training-anchor',
                                                   'fresh':'fresh-gaussian-per-anchor-refreshed'}[config.sequential_latent],
                          nll_phase_kl_latent='fresh-gaussian-per-prefix-sample')
            if config.cross_training=='prior':
                result.update(training_latent='prior',ratio_reference='generation',kl_reference='generation')
        if config.kernel_mode!='off':
            lora = config.kernel_train=='archive'
            result.update(kernel_id='anchor-lora-kernel-v1',
                kernel_model=("logit K(x'_j=1|x'_<j,x) = frozen-policy logit_j + gamma*(2x_j-1)"
                              +(f' + rank-{config.kernel_rank} conditional LoRA offset B_j A (2x-1) on the first '
                                'per-variable layer (A shared, B_j per variable, B=0 at start)' if lora else '')),
                kernel_gamma_rule=('init log((n-D_K)/D_K); after each kernel draw gamma += 0.5*log((mean '
                                   'hamming(x\',x)+0.5)/(D_K+0.5)), clamped to [-10, 20]'),
                kernel_target_distance=(str(config.kernel_distance) if config.kernel_distance else
                                        'classifier D, else max(1, round(0.02 n))'),
                kernel_teacher="K(x'|x_a) * classifier-score-transform, kernel-candidates draws per anchor",
                kernel_adapter_training=(
                    "NLL of verified archive pairs f(x')>f(x)+tau, no distance upper bound, "
                    "policy frozen, adapter only, Adam reset each population"
                    if lora else 'none (untrained kernel K0)'))
            if config.kernel_mode=='distill':
                result.update(teacher_target='post-ppo-kernel-K(x\'|x_a)-times-classifier-score',
                              teacher_panel='kernel-candidates-per-evaluated-anchor',
                              teacher_weight='score transform, self-normalized within each anchor block')
                if config.kernel_skip_ppo:
                    result.update(training_phases='kernel-nll-only',
                                  teacher_target='frozen-pre-nll-kernel-K(x\'|x_a)-times-classifier-score',
                                  teacher_proposal_snapshot='pre-nll')
            else:
                result.update(training_phases='ppo-only',teacher_target=None,teacher_panel=None,
                    teacher_proposal_snapshot=None,nll_phase_kl=None,
                    kernel_rows=(f'{config.batch_size-config.kernel_q_rows} of {config.batch_size} evaluated rows '
                                 'once the classifier is fitted: one K*score candidate per top-archive elite, '
                                 'unevaluated and new in the batch; fallback rows are behavior draws'),
                    kernel_ppo_rows=('behavior rows only' if config.kernel_ppo_rows=='behavior'
                                     else 'all evaluated rows, ratio to the frozen behavior'))
        if config.teacher_prior_temperature!=1:
            tau = f'{config.teacher_prior_temperature:g}'
            result.update(teacher_target=(f'(post-ppo-times-classifier-score)^{tau}'
                                          if config.sequential_teacher=='classifier'
                                          else f'post-ppo^{tau}-restricted-to-known-improving-fitness'),
                          teacher_weight=f'score^{tau}*post-ppo^({tau}-1), self-normalized per anchor')
    return result
