"""Shared terminal line formatting; no training or filesystem dependencies."""


def format_line(prefix, values):
    return prefix + " " + " ".join(f"{key}={value:.6g}" if isinstance(value, float) else f"{key}={value}"
                                    for key, value in values.items())


def config_log_values(config, out):
    values = {"problem": config["problem"], "instance": config.get("instance_id", config.get("instance"))}
    if "optimizer" in config:
        values["optimizer"] = config["optimizer"]
    if "adam_state" in config:
        values["adam_state"] = config["adam_state"]
    if "cross_training" in config:
        values["cross_training"] = config["cross_training"]
    if "ppo_ratio_reference" in config:
        values["ratio_reference"] = config["ppo_ratio_reference"]
    if "ppo_kl_reference" in config:
        values["kl_reference"] = config["ppo_kl_reference"]
    if "cross_training_posterior_consistent" in config:
        values["posterior_consistent"] = config["cross_training_posterior_consistent"]
    if "reward" in config:
        values["reward"] = config["reward"]
        values["baseline"] = config.get("effective_baseline", config.get("baseline"))
    if config.get("optimizer") == "ppo" and "ppo_kl_coef" in config:
        values["ppo_kl_coef"] = config["ppo_kl_coef"]
    if "policy_arch" in config:
        values["policy_arch"] = config["policy_arch"]
    if config.get('policy_arch') == 'continuous-ar':
        values.update(latent_dim=config['latent_dim'],latent_candidates=config['latent_candidates'],
                      latent_refresh_every=config['latent_refresh_every'],ppo_epochs=config['ppo_epochs'],
                      kl_coef=config['ppo_kl_coef'],probability_floor=config.get('probability_floor',0.))
        values['latent_pairing'] = config.get('latent_pairing','random')
        values['latent_pairing_cost'] = config.get('latent_pairing_cost','logprob')
        if config.get('latent_pairing')=='lookahead':
            for key in ('lookahead_selector','lookahead_candidates','lookahead_steps','lookahead_bestof',
                        'lookahead_ess_ratio','lookahead_max_probe_kl'):
                values[key]=config[key]
    elif "policy_mode" in config:
        values.update(policy=config["policy_mode"], graph=config["graph_mode"])
        gate = "gamma" if config.get("policy_arch") == "pervar-dag" else "beta"
        values[gate] = config[gate+"_mode"] if config["policy_mode"] == "hybrid" else "unused"
    else:
        values.update({key: config[key] for key in ("latent", "estimator") if key in config})
    values.update(budget=config["budget"], device=config.get("resolved_device", config.get("device")))
    counts = config.get("parameters", {})
    count = config.get("parameter_count", counts.get("total") if isinstance(counts, dict) else counts)
    if count is not None:
        values["parameters"] = count
    values["out"] = str(out)
    return values


def train_log_values(row, gate_name=None):
    if row.get('policy_arch') == 'continuous-ar':
        values={key:row[key] for key in ('fe','objective_evaluations','best','mean_reward','policy_loss',
            'kl','kl_penalty','grad_norm','generator_updates','population_unique_fraction','duplicate_rate','elapsed')}
        values.update({k:v for k,v in row.items() if k.startswith('lookahead_')})
        return values
    gate_name = gate_name or ("gamma" if row.get("policy_arch") == "pervar-dag" else "beta")
    fields = ("fe", "objective_evaluations", "best", "mean_reward", "policy_loss", "loss", "graph_loss", "grad_norm",
              "mean_"+gate_name, "mean_num_edges", "population_hamming", "ppo_kl", "ppo_exact_kl", "ppo_kl_penalty",
              "posterior_perm_accept_rate", "posterior_dag_accept_rate", "posterior_global_accept_rate",
              "perm_changed_fraction", "dag_changed_fraction", "joint_changed_fraction", "dag_hamming", "relabel_time",
              "train_perm_changed_fraction", "train_dag_changed_fraction", "train_joint_changed_fraction",
              "train_perm_kendall_distance", "train_dag_hamming", "duplicate_rate", "elapsed")
    return {key: ("NA" if row[key] is None and (key.startswith("posterior_") or key == "relabel_time") else row[key])
            for key in fields if key in row}


def done_log_values(summary):
    return {key: summary[key] for key in ("fe", "best", "mean_reward", "grad_norm", "elapsed", "out") if key in summary}
