"""Standalone logging adapter copied into the upstream RL-EDA checkout.

Uses only the standard library, observes detached values, and never calls an
optimizer, objective, or random sampler. Legacy 100-FE output remains intact.
"""
import csv
import json
from pathlib import Path
from time import perf_counter
from utils.run_naming import run_start_time
from utils.console_logging import format_line
from utils.soft_coupling import SOFT_FIELDS
from utils.benchmark_protocol import REPORT_FES


def write_report(directory, name, value):
    (directory / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (directory / (name + ".txt")).write_text(
        "\n".join(f"{key}: {json.dumps(item, ensure_ascii=False)}" for key, item in value.items()) + "\n", encoding="utf-8")


class BaselineLogger:
    pairing_fields = ('train_pairing', 'pairing_seconds', 'pairing_marginal_error', 'pairing_iters',
                      'pairing_columns_valid', 'pairing_mean_cost', 'pairing_matched_cost',
                      'pairing_refresh', 'pairing_refreshes', 'pairing_cost', 'pairing_refresh_every')
    fields = ("fe", "objective_evaluations", "total_objective_evaluations", "step", "best", "mean_reward",
              "policy_loss", "kl", "generator_updates", "elapsed")
    per_run_fields = ("fe", "instance", "restart", "seed", "best", "mean_reward")

    def __init__(self, legacy_file, config):
        self.out = Path(legacy_file).with_suffix("")
        self.out.mkdir(parents=True, exist_ok=False)
        config = {**config, "started_at": config.get("started_at", run_start_time().isoformat()), "time_zone": "Asia/Saigon"}
        if config.get('train_pairing')=='sinkhorn-soft':
            config.update(kl_reference='generation',surrogate='soft context-weighted cross-training; pairwise KL',
                          coupling_mass_convention='Gamma marginals 1/B; alpha row sums 1')
        self.config, self.started = dict(config), perf_counter()
        self.bank_pairing = config.get('train_pairing', 'independent') != 'independent'
        if self.bank_pairing:
            if config.get('train_pairing')=='sinkhorn-soft':
                self.pairing_fields=(*self.pairing_fields,*SOFT_FIELDS,'pairing_live_pairs')
            self.fields = (*self.fields, *self.pairing_fields)
        self.preference_replay = config.get('replay_coef',0)>0
        if self.preference_replay:
            from utils.rl_eda_replay import REPLAY_FIELDS
            self.fields = (*self.fields,*REPLAY_FIELDS)
            self.replay_fields = REPLAY_FIELDS
            config.update(replay_variant='preference-transfer',
                          replay_assignment='fresh training permutation shared by winner and loser')
            self.config.update(replay_variant=config['replay_variant'],replay_assignment=config['replay_assignment'])
        self.first_instance = 1 if config["type_problem"] == "QUBO" else 0
        self.count = config["nb_instances_test"] * config["nb_restarts"]
        self.last = None
        self.best_by_fe = {}
        write_report(self.out, "config", {**config, "score_convention": "maximizing fitness; legacy QUBO/NK TXT signs are reversed",
                     "fe_convention": "FE per instance/restart; total_objective_evaluations includes all batched runs"})
        for name, fields in (("metrics.csv", self.fields), ("per_run_metrics.csv", self.per_run_fields)):
            with (self.out / name).open("w", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fields).writeheader()
        self.line("CONFIG", {"problem": config["type_problem"].lower(), "n": config["dim"],
                  "type": config["type_instance"], "seed": config["seed"], "instances": config["nb_instances_test"],
                  "restarts": config["nb_restarts"], "batch_size": config["lambda_"], "nb_train": config["nb_train"],
                  "budget": config["budget"], "device": config["device"],
                  **({'lr':.001,'reward':'rank','kl_coef':config['beta'],'entropy_coef':0.}
                     if config.get('type_strategy')=='RL_EDA' and not config.get('modeCritic') else {}),
                  **({k:config[k] for k in ('replay_coef','replay_pool_size','replay_capacity',
                                           'replay_topk','replay_temperature','replay_variant')}
                     if self.preference_replay else {}),
                  **({'grad_clip':config['grad_clip']} if config.get('grad_clip') else {}),
                  **({'soft_coupling_chunk_size':config.get('soft_coupling_chunk_size',1),
                      'kl_reference':'generation','surrogate':'soft-context-weighted-cross-training'}
                     if config.get('train_pairing')=='sinkhorn-soft' else {}),
                  **({k: config[k] for k in ('train_pairing', 'ot_eps', 'ot_max_iters')} if self.bank_pairing else {}),
                  **({'pairing_refresh': config.get('pairing_refresh', 'population')} if self.bank_pairing else {}),
                  **({'pairing_cost': config.get('pairing_cost', 'nll'), 'pairing_every': config.get('pairing_every', 1)} if self.bank_pairing else {}),
                  **({'pairing_bank_filter': config.get('pairing_bank_filter', 'none'),
                      'pairing_candidates': config.get('pairing_candidates') or config['lambda_']} if self.bank_pairing else {}),
                  "out": str(self.out.resolve())})

    def line(self, prefix, values):
        message = format_line(prefix, values)
        print(message, flush=True)
        for name in ("metrics.txt", "training.log"):
            with (self.out / name).open("a", encoding="utf-8") as stream:
                stream.write(message + "\n")

    def record(self, step, size_pop, best, rewards, strategy):
        scores = best.detach().cpu().tolist()
        means = rewards.detach().mean(1).cpu().tolist()
        if len(scores) != self.count:
            raise ValueError("Baseline log population count differs from configuration")
        fe = step * size_pop
        update = getattr(strategy, "last_update_metrics", {})
        row = dict(fe=fe, objective_evaluations=fe, total_objective_evaluations=fe*self.count,
                   step=step, best=sum(scores)/len(scores), mean_reward=sum(means)/len(means),
                   policy_loss=update.get("policy_loss"), kl=update.get("kl"),
                   generator_updates=step*self.config["nb_train"], elapsed=perf_counter()-self.started)
        pairing = getattr(strategy, 'last_pairing_metrics', {})
        if self.bank_pairing:
            row.update({key: pairing[key] for key in self.pairing_fields})
            with (self.out/'pairing.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'fe': fe, **pairing}, allow_nan=False)+'\n')
        if self.preference_replay:
            row.update({key:update[key] for key in self.replay_fields})
        with (self.out / "metrics.csv").open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, self.fields).writerow(row)
        per_run = []
        with (self.out / "per_run_metrics.csv").open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, self.per_run_fields)
            for index, (score, mean) in enumerate(zip(scores, means)):
                item = dict(fe=fe, instance=self.first_instance+index//self.config["nb_restarts"],
                            restart=index % self.config["nb_restarts"], seed=self.config["seed"], best=score, mean_reward=mean)
                writer.writerow(item)
                per_run.append(item)
        self.last = {**row, "per_run": per_run, "out": str(self.out.resolve())}
        if fe in REPORT_FES:
            self.best_by_fe[str(fe)] = row['best']
        if step % self.config.get("log_every", 1) == 0 or fe+size_pop > self.config["budget"]:
            self.line("TRAIN", {key: value for key, value in row.items() if value is not None})

    def finish(self):
        if self.last is None:
            raise ValueError("No baseline generations were recorded")
        summary = {**self.last, "requested_budget": self.config["budget"],
                   "best_by_fe": self.best_by_fe,
                   "budget_exhausted": self.last["fe"] == self.config["budget"],
                   "elapsed": perf_counter()-self.started}
        write_report(self.out, "summary", summary)
        self.line("DONE", {key: summary[key] for key in ("fe", "best", "mean_reward", "elapsed", "out")})
        return summary
