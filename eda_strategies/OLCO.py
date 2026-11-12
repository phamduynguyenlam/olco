"""OLCO sampling and learning state with generator Adam reset per population."""
import copy
import torch
from .Abstract_EDA import Abstract_EDA
from utils.structure_utils import make_structural_distribution
from utils.olco_utils import make_policy
from utils.estimators import RolloutBatch, ReinforceEstimator, PPOEstimator, graph_policy_loss
from utils.rewards import RewardProcessor
from utils.diagnostics import population_metrics
from utils.posterior_relabeling import PosteriorChains, POSTERIOR_FIELDS
from utils.training_structures import training_structure_diagnostics


def gradient_norm(parameters):
    gradients = [p.grad.detach().norm().square() for p in parameters if p.grad is not None]
    return torch.stack(gradients).sum().sqrt().item() if gradients else 0.0


class OLCO(Abstract_EDA):
    def __init__(self, config, alphabet_size, device):
        self.config, self.device = config, device
        self.distribution = make_structural_distribution(config, device)
        self.policy = make_policy(config, alphabet_size, device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.lr)
        self.graph_optimizer = torch.optim.Adam(self.distribution.parameters(), lr=config.graph_lr) if config.graph_mode == "learned" else None
        self.estimator = PPOEstimator() if config.optimizer == "ppo" else ReinforceEstimator()
        self.processor = RewardProcessor(config.utility, config.baseline, reward=config.reward)
        self.generator_updates = self.graph_updates = 0
        self._rollout = None
        self._behavior = self._frozen_distribution = None

    def sample_solutions(self, batch_size=None):
        config = self.config
        batch_size = config.batch_size if batch_size is None else batch_size
        source = self.distribution
        if config.resolved_cross_training in ("posterior", "prior"):
            source = self._frozen_distribution = copy.deepcopy(self.distribution).eval().requires_grad_(False)
        structures = source.sample(batch_size, self.device)
        # Freeze before generation; relabeled contexts always use this behavior.
        behavior = copy.deepcopy(self.policy).eval().requires_grad_(False)
        if config.resolved_cross_training in ("posterior", "prior"):
            self._behavior = behavior
        X = behavior.sample(structures)
        with torch.no_grad():
            old_distributions = behavior.action_logits(X, structures).log_softmax(-1).detach().clone()
            targets = X.gather(1, structures.permutation).long()
            old_actions = old_distributions.gather(-1, targets.unsqueeze(-1)).squeeze(-1).clone()
        self._rollout = (X, structures, old_actions, old_distributions)
        return X

    def updateDistribution(self, solutionList, scoreList):
        if self._rollout is None or solutionList is not self._rollout[0]:
            raise ValueError("Update requires the population from sample_solutions()")
        try:
            return self._update_population(scoreList)
        finally:
            self._rollout = self._behavior = self._frozen_distribution = None

    def _update_population(self, scoreList):
        config = self.config
        X, structures, old_actions, old_distributions = self._rollout
        # Cached selected-action probabilities are in generation order. Convert
        # to natural variable IDs once, then gather in each training order.
        generation_by_variable = (old_actions.gather(1, structures.permutation.argsort(1))
                                  if config.resolved_cross_training == "prior" else None)
        generation_distributions_by_variable = (
            old_distributions.gather(1, structures.permutation.argsort(1).unsqueeze(-1)
                                     .expand_as(old_distributions))
            if config.resolved_cross_training == "prior" else None)
        if config.adam_state == "reset":
            # Retain policy weights; start fresh moments/step once per population,
            # then share this optimizer across every epoch and minibatch.
            self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.lr)
        values, device = scoreList, self.device
        advantages = self.processor.advantages(values)
        batch = RolloutBatch(X, structures, advantages, old_actions, old_distributions)
        chains = (PosteriorChains(X, structures, self._behavior, self._frozen_distribution)
                  if config.resolved_cross_training == "posterior" else None)
        graph_loss = graph_policy_loss(self.distribution, structures, advantages, config)
        graph_norm = 0.0
        if self.graph_optimizer is not None:
            self.graph_optimizer.zero_grad(set_to_none=True)
            graph_loss.backward()
            graph_norm = gradient_norm(self.distribution.parameters())
            torch.nn.utils.clip_grad_norm_(self.distribution.parameters(), config.grad_clip or float("inf"), error_if_nonfinite=True)
            self.graph_optimizer.step()
            self.graph_updates += 1
        norms = {"sparse": 0.0, "dense": 0.0, "beta": 0.0, "gamma": 0.0}
        total_norm, updates = 0.0, 0
        epochs = config.ppo_epochs if config.optimizer == "ppo" else 1
        for _ in range(epochs):
            if chains is not None or config.resolved_cross_training == "prior":
                # prior is an intentionally off-joint-distribution ablation:
                # every epoch draws independently, without MH or reweighting.
                train_structures = (chains.step(config) if chains is not None
                                    else self._frozen_distribution.sample(len(X), device))
                with torch.no_grad():
                    if generation_by_variable is not None:
                        # Cross-context KL: old GENERATION distribution for the
                        # same variable, compared to current TRAINING context.
                        old_all = generation_distributions_by_variable.gather(
                            1, train_structures.permutation.unsqueeze(-1).expand_as(old_distributions))
                        old_actions = generation_by_variable.gather(1, train_structures.permutation)
                    else:
                        old_all = self._behavior.action_logits(X, train_structures).log_softmax(-1)
                        targets = X.gather(1, train_structures.permutation).long()
                        old_actions = old_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                batch = RolloutBatch(X, train_structures, advantages, old_actions, old_all)
            chunks = torch.randperm(len(X), device=device).split(config.ppo_minibatch_size) if config.optimizer == "ppo" else [torch.arange(len(X), device=device)]
            for indices in chunks:
                result = self.estimator.estimate(self.policy, batch.select(indices), config)
                self.optimizer.zero_grad(set_to_none=True)
                result.loss.backward()
                for name, parameters in self.policy.parameter_groups().items():
                    norms[name] += gradient_norm(parameters)
                norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), config.grad_clip or float("inf"), error_if_nonfinite=True)
                total_norm += norm.item()
                self.optimizer.step()
                self.generator_updates += 1
                updates += 1
        with torch.no_grad():
            final = self.estimator.estimate(self.policy, batch, config)
            metrics = population_metrics(self.policy, self.distribution, X, structures)
        posterior = chains.diagnostics() if chains is not None else dict.fromkeys(POSTERIOR_FIELDS, 0.0)
        training = training_structure_diagnostics(structures, batch.structures)
        if config.resolved_cross_training == "prior":
            # Keep the legacy columns, but MH statistics are not applicable.
            posterior = dict.fromkeys(POSTERIOR_FIELDS, None)
            posterior.update(perm_changed_fraction=training["train_perm_changed_fraction"],
                             dag_changed_fraction=training["train_dag_changed_fraction"],
                             joint_changed_fraction=training["train_joint_changed_fraction"],
                             dag_hamming=training["train_dag_hamming"])
        return {"policy_loss": final.loss.item(), "graph_loss": graph_loss.item(), "grad_norm": total_norm/updates,
                **{name+"_grad_norm": value/updates for name, value in norms.items()}, "graph_grad_norm": graph_norm,
                **final.diagnostics, **metrics, **posterior, **training,
                "generator_updates": self.generator_updates, "graph_updates": self.graph_updates}
