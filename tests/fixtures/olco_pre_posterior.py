# Frozen pre-relabeling reference from 45e7b8b62c89bc40608389e92e211e7d7ed2ffe6; baseline-preservation tests only.
"""OLCO sampling and learning state with generator Adam reset per population."""
import copy
import torch
from eda_strategies.Abstract_EDA import Abstract_EDA
from utils.structure_utils import make_structural_distribution
from utils.olco_utils import make_policy
from utils.estimators import RolloutBatch, ReinforceEstimator, PPOEstimator, graph_policy_loss
from utils.rewards import RewardProcessor
from utils.diagnostics import population_metrics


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

    def sample_solutions(self, batch_size=None):
        config = self.config
        batch_size = config.batch_size if batch_size is None else batch_size
        structures = self.distribution.sample(batch_size, self.device)
        # Snapshot BEFORE generating rollouts; all PPO epochs retain these contexts.
        behavior = copy.deepcopy(self.policy).eval().requires_grad_(False)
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
        config = self.config
        X, structures, old_actions, old_distributions = self._rollout
        if config.adam_state == "reset":
            # Retain policy weights; start fresh moments/step once per population,
            # then share this optimizer across every epoch and minibatch.
            self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.lr)
        values, device = scoreList, self.device
        advantages = self.processor.advantages(values)
        batch = RolloutBatch(X, structures, advantages, old_actions, old_distributions)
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
        self._rollout = None
        return {"policy_loss": final.loss.item(), "graph_loss": graph_loss.item(), "grad_norm": total_norm/updates,
                **{name+"_grad_norm": value/updates for name, value in norms.items()}, "graph_grad_norm": graph_norm,
                **final.diagnostics, **metrics,
                "generator_updates": self.generator_updates, "graph_updates": self.graph_updates}
