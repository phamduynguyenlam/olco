"""Fixed-order binary autoregressive policy with one MLP per variable."""
from .continuous_policy import ContinuousARPolicy


class UnconditionalARPolicy(ContinuousARPolicy):
    policy_arch = 'ar'
    input_encoding = 'masked-onehot+visibility+target-embedding'
    combiner_type = 'per-variable-prefix-mlp'

    def __init__(self, dimension, hidden=64, layers=2, embedding_dim=16, uniform_mix=.02):
        super().__init__(dimension, latent_dim=0, hidden=hidden, layers=layers,
                         embedding_dim=embedding_dim, uniform_mix=uniform_mix)

    def _empty_context(self, batch_size):
        return self.backbone.variable_embedding.weight.new_empty(batch_size, 0)

    def action_logits(self, X):
        return super().action_logits(X, self._empty_context(len(X)))

    def log_prob(self, X):
        logs = self.action_logits(X).log_softmax(-1)
        return logs.gather(-1, X.long().unsqueeze(-1)).squeeze(-1).double().sum(-1)

    def sample(self, batch_size, generator=None):
        return super().sample(self._empty_context(batch_size), generator=generator)
