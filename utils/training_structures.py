"""Mode-independent final-epoch structure coverage, without random draws."""
import torch

from .structure_utils import eligible_edges


TRAIN_STRUCTURE_FIELDS = [
    "train_perm_changed_fraction", "train_dag_changed_fraction", "train_joint_changed_fraction",
    "train_perm_kendall_distance", "train_dag_hamming",
]


@torch.no_grad()
def training_structure_diagnostics(original, training):
    """Mean distances to generation states at the final PPO epoch.

    Kendall is normalized to [0,1]: inversions / binom(n,2), zero for n=1.
    Each inversion flips two directed precedence-mask entries. DAG Hamming is
    an unnormalized count of differing directed adjacency entries, not edges
    of the undirected skeleton. Joint changed means BOTH components differ.
    """
    perm_changed = (training.permutation != original.permutation).any(1)
    graph_diff = training.adjacency != original.adjacency
    dag_changed = graph_diff.any((1, 2))
    n = original.permutation.shape[1]
    precedence_diff = eligible_edges(original.permutation) ^ eligible_edges(training.permutation)
    kendall = precedence_diff.sum((1, 2)).float() / max(n * (n - 1), 1)
    return {"train_perm_changed_fraction": perm_changed.float().mean().item(),
            "train_dag_changed_fraction": dag_changed.float().mean().item(),
            "train_joint_changed_fraction": (perm_changed & dag_changed).float().mean().item(),
            "train_perm_kendall_distance": kendall.mean().item(),
            "train_dag_hamming": graph_diff.sum((1, 2)).float().mean().item()}
