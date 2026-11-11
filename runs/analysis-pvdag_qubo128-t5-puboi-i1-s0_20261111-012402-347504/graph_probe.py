"""Neural-only graph sensitivity at saved best solutions; zero objective FE."""
import hashlib
import json
from pathlib import Path
import sys

import torch

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE))
from utils.checkpoints import load_checkpoint
from utils.structure_utils import Structures
from environment import QUBO


def forbidden(*args, **kwargs):
    raise AssertionError("Read-only analysis must not query objectives or step optimizers")


def main():
    torch.set_num_threads(1)
    QUBO.evaluate = forbidden
    torch.optim.Adam.step = forbidden
    names = {
        "ppo4": "pvdag-main",
        "ppo50": "olco-pervar-dag_qubo128-t5-puboi-i1-s0_20261110-223547-386390",
    }
    result = {}
    with torch.no_grad():
        for label, name in names.items():
            checkpoint = WORKSPACE / "runs" / name / "checkpoint.pt"
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            policy, payload = load_checkpoint(checkpoint, "cpu")
            policy.eval().requires_grad_(False)
            prior = payload["structural_distribution"]
            torch.manual_seed(20261111)
            all_js, all_empty, all_dense = [], [], []
            for _ in range(4):
                permutation = torch.randperm(policy.dimension).expand(32, -1).clone()
                graphs = prior.graph_prior.sample(32, permutation)
                context = Structures(permutation, graphs)
                empty = Structures(permutation, torch.zeros_like(graphs))
                X = torch.tensor(payload["best_solution"])[None].expand(32, -1)
                logits = policy.action_logits(X, context).double()
                zero_logits = policy.action_logits(X, empty).double()
                dense, _ = policy.branch_logits(X, context)
                dense = dense.gather(1, permutation[:, :, None].expand(-1, -1, policy.alphabet_size)).double()
                logs = logits.log_softmax(-1)
                probabilities = logs.exp()
                mixture_log = probabilities.mean(0, keepdim=True).log()
                all_js.append((probabilities*(logs-mixture_log)).sum(-1).mean().item())
                all_empty.append((probabilities*(logs-zero_logits.log_softmax(-1))).sum(-1).mean().item())
                all_dense.append((probabilities*(logs-dense.log_softmax(-1))).sum(-1).mean().item())
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
            torch.manual_seed(20261111)
            samples = policy.sample(prior.sample(128))
            best = torch.tensor(payload["best_solution"])[None]
            distances = (samples != best).sum(1).double()
            result[label] = {
                "graph_js_nats_per_decision": sum(all_js)/len(all_js),
                "kl_to_empty_graph_nats_per_decision": sum(all_empty)/len(all_empty),
                "kl_to_removed_sparse_nats_per_decision": sum(all_dense)/len(all_dense),
                "contexts": "saved best solution; 4 fixed orders, 32 independent graphs per order",
                "scope": "local neural sensitivity only, not I(G;X), global diversity, or fitness benefit",
                "diagnostic_objective_evaluations": 0,
                "optimization_fe": 0,
                "checkpoint_sha256": digest,
                "fresh_unscored_samples": 128,
                "mean_bits_from_saved_best": distances.mean().item(),
                "min_bits_from_saved_best": distances.min().item(),
                "exact_saved_best_matches": int((distances == 0).sum()),
                "unique_unscored_samples": len(torch.unique(samples, dim=0)),
            }
    out = Path(__file__).with_name("graph_probe.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
