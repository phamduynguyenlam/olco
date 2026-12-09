"""Uniform draws over benchmark encodings."""
import torch


def _uniform_solutions(count, action_sizes, device, generator):
    result = torch.empty((count,len(action_sizes)),device=device,dtype=torch.long)
    for size in sorted(set(action_sizes)):
        variables = [index for index,cardinality in enumerate(action_sizes) if cardinality==size]
        result[:,variables] = torch.randint(size,(count,len(variables)),device=device,generator=generator)
    return result
