"""Uniform solution draws and the teacher-PPO mixture proposal."""
import torch


def _uniform_solutions(count, action_sizes, device, generator):
    result = torch.empty((count,len(action_sizes)),device=device,dtype=torch.long)
    for size in sorted(set(action_sizes)):
        variables = [index for index,cardinality in enumerate(action_sizes) if cardinality==size]
        result[:,variables] = torch.randint(size,(count,len(variables)),device=device,generator=generator)
    return result


@torch.no_grad()
def _proposal(behavior, latents, action_sizes, config, component_rng, sample_rng):
    count = len(latents)*config.teacher_candidates
    uniform = torch.rand(count,generator=component_rng)<config.teacher_uniform_prob
    num_uniform = int(uniform.sum())
    uniform = uniform.to(latents.device)
    result = torch.empty((count,len(action_sizes)),device=latents.device,dtype=torch.long)
    if num_uniform:
        result[uniform] = _uniform_solutions(num_uniform,action_sizes,latents.device,sample_rng)
    if num_uniform<count:
        repeated_latents = latents.repeat_interleave(config.teacher_candidates,dim=0)
        result[~uniform] = behavior.sample(repeated_latents[~uniform],generator=sample_rng)
    if latents.is_cuda:
        torch.cuda.synchronize(latents.device)
    return result,num_uniform
