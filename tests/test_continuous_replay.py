import pytest
import torch

from utils.elite_replay import EliteReplayBuffer


def test_top_replay_view_uses_fitness_and_lexicographic_ties():
    solutions = torch.tensor([[0,0,0],[0,1,0],[0,0,1],[1,1,1],[0,0,0]])
    rewards = torch.tensor([9.,8.,8.,1.,10.])
    latents = torch.zeros((len(solutions),1))
    top = EliteReplayBuffer(4,2,64,selection='top')
    diverse = EliteReplayBuffer(4,2,1,selection='diverse')
    assert top.select_elites()==()
    for buffer in (top,diverse):
        buffer.add(solutions,rewards,latents,0)
    assert len(top)==4
    assert [entry['solution'].tolist() for entry in top.select_elites()]==[[0,0,0],[0,0,1]]
    assert [entry['fitness'] for entry in top.select_elites()]==[9.,8.]
    assert [entry['solution'].tolist() for entry in diverse.select_elites()]==[[0,0,0],[1,1,1]]
    previous = top.select_elites()
    top.add(solutions[:1],torch.tensor([99.]),latents[:1],1)
    assert top.select_elites() is previous
    top.add(torch.tensor([[1,0,0]]),torch.tensor([11.]),latents[:1],1)
    assert len(top)==4 and top.select_elites() is not previous
    assert [entry['fitness'] for entry in top.select_elites()]==[11.,9.]
    assert all(entry['fitness']!=1. for entry in top.state_dict()['entries'])
    restored = EliteReplayBuffer(4,2,64,selection='top')
    restored.load_state_dict(top.state_dict())
    assert [entry['solution'].tolist() for entry in restored.select_elites()]==[[1,0,0],[0,0,0]]
    with pytest.raises(ValueError,match='selection mismatch'):
        diverse.load_state_dict(top.state_dict())


def test_dedup_and_elite_selection_keep_top_fitness_and_break_ties_deterministically():
    x = torch.tensor([[0,0,0],[0,0,1],[1,0,1],[1,1,0],[1,1,1],[0,1,0]])
    fitness = torch.tensor([10.,9.,1.,6.,6.,-2.],dtype=torch.double)
    z = torch.arange(12,dtype=torch.double).reshape(-1,2)
    buffer = EliteReplayBuffer(5,4,2)
    reversed_buffer = EliteReplayBuffer(5,4,2)
    buffer.add(x,fitness,z,0)
    reversed_buffer.add(x.flip(0),fitness.flip(0),z.flip(0),0)
    # 110 and 111 first tie on Hamming distance and fitness. The smaller key
    # wins. Of the remaining distance-one entries, 111 has higher fitness.
    expected = [[0,0,0],[0,0,1],[1,1,0],[1,1,1]]
    assert [entry['solution'].tolist() for entry in buffer.select_elites()]==expected
    assert [entry['solution'].tolist() for entry in reversed_buffer.select_elites()]==expected
    before = buffer.select_elites()
    buffer.add(x[:1].expand(9,-1),fitness[:1].expand(9),z[:1].expand(9,-1),1)
    after = buffer.select_elites()
    assert len(buffer)==5 and len(after)==4 and after is before
    torch.testing.assert_close(after[0]['generation_latent'],z[0])
    assert after[0]['round_found']==0
