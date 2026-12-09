# RL-EDA history conditioning

The standalone RL-EDA baseline supports optional `--history-context`.
It encodes per-variable action frequencies and mean global fitness from
previous evaluated populations. The history is frozen through the
population update.

```powershell
python -u baseline/RL-EDA/source_code/main_rl_eda.py QUBO 128 5 --instance 1 --history-context --device cuda:0 --seed 0
```

Historical OLCO teacher-NLL runs with history conditioning require their
original revision. The current OLCO teacher uses the classifier's
evaluated observations through its BCE training workflow.
