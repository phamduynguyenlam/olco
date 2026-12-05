# Benchmark catalog

Both `run.py` and the vendored RL-EDA runner load benchmark data here.

| Directory | Coverage | Instance IDs |
| --- | --- | --- |
| `QUBO/` | RL-EDA PUBOi, `n=64,128,256`, types `0–5`. Original JSON and verified text representations. | `1–10` |
| `nk/`, `nk3/` | Binary and ternary NK for `(n,K)=(64,1),(128,4),(128,5),(256,4),(256,5)`. | `0–9` per shape and alphabet |
| `NASBench101/` | Local official 108-epoch TFRecord and SQLite index. | `0` |
| `BoT/` | Best-of-Traps with `n=80`, `k=5` and 1, 2, 4 or 8 modes. | `0` |

The new NK instance ID is its generation seed. The optimizer seed is
independent. Each `.generated.json` records the seed and the SHA-256 checksum
of the corresponding instance. Regenerate or verify the files from the repo
root with `python scripts/generate_rl_eda_nk.py --catalog`.

The earlier RL-EDA NK files are in `legacy_rl_eda/nk/`. To reproduce a run
on those files, pass the archived instance directory through `--instance-path`.
For example, choose `problems/legacy_rl_eda/nk/256/4` for an earlier NK256 K=4
comparison. The new NK catalog uses different landscapes from earlier runs.

OLCO resolves the catalog from the problem shape. `--instance-path` overrides
the lookup. Unbundled synthetic shapes use deterministic generation controlled
by `--instance` and `--instance-seed`.
