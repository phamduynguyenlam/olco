# Branch workflow

Work directly on `main` in this repository. Do not create or switch to a feature
or refactor branch unless the user explicitly requests it.

# Validation and smoke-test outputs

The user authorizes automatic cleanup of logs and generated artifacts from
validation and smoke tests. Use temporary directories for these runs whenever
possible. Once verification and inspection are complete, automatically remove
their output directories, logs, checkpoints, diagnostics, and generated figures;
do not ask for confirmation again. If direct deletion is unavailable, use the
Recycle Bin. After a failed check, inspect and summarize the failure before
cleaning its temporary outputs.

Identify cleanup targets from the purpose and exact output paths of the checks,
not from a small evaluation budget alone. Preserve research experiments,
comparison reports, active experiment runs, source code, tests, and fixtures.
Before recursive cleanup, verify the resolved absolute paths are inside the
intended temporary or test-output directory.

# Run directory naming

For new research runs, use the common `algorithm_problem_start-time` naming
helpers in `utils/run_naming.py`. Include problem size, QUBO type/NK K, source,
instance and seed where applicable. Timestamps use Asia/Saigon (UTC+07:00) with
microseconds. Timestamp sweep children immediately before each child starts,
not when the full sweep is planned. Prefer automatic names over ad hoc `--out`
paths in examples and commands. Explicit `--out` paths remain exact overrides.
Do not rename active or historical result directories without an explicit request.

# Text logs

Keep `metrics.txt` in the same CONFIG/TRAIN/DONE line format as terminal output,
using the same fields, precision, ordering and `--log-every` interval. CSV files
continue to store every population and all metrics. Do not replace terminal
mirrors with aligned tables. Preserve live log files when exporting snapshots.

# Benchmark comparisons

New continuous AR experiments use one independent MLP per variable. Write out
the ratio in user-facing surrogate formulas without clipping, and describe
clipping separately as an experimental setting.

When removing a training path, remove its CLI options, configuration fields
and branches that no longer select any behavior. Keep migration for existing
supported checkpoints where needed.

Default to QUBO128 type 5 from RL-EDA. Start on instance 1, then extend to
at least instances 1–5. Match seeds 0–4 across methods. Use 10,000 FE per
instance and seed and report best-so-far at 1,000, 2,000, 5,000 and 10,000 FE.
Use population 10, 50 full-batch Adam updates per population, Adam reset each
population, learning rate 0.001, signed ranks from -1 to +1, KL coefficient 1
for objectives that have KL, entropy coefficient 0 and gradient norm cap 10.
Keep the backbone initialization matched within each ablation pair.
Disclose differences in solver, refresh schedule, batched instance count and
compute cost. Explicit experiment flags can override the benchmark defaults.
