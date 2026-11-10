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
