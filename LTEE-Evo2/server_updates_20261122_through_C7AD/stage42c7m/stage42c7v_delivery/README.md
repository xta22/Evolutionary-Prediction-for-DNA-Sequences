# C7V: Evo2 residual correction on the log-odds scale

This CPU-only diagnostic reuses the C7M forecast bundle and saved frozen Evo2 embeddings. It does not reload Evo2 or recompute embeddings.

Instead of adding an Evo2 residual to the history frequency and clipping at 0/1, C7V adds a Ridge correction to the log-odds of the history OLS prediction and applies a sigmoid. The correction head is fit with weighted soft-label binary cross-entropy. Training history offsets are cross-fitted by population. Ridge alpha and correction shrinkage are selected on calibration populations. A zero-shrinkage option is included.

The forecast bundle does not preserve target clone counts. The history probability is therefore clipped to [0.01, 0.99] before converting to log-odds. The outputs report both the original history OLS baseline and this bounded history control, so the effect of the bound can be separated from the Evo2 correction.

## Big Red inputs

- `$HOME/stage42c7m/runs/9110885/input_bundle`
- `$HOME/stage42c7m/runs/9110885/evo2_embeddings`
- Existing `$HOME/envs/evo2` Python environment

## Run

Extract this archive to `$HOME/stage42c7m/stage42c7v_delivery`, then submit `run_stage42c7v.slurm`. Outputs are written under `runs/<job-id>/logit_residual_test/`.
