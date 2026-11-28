# C7T: matched regularization comparison

This CPU-only diagnostic reuses the C7M Big Red forecast bundle and the saved Evo2 embeddings. It does not load Evo2 or rerun embedding inference.

It compares the existing persistence and history OLS baselines with (a) history-only Ridge and (b) history-plus-Evo2 Ridge. Both Ridge models use the same train-only weighted standardization, hierarchical row weights, Ridge alpha grid, calibration objective, and persistence-blend grid. A further history-only Ridge uses the joint model's selected alpha, with its blend calibrated separately. This helps isolate whether the joint model's apparent weakness was caused by applying regularization to history features as well as Evo2 features.

The nested evaluation holds out one population at a time. Models fit on other populations' TRAIN rows, tune alpha/blend on other populations' CALIBRATION rows, and score only the held-out population's CONFIRMATION rows. Results remain exploratory because confirmation results from earlier development were already inspected.

## Big Red inputs expected

- `runs/9110885/input_bundle/`
- `runs/9110885/evo2_embeddings/`
- Existing Big Red Python environment at `$HOME/envs/evo2`

## Run

Unzip this delivery somewhere under `$HOME/stage42c7m`, then submit a CPU Slurm job using the accompanying `run_stage42c7t.slurm`. Edit `ACCOUNT_ID` only if the Big Red account differs from `r00998`.

Outputs are written under `runs/<job-id>/matched_regularization/`.

Key files: `report.json`, `overall_model_metrics.csv`, `paired_deltas.csv`, `outer_model_selections.csv`, and `heldout_predictions.csv`.
