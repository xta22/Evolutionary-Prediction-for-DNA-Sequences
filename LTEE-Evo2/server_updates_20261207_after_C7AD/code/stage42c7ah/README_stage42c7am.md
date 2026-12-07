# C7AM: latent cross-variant GRU on C7AH simulator data

Runs the scalable cross-variant model from the LTEE C7AL experiment on the existing C7AH 30-seed simulator data. It compares persistence, the existing per-variant GRU, and latent cross-variant attention + temporal GRU using the same seed split.

## Validation split

- Train seeds: 1000–1017
- Calibration seeds: 1018–1023
- Test seeds: 1024–1029
- Scenarios: neutral, context mutation, tag selection, epistasis

The persistence blend is selected only on calibration seeds by macro target-clone log loss. Test seeds are used only for final scoring.

## Inputs

The public simulator data must already be at:

```text
$HOME/stage42c7ah/expanded_30seed/public
```

The Python script imports the existing `stage42c7ah_gru_benchmark.py` from the same directory for the shared data loader, per-variant baseline, loss, and metrics. Keep that file in `$HOME/stage42c7ah`.

## Resource request

The previous C7AH GRU job (job 9244079) completed in 16 minutes 30 seconds with batch `MaxRSS=1,384,208K`, despite requesting 32 GB. This run has two trained architectures per scenario and requests 4 GB host memory and 1 hour on one GPU.

## Install and submit

Place `stage42c7am_simulator_latent_gru.py` and `run_stage42c7am_simulator_latent_gru.slurm` in `$HOME/stage42c7ah`, then run:

```bash
cd "$HOME/stage42c7ah"
sbatch run_stage42c7am_simulator_latent_gru.slurm
```

The Slurm file includes the required `--account=r00998` directive. Results are written to `runs/JOBID/latent_cross_variant_gru/`.

## Outputs

`report.json`, `summary_by_scenario.csv`, `paired_deltas_by_scenario.csv`, `model_selections.csv`, `heldout_fold_metrics.csv`, and model checkpoints. Negative paired deltas favor the model named on the left.

The simulator check establishes whether the model can exploit these known synthetic mechanisms; it does not validate the simulator as a realistic proxy for LTEE.
