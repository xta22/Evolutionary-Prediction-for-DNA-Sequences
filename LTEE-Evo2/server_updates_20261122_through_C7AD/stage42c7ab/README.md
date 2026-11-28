# Stage 4.2C.7AB — variable-horizon forecast comparison

This exploratory run tests whether adding a simple time-span feature allows Evo2 embeddings to improve forecasts across unequal intervals between observed LTEE snapshots.

## Design

- Each row forecasts a cutoff-observed SNP allele frequency at the immediately next observed snapshot. The actual interval is supplied as `h=(target_generation-cutoff_generation)/10,000`; this is variable-horizon snapshot forecasting, not a frequency prediction at every generation and not iterative rollout.
- Train/calibration/confirmation bands are chronological. Confirmation requires target generation >30,000 and cutoff generation >=30,000. Rows without two history snapshots or with fewer than two clones at either endpoint are excluded.
- Both fitted heads receive the same history and time features: cutoff frequency `p`, previous-to-cutoff trend per 10,000 generations, `h`, `p*h`, and `trend*h`. One head is history+horizon only; the other adds 16 random-projected frozen Evo2 alternate-minus-reference SNP-window features. Persistence (`qhat=p`) is a reference baseline.
- Nested leave-one-population-out evaluation trains and calibrates on the other populations and scores only the held-out population's confirmation rows. Calibration selects L2 strength and the blend with persistence by population-macro target-clone log loss.
- Sequences are REL606 reference windows with the focal SNP substituted. They do not include clone-specific backgrounds. Both model arms use exactly the same rows and temporal features.

## WSL preparation

Extract this code ZIP into the local repository's C7 directory, for example:

```bash
cd "$HOME/evolution-repo-wsl"
V3="LTEE-WSL-Research-Snapshot/ltee_v3"
CODE="$V3/_stage42c7ab_unpack"
mkdir -p "$CODE"
unzip -o "$HOME/Downloads/stage42c7ab_variable_horizon.zip" -d "$CODE"

SNAPSHOTS="$HOME/LTEE-Ecoli/LTEE_prospective/v3c_stage42c7f_panel_inventory/population_snapshots.csv"
MANIFEST="$HOME/LTEE-Ecoli/LTEE_prospective/manifests/observed_clone_manifest.csv"
GD_DIR="$HOME/LTEE-Ecoli/LTEE-clone-curated"
REFERENCE="$HOME/LTEE-Ecoli/reference/REL606.gbk"
OUT="$HOME/LTEE-Ecoli/LTEE_prospective/v3c_stage42c7ab_variable_horizon"
mkdir -p "$OUT"

python -u "$CODE/stage42c7g_ltee_next_snapshot_folds.py" \
  --snapshot-csv "$SNAPSHOTS" --output "$OUT/inventory"
python -u "$CODE/stage42c7ab_guard_next_snapshot_folds.py" \
  --inventory "$OUT/inventory/next_snapshot_forecast_rows.csv" \
  --output-dir "$OUT/guarded"
python -u "$CODE/stage42c7i_ltee_snp_frequency_baseline.py" \
  --folds "$OUT/guarded/temporally_guarded_next_snapshot_folds.csv" \
  --manifest "$MANIFEST" --gd-dir "$GD_DIR" --output "$OUT/frequencies"
python -u "$CODE/stage42c7k_ltee_frequency_trend.py" \
  --input "$OUT/frequencies/snp_frequency_rows.csv" \
  --folds "$OUT/guarded/temporally_guarded_next_snapshot_folds.csv" \
  --snapshots "$SNAPSHOTS" --manifest "$MANIFEST" --gd-dir "$GD_DIR" \
  --output "$OUT/history" --bootstrap-replicates 1000
python -u "$CODE/stage42c7m_prepare_evo2_windows.py" \
  --input "$OUT/history/feature_rows_with_history.csv" \
  --reference "$REFERENCE" --output "$OUT/evo2_input"
```

The final command creates `$OUT/evo2_input_transfer.zip`. Check the guard report before submitting: it should show train, calibration, and confirmation folds and a range of actual horizons. Do not change split thresholds after looking at confirmation scores.

## Transfer and submit on Big Red

Download this code ZIP and keep it at `$HOME/Downloads/stage42c7ab_variable_horizon.zip`, then run from WSL:

```bash
ssh xta1@bigred200.uits.iu.edu 'mkdir -p ~/stage42c7ab/logs'
scp "$HOME/Downloads/stage42c7ab_variable_horizon.zip" \
  xta1@bigred200.uits.iu.edu:~/stage42c7ab/stage42c7ab_code.zip
scp "$HOME/LTEE-Ecoli/LTEE_prospective/v3c_stage42c7ab_variable_horizon/evo2_input_transfer.zip" \
  xta1@bigred200.uits.iu.edu:~/stage42c7ab/variable_horizon_transfer.zip
```

On Big Red:

```bash
cd "$HOME/stage42c7ab"
unzip -o stage42c7ab_code.zip -d .
sbatch run_stage42c7ab.slurm
```

The batch job uses the existing Big Red Evo2 environment and the `gpu` partition. If your account, partition, or module setup differs, update the Slurm header/setup to match the successful C7M Big Red job. Results are written under `runs/<jobid>/results/`.

## Interpretation

Primary result: `paired_population_deltas.csv`, especially `evo2_history_horizon_minus_history_horizon`. Negative values favor adding Evo2. Also inspect `horizon_stratified_metrics.csv`; some horizon strata may have very few held-out populations. Population is the bootstrap unit (12 clusters), not individual SNP rows.

This remains development evidence because LTEE confirmation outcomes have already been examined. A good result would motivate a later locked evaluation; it would not establish generation-by-generation trajectories or biological generalization by itself.
