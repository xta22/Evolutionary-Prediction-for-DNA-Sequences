# Stage 4.2C.7AA: first three diagnostics

CPU-only audit of existing C7X/C7Z artifacts. It checks (1) C7X/C7Z row and fold alignment, (2) target-frequency sampling resolution using target clone IDs, and (3) held-out incremental value of Evo2 features over matched history-only heads. It does not rerun Evo2 or refit heads.

## Required inputs

- C7X `input_bundle/forecast_rows.csv` and `input_bundle/context_map.csv`
- Temporally guarded folds CSV containing `population`, `cutoff_generation`, `target_generation`, and semicolon-separated `target_clone_ids`
- C7Z output `heldout_predictions.csv`

The audit stops if labels cannot be connected to target clone IDs. It reports any row/fold/prediction mismatches in `report.json`, so a nonzero mismatch count is a signal to pause before interpreting model scores.

## Run on Big Red

```bash
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

python -u stage42c7aa_first_three_diagnostics.py \
  --input-dir "$HOME/stage42c7m/runs/stage42c7x_9144721/input_bundle" \
  --folds "$HOME/stage42c7m/temporally_guarded_folds.csv" \
  --c7z "$HOME/stage42c7m/runs/9155510" \
  --output "$HOME/stage42c7m/runs/9155510/first_three_diagnostics"
```

Adjust the two run paths if your C7X/C7Z job IDs differ. The output directory must be new or empty. NumPy and Evo2 are not needed by this script; a CPU-only Python 3.11 environment is sufficient.

## Outputs

- `report.json`: integrity counts, denominator distribution, hashes, and limits
- `target_frequency_resolution_by_row.csv` and `_by_fold.csv`: clone denominator and `1/n` frequency step
- `target_frequency_resolution_summary.csv`: how many rows and distinct q values occur at each denominator
- `q_not_reconstructible_from_clone_counts.csv`: should be empty if q and clone counts agree
- `c7z_population_macro_metrics.csv`: C7Z head scores recomputed with the original macro-fold / macro-population scheme
- `evo2_incremental_paired_deltas.csv`: matched Evo2-head minus history-only differences, bootstrap clustered by population

Negative paired deltas favor the Evo2 head. Only 12 populations are available, and previously seen confirmation results make these development diagnostics rather than a blind test.
