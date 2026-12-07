# C7AH untagged GRU benchmark

This script runs the previous GRU model comparison on the sparse, reference-
scale simulator output before adding functional gene tags.

## Models

- `persistence`: predict the last observed sampled allele frequency.
- `per_variant_gru`: a shared temporal GRU reads each candidate mutation's own
  frequency history.
- `cross_variant_attention_gru`: at each historical snapshot, attention
  exchanges information among the candidate mutation tokens; a temporal GRU
  then predicts each mutation's target frequency.

Both neural models receive the same features: sampled frequency history,
generation and interval, normalized chromosome coordinate, and ref/alt bases.
They do not receive `functional_tag` or `functional_tag_shuffled`. The attention
model learns context across variant trajectories; it does not yet use explicit
clone-level pairwise co-occurrence counts. A later tag experiment should add
true and shuffled functional-tag inputs while preserving the same split.

Training uses binomial cross-entropy from `target_count` and
`target_sample_size`. Calibration seeds select the blend with persistence. Test
seeds are held out from fitting and calibration. Splits must be by seed, never
by individual forecast rows.

## Run the current pilot in WSL

The simulator output directory from the previous run is:

```bash
WORK="$HOME/LTEE-Ecoli/LTEE_prospective/stage42c7ah"
INPUT="$WORK/pilot/public"
```

Copy `stage42c7ah_gru_benchmark.py` into `$WORK/code/`, then run:

```bash
python3 "$WORK/code/stage42c7ah_gru_benchmark.py" \
  --input-dir "$INPUT" \
  --output "$WORK/pilot/gru_benchmark" \
  --train-seeds 1000 1001 1002 \
  --calibration-seeds 1003 \
  --test-seeds 1004 \
  --scenarios neutral context_mutation tag_selection epistasis \
  --epochs 40 \
  --batch-size 4
```

PyTorch must be available in the Python environment. CUDA is used when
available; otherwise the script runs on CPU.

## Outputs

- `heldout_fold_metrics.csv`: held-out forecast scores for every fold and model.
- `model_selections.csv`: persistence blend selected using calibration seeds.
- `summary_by_scenario.csv`: metrics averaged across folds, populations, and
  test seeds.
- `paired_deltas_by_scenario.csv`: paired model differences by test seed.
- `report.json`: model definitions, split counts, and limitations.
- One checkpoint per scenario and neural model.

The existing five-seed pilot has only one independent test seed under the
example split. Treat it as a pipeline check, not evidence of stable improvement.
