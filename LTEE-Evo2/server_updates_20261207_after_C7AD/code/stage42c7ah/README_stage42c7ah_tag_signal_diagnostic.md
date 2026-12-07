# C7AH tag-signal diagnostic

This read-only diagnostic checks three things after the 30-seed benchmark:

1. How much training/calibration/test data each functional-tag category has.
2. Whether observed next-snapshot frequency changes differ across tags, both
   overall and within broad cutoff-frequency bins.
3. Which Persistence/GRU blend was selected on calibration data.

It reads only `public/` simulator forecast rows and the benchmark output. It
does not read `truth_RESTRICTED/`, retrain models, or change calibration. The
frequency-change table is descriptive; rows from the same trajectory are
correlated and are not independent replicates.

Run on Big Red after transferring `stage42c7ah_tag_signal_diagnostic.py`:

```bash
cd "$HOME/stage42c7ah"
module load python/gpu/3.11.5

BENCH=$(find "$HOME/stage42c7ah/runs" \
  -path '*/tagger_benchmark/report.json' \
  -printf '%T@ %h\n' | sort -nr | head -n 1 | cut -d' ' -f2-)

python stage42c7ah_tag_signal_diagnostic.py \
  --input-dir "$HOME/stage42c7ah/expanded_30seed/public" \
  --benchmark-dir "$BENCH" \
  --output "$BENCH/tag_signal_diagnostic" \
  --train-seeds $(seq 1000 1017) \
  --calibration-seeds $(seq 1018 1023) \
  --test-seeds $(seq 1024 1029) \
  --scenarios neutral context_mutation tag_selection epistasis
```

Inspect the outputs:

```bash
OUT="$BENCH/tag_signal_diagnostic"
column -s, -t "$OUT/calibration_blends.csv"
column -s, -t "$OUT/tag_category_trajectories.csv" | less -S
cat "$OUT/report.json"
```

`calibration_blends.csv` has one row per scenario, architecture, and tag
condition. The benchmark's historical column name
`selected_persistence_blend` is misleading: the scoring equation is
`(1 - blend) * cutoff_frequency + blend * GRU_prediction`. Therefore 0 means
Persistence only and 1 means GRU only. The diagnostic adds explicit GRU and
Persistence fractions. In `tag_category_trajectories.csv`, compare real and
shuffled tag groups, focusing first on `tag_selection`, training rows, and
similar cutoff-frequency bins.
