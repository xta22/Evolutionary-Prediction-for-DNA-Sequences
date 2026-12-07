# C7AH functional-tag input ablation

This benchmark adds functional annotation as a learned categorical embedding
to the C7AH per-variant GRU and cross-variant-attention GRU. It compares three
matched inputs:

1. `none`: no functional tag;
2. `functional_tag`: the real functional category;
3. `functional_tag_shuffled`: a category shuffled across genes as a negative
   control.

The tag is supplied as an input to the frequency-prediction model. This is not
an auxiliary task that trains a network to infer a tag from DNA. Fitness truth
under `truth_RESTRICTED/` is never read.

## Install files in WSL

Download and unzip `stage42c7ah_tagger_gru_benchmark.zip` to Windows Downloads,
then in WSL:

```bash
WORK="$HOME/LTEE-Ecoli/LTEE_prospective/stage42c7ah"
PKG="/mnt/c/Users/xiaoyuetang.DESKTOP-09PBS3S/Downloads/stage42c7ah_tagger_gru_benchmark.zip"
mkdir -p "$WORK/code"
unzip -o "$PKG" -d "$WORK/code"
```

The archive includes the matching updated untagged benchmark module, which the
tag benchmark imports.

## Run on the current five-seed pilot

Use the same train/calibration/test split as the untagged benchmark:

```bash
python3 "$WORK/code/stage42c7ah_tagger_gru_benchmark.py" \
  --input-dir "$WORK/pilot/public" \
  --output "$WORK/pilot/tagger_benchmark" \
  --train-seeds 1000 1001 1002 \
  --calibration-seeds 1003 \
  --test-seeds 1004 \
  --scenarios neutral context_mutation tag_selection epistasis \
  --epochs 40 \
  --batch-size 4
```

The pilot has only one independent test seed. Use this run to confirm the tag
ablation works; use more independent seeds before making a performance claim.

## Main outputs

- `paired_tag_deltas_by_scenario.csv`: real-tag versus no-tag and shuffled-tag
  test-set comparisons, paired by seed.
- `summary_by_scenario.csv`: metrics by scenario, architecture, and tag input.
- `heldout_fold_metrics.csv`: fold-level test predictions and scores.
- `model_selections.csv`: persistence blend selected on calibration seeds.
- `tag_vocabularies.json`: category IDs learned from training seeds only.
