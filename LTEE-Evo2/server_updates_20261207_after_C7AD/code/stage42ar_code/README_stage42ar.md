# Stage42AR: broad RegulonDB TF-site annotations in LTEE prediction

This tests all supplied direct RegulonDB TF-binding-site overlap annotations (298 interaction records, 180 distinct SNPs), rather than the 11 mutation-rate candidate SNPs. It compares a history-only weighted fractional-BCE ridge head against the same head with direct site-summary features, plus a shuffled-feature control. Validation uses the existing nested population-heldout split labels.

Features summarize per-SNP hit count, unique regulator/target counts, activator/repressor hit counts, confidence-category counts, and TF-promoter/TF-gene/TF-TU hit counts. Evidence categories are retained as separate counts; they are not treated as an ordinal scale.

This is a broad cis-regulatory annotation feature test, not a graph neural network and not a mutation-rate test. It does not calculate whether the REF-to-ALT substitution changes motif affinity.

## Upload and submit on Big Red 200
From local WSL:

```bash
scp "/mnt/c/Users/xiaoyuetang.DESKTOP-09PBS3S/Downloads/stage42ar_ltee_regdb_site_ablation_code.zip" \
  xta1@bigred200.uits.iu.edu:stage42c7m/
```

On Big Red:

```bash
cd "$HOME/stage42c7m"
unzip -o stage42ar_ltee_regdb_site_ablation_code.zip -d "$HOME/stage42ar_code"
mkdir -p "$HOME/stage42c7m/logs"
ls -lh "$HOME/stage42c7ab/runs/9169608/input_bundle/forecast_rows.csv"
sbatch "$HOME/stage42ar_code/run_stage42ar_ltee_regdb_site_ablation.slurm"
```

After completion:

```bash
OUT="$HOME/stage42c7m/runs/9110885/regulondb_direct_site_feature_ablation"
cat "$OUT/report.json"
column -s, -t "$OUT/overall_model_metrics.csv"
column -s, -t "$OUT/paired_deltas.csv"
```

If the forecast file is elsewhere, change `FORECAST` in the SLURM file before submitting.
