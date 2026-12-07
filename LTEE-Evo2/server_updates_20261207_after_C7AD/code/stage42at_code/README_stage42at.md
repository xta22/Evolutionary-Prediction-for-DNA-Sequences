# Stage42AT: LTEE GRU ablation with broad RegulonDB direct-site summaries

Compares the same per-variant temporal GRU under three inputs: (1) frequency history only, (2) frequency history plus true TF-site annotation summaries, and (3) frequency history plus the same annotation vectors shuffled among hit variants. Training/calibration/test use the existing population-heldout split labels.

The GRU reconstructs each variant's history from the forecast table's previous/cutoff/target observations, retaining observations at or before each cutoff. It predicts target frequency for an already represented SNP. It is not a mutation-rate model and does not propagate information over graph edges.

The 12 static features are edge/hit counts, regulator/target counts, activator/repressor counts, confidence counts, and TF-RISet type counts. No TF identity embedding, 2-hop edge, or REF/ALT motif-affinity change is included.

## Upload from local WSL
```bash
scp "/mnt/c/Users/xiaoyuetang.DESKTOP-09PBS3S/Downloads/stage42at_ltee_gru_site_ablation_code.zip" \
  xta1@bigred200.uits.iu.edu:stage42c7m/
```

## Submit on Big Red 200
```bash
cd "$HOME/stage42c7m"
unzip -o stage42at_ltee_gru_site_ablation_code.zip -d "$HOME/stage42at_code"
mkdir -p "$HOME/stage42c7m/logs"
ls -lh "$HOME/stage42c7ab/runs/9169608/input_bundle/forecast_rows.csv"
sbatch "$HOME/stage42at_code/run_stage42at_ltee_gru_site_ablation.slurm"
```

After completion:
```bash
OUT="$HOME/stage42c7m/runs/9110885/regulondb_site_gru_ablation"
cat "$OUT/report.json"
column -s, -t "$OUT/overall_model_metrics.csv"
column -s, -t "$OUT/paired_deltas.csv"
```
