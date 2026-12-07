# C7AF: Joint-genome temporal simulator experiment

This is a development experiment on synthetic 96-site, four-base clone genomes. It compares:

1. `per_site_gru`: each site's own sequence of sampled A/C/G/T frequencies is passed through a shared GRU.
2. `joint_genome_temporal`: a Transformer encodes each sampled clone across all sites; mean/max pooling combines sampled clones without using their order; a temporal GRU reads those population snapshots and their generation gaps; a head forecasts A/C/G/T frequencies at every site.
3. Persistence: the latest sampled site frequencies.

The joint model has no explicit pairwise/dependency labels. It can use patterns across sites in the sampled clone genomes. The output is a population-level base-frequency forecast, not a generated future clone haplotype. This keeps the endpoint comparable to the site's frequency forecasting task while testing a genome-wide encoder.

## Generate expanded simulations in WSL

Use 30 independent seeds, 15 training seeds, 5 calibration seeds, and 10 held-out test seeds. Sampling 32 clones per snapshot gives frequency steps of 1/32. The simulator is NumPy-only.

```bash
PKG="/mnt/c/Users/xiaoyuetang.DESKTOP-09PBS3S/Downloads/stage42c7af_temporal_simulator_code.zip"
WORK="$HOME/LTEE-Ecoli/LTEE_prospective/stage42c7af"
mkdir -p "$WORK/code"
unzip -o "$PKG" -d "$WORK/code"

SIM="$WORK/sim_data"
python3 "$WORK/code/stage42c7af_simulate.py" \
  --output "$SIM" \
  --seeds $(seq 1000 1029) \
  --sample-size 32 \
  --individuals 240 \
  --sites 96 \
  --generations 80 \
  --observe-step 10 \
  --horizon 10
```

The generator includes neutral, heterogeneous mutation-rate, context-dependent mutation, regime shift, recombination, selection-only, and epistasis scenarios. The current train/test design holds out seeds, not scenarios; each model is trained and tested within the same specified scenario.

## Transfer to Big Red

From WSL, transfer the code zip and simulator data archive to Big Red. Compress the generated data first:

```bash
tar -czf "$WORK/stage42c7af_sim_data.tar.gz" -C "$WORK" sim_data
scp "$PKG" "$WORK/stage42c7af_sim_data.tar.gz" \
  xta1@bigred200.uits.iu.edu:~/stage42c7af/
```

On Big Red:

```bash
mkdir -p "$HOME/stage42c7af/logs" "$HOME/stage42c7af/sim_data"
cd "$HOME/stage42c7af"
unzip -o stage42c7af_temporal_simulator_code.zip
tar -xzf stage42c7af_sim_data.tar.gz -C "$HOME/stage42c7af"
sbatch run_stage42c7af_train.slurm
```

The batch script uses the existing Big Red Evo2 environment because it already contains PyTorch; it does not run Evo2 or Nucleotide Transformer inference.

## Outputs

- `report.json`
- `heldout_fold_metrics.csv`
- `model_selections.csv`
- `summary_by_scenario.csv`
- `paired_deltas_by_scenario.csv`
- model checkpoints (`*.pt`)

Calibration selects a persistence blend by categorical log loss on calibration seeds. Final metrics are scored only on test seeds, with seed-level bootstrap intervals. Because the output head predicts site marginals, this experiment does not claim a joint probability model for future haplotypes. It tests whether whole-genome information in historical sampled clones improves future population-level site-frequency forecasts over a per-site temporal GRU.
