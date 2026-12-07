#!/bin/bash
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --job-name=c7ar-regsite
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --output=logs/c7ar-regsite-%j.out
#SBATCH --error=logs/c7ar-regsite-%j.err
set -euo pipefail
cd "$HOME/stage42c7m"
module load python/gpu/3.11.5
PKG="$HOME/stage42ar_code"
FORECAST="$HOME/stage42c7ab/runs/9169608/input_bundle/forecast_rows.csv"
OUT="$HOME/stage42c7m/runs/9110885/regulondb_direct_site_feature_ablation"
python3 "$PKG/stage42ar_ltee_regdb_site_ablation.py" \
  --forecast-rows "$FORECAST" \
  --site-hits "$PKG/variant_regulatory_site_hits.csv" \
  --output "$OUT"
