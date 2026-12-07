#!/bin/bash
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --job-name=c7ap-candburden
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=logs/c7ap-candburden-%j.out
#SBATCH --error=logs/c7ap-candburden-%j.err
set -euo pipefail
cd "$HOME/stage42c7m"
mkdir -p logs
module load python/gpu/3.11.5
PKG="$HOME/stage42c7ap_code"
FORECAST="$HOME/stage42c7ab/runs/9169608/input_bundle/forecast_rows.csv"
OUT="$HOME/stage42c7m/runs/9110885/regulatory_11_candidate_burden_screen"
python3 "$PKG/stage42ap_candidate_burden.py" \
  --forecast-rows "$FORECAST" \
  --candidates "$PKG/rel606_regulatory_11_candidate_review.csv" \
  --output "$OUT"
