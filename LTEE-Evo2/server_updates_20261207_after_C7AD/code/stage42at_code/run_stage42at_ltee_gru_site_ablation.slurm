#!/bin/bash
#SBATCH --account=r00998
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=c7at-site-gru
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/c7at-site-gru-%j.out
#SBATCH --error=logs/c7at-site-gru-%j.err
set -euo pipefail
cd "$HOME/stage42c7m"
module load python/gpu/3.11.5
source "$HOME/envs/evo2/bin/activate"
PKG="$HOME/stage42at_code"
FORECAST="$HOME/stage42c7ab/runs/9169608/input_bundle/forecast_rows.csv"
OUT="$HOME/stage42c7m/runs/9110885/regulondb_site_gru_ablation"
python3 "$PKG/stage42at_ltee_gru_site_ablation.py" \
  --forecast-rows "$FORECAST" \
  --site-hits "$PKG/variant_regulatory_site_hits.csv" \
  --output "$OUT" --epochs 30 --batch-size 256
