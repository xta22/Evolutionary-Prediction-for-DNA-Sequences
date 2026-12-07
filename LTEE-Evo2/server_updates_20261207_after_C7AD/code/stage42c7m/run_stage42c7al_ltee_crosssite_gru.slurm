#!/bin/bash
#SBATCH --job-name=c7al-crossgru
#SBATCH --account=r00998
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=logs/c7al-crossgru-%j.out
#SBATCH --error=logs/c7al-crossgru-%j.err

set -euo pipefail
cd "$HOME/stage42c7m"
mkdir -p logs

module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

HIST="$HOME/stage42c7ae/temporal_forecast_rows.jsonl"
OUT="$HOME/stage42c7m/runs/stage42c7al_${SLURM_JOB_ID}"
mkdir -p "$OUT"

python -u stage42c7al_ltee_crosssite_gru.py \
  --histories "$HIST" \
  --output "$OUT" \
  --epochs 30 \
  --batch-size 1 \
  --hidden 32 \
  --latents 32

echo "RESULTS=$OUT"
