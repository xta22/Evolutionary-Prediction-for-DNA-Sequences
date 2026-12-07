#!/bin/bash
#SBATCH --job-name=c7ae-gru
#SBATCH --account=r00998
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/c7ae-%j.out
#SBATCH --error=logs/c7ae-%j.err

set -euo pipefail
cd "$HOME/stage42c7ae"
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

HIST="$HOME/stage42c7ae/temporal_forecast_rows.jsonl"
EMB="$HOME/stage42c7ad/runs/9202057/nt_embeddings"
OUT="$HOME/stage42c7ae/runs/${SLURM_JOB_ID}"

mkdir -p "$OUT"
python -u stage42c7ae_gru_lopo.py \
  --histories "$HIST" \
  --embeddings-dir "$EMB" \
  --output "$OUT" \
  --epochs 60

echo "RESULTS=$OUT"
