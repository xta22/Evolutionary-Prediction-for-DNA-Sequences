#!/bin/bash
#SBATCH --job-name=c7ag-compare
#SBATCH --account=r00998
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=0-12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/N/u/xta1/BigRed200/stage42c7af/logs/%x-%j.out
#SBATCH --error=/N/u/xta1/BigRed200/stage42c7af/logs/%x-%j.err

set -euo pipefail
cd "$HOME/stage42c7af"
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

SIM_DIR="$HOME/stage42c7af/sim_data"
EMB_DIR="$HOME/stage42c7af/evo2_simulator_cache"
OUT="$HOME/stage42c7af/runs/${SLURM_JOB_ID}/evo2_gru_comparison"
mkdir -p "$OUT"
python -u stage42c7ag_train_compare.py \
  --sim-dir "$SIM_DIR" \
  --embedding-dir "$EMB_DIR" \
  --output "$OUT" \
  --train-seeds $(seq 1000 1014) \
  --calibration-seeds $(seq 1015 1019) \
  --test-seeds $(seq 1020 1029) \
  --epochs 50 \
  --linear-epochs 100 \
  --batch-size 16
