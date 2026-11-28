#!/bin/bash
#SBATCH --job-name=c7z_heads
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%j.out
#SBATCH --error=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%j.err

set -euo pipefail
cd "$HOME/stage42c7m"
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

RUN_DIR="$PWD/runs/stage42c7x_9144721"
SCRIPT="$HOME/stage42c7m/stage42c7z_prediction_head_benchmark.py"
OUT="$PWD/runs/stage42c7z_${SLURM_JOB_ID}"

python -u "$SCRIPT" \
  --input-dir "$RUN_DIR/input_bundle" \
  --embeddings-dir "$RUN_DIR/evo2_embeddings" \
  --output "$OUT"

echo "RESULTS=$OUT"
