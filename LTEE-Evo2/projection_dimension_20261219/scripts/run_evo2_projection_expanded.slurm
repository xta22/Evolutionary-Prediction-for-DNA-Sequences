#!/bin/bash
#SBATCH --job-name=evo2-proj-expand
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --array=0-11%2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%A_%a.out
#SBATCH --error=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%A_%a.err

set -euo pipefail

module load python/gpu/3.11.5
source "$HOME/envs/evo2/bin/activate"

export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

BASE="$HOME/stage42c7m"

TASK="$SLURM_ARRAY_TASK_ID"

if [ "$TASK" -lt 6 ]; then
  EXPERIMENT="C7M"
  RUN_DIR="$BASE/runs/9110885"
  SCRIPT="$BASE/stage42c7m_evo2_lopo_eval.py"
  CONFIG="$TASK"
else
  EXPERIMENT="C7X"
  RUN_DIR="$BASE/runs/stage42c7x_9144721"
  SCRIPT="$BASE/stage42c7x_lopo_eval.py"
  CONFIG=$((TASK - 6))
fi

case "$CONFIG" in
  0) DIM=256; SEED=20261118 ;;
  1) DIM=512; SEED=20261118 ;;
  2) DIM=16;  SEED=20261119 ;;
  3) DIM=64;  SEED=20261119 ;;
  4) DIM=256; SEED=20261119 ;;
  5) DIM=512; SEED=20261119 ;;
  *) echo "Invalid configuration: $CONFIG" >&2; exit 1 ;;
esac

OUT="$BASE/runs/projection_expanded_${SLURM_ARRAY_JOB_ID}/${EXPERIMENT}_dim${DIM}_seed${SEED}"

echo "Host: $(hostname)"
echo "Experiment: $EXPERIMENT"
echo "Projection dimension: $DIM"
echo "Projection seed: $SEED"
echo "Input: $RUN_DIR"
echo "Output: $OUT"
echo "Python: $(command -v python)"

python -u "$SCRIPT" \
  --input-dir "$RUN_DIR/input_bundle" \
  --embeddings-dir "$RUN_DIR/evo2_embeddings" \
  --output "$OUT" \
  --projection-dim "$DIM" \
  --projection-seed "$SEED"

echo "Completed: $OUT"
