#!/bin/bash
#SBATCH --job-name=c7t-proj
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --array=0-7%2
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
RUN_DIR="$BASE/runs/9110885"

SCRIPT="$BASE/stage42c7t_matched_regularization.py"

if [ ! -f "$SCRIPT" ]; then
  SCRIPT="$(find "$BASE" -maxdepth 5 -type f \
    -name 'stage42c7t_matched_regularization.py' \
    -print -quit)"
fi

if [ -z "$SCRIPT" ] || [ ! -f "$SCRIPT" ]; then
  echo "C7T script not found under $BASE" >&2
  exit 1
fi

BASE_SCRIPT="$BASE/stage42c7m_evo2_lopo_eval.py"

if [ ! -f "$BASE_SCRIPT" ]; then
  echo "Required base script not found: $BASE_SCRIPT" >&2
  exit 1
fi

# C7T imports the C7M evaluation module.
export PYTHONPATH="$BASE${PYTHONPATH:+:$PYTHONPATH}"

case "$SLURM_ARRAY_TASK_ID" in
  0) DIM=16;  SEED=20261118 ;;
  1) DIM=64;  SEED=20261118 ;;
  2) DIM=256; SEED=20261118 ;;
  3) DIM=512; SEED=20261118 ;;
  4) DIM=16;  SEED=20261119 ;;
  5) DIM=64;  SEED=20261119 ;;
  6) DIM=256; SEED=20261119 ;;
  7) DIM=512; SEED=20261119 ;;
  *) echo "Invalid array task ID" >&2; exit 1 ;;
esac

OUT="$BASE/runs/c7t_projection_${SLURM_ARRAY_JOB_ID}/dim${DIM}_seed${SEED}"

echo "Host: $(hostname)"
echo "Script: $SCRIPT"
echo "Base module: $BASE_SCRIPT"
echo "Dimension: $DIM"
echo "Seed: $SEED"
echo "Output: $OUT"

sha256sum "$SCRIPT" "$BASE_SCRIPT"

python -u "$SCRIPT" \
  --input-dir "$RUN_DIR/input_bundle" \
  --embeddings-dir "$RUN_DIR/evo2_embeddings" \
  --output "$OUT" \
  --projection-dim "$DIM" \
  --projection-seed "$SEED"

echo "Completed: $OUT"
