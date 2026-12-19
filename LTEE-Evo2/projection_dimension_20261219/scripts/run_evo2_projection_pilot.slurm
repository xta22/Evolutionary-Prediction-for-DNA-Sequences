#!/bin/bash
#SBATCH --job-name=evo2-proj-pilot
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --array=0-3%2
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
SEED=20261118

case "$SLURM_ARRAY_TASK_ID" in
  0)
    EXPERIMENT="C7M"
    DIM=16
    RUN_DIR="$BASE/runs/9110885"
    SCRIPT="$BASE/stage42c7m_evo2_lopo_eval.py"
    ;;
  1)
    EXPERIMENT="C7M"
    DIM=64
    RUN_DIR="$BASE/runs/9110885"
    SCRIPT="$BASE/stage42c7m_evo2_lopo_eval.py"
    ;;
  2)
    EXPERIMENT="C7X"
    DIM=16
    RUN_DIR="$BASE/runs/stage42c7x_9144721"
    SCRIPT="$BASE/stage42c7x_lopo_eval.py"
    ;;
  3)
    EXPERIMENT="C7X"
    DIM=64
    RUN_DIR="$BASE/runs/stage42c7x_9144721"
    SCRIPT="$BASE/stage42c7x_lopo_eval.py"
    ;;
  *)
    echo "Invalid array task ID: $SLURM_ARRAY_TASK_ID" >&2
    exit 1
    ;;
esac

OUT="$BASE/runs/projection_pilot_${SLURM_ARRAY_JOB_ID}/${EXPERIMENT}_dim${DIM}_seed${SEED}"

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
