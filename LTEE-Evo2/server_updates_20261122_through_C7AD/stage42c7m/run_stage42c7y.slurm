#!/bin/bash
#SBATCH --job-name=c7y_diag
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%j.out
#SBATCH --error=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%j.err

set -euo pipefail
cd "$HOME/stage42c7m"
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

SCRIPT="$HOME/stage42c7m/stage42c7y_context_embedding_prediction_diagnostic.py"
BASE="$HOME/stage42c7m/runs/9110885"
CONTEXT="$HOME/stage42c7m/runs/stage42c7x_9144721"
OUT="$HOME/stage42c7m/runs/stage42c7y_${SLURM_JOB_ID}"

python -u "$SCRIPT" \
  --c7m-input "$BASE/input_bundle" \
  --c7m-embeddings "$BASE/evo2_embeddings" \
  --c7x-input "$CONTEXT/input_bundle" \
  --c7x-embeddings "$CONTEXT/evo2_embeddings" \
  --output "$OUT"

echo "RESULTS=$OUT"
