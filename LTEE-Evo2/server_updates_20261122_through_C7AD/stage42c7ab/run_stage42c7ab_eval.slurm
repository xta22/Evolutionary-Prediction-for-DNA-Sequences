#!/bin/bash
#SBATCH --job-name=c7ab-eval
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$HOME/stage42c7ab"
module purge
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

FAILED_RUN="$PWD/runs/9169608"
python -u stage42c7ab_variable_horizon_lopo.py \
  --input-dir "$FAILED_RUN/input_bundle" \
  --embeddings-dir "$FAILED_RUN/evo2_embeddings" \
  --output "$FAILED_RUN/results_fix1"

echo "RESULTS=$FAILED_RUN/results_fix1"
