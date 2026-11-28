#!/bin/bash
#SBATCH --job-name=stage42c7u
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%j.out
#SBATCH --error=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%j.err

set -euo pipefail
cd /N/u/xta1/BigRed200/stage42c7m
module purge
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

DELIVERY="$PWD/stage42c7u_delivery"
RUN_DIR="$PWD/runs/${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR"
python --version
python -c 'import numpy; print("NumPy", numpy.__version__)'

python -u "$DELIVERY/stage42c7u_objective_and_residual_evo2.py" \
  --input-dir "$PWD/runs/9110885/input_bundle" \
  --embeddings-dir "$PWD/runs/9110885/evo2_embeddings" \
  --output "$RUN_DIR/objective_residual_test"

echo "RESULTS=$RUN_DIR/objective_residual_test"
