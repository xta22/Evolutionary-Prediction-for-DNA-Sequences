#!/bin/bash
#SBATCH --job-name=c7af-pair
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%j.out
#SBATCH --error=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%j.err

set -euo pipefail
cd /N/u/xta1/BigRed200/stage42c7m

module purge
module load python/gpu/3.11.5
source "$HOME/envs/evo2/bin/activate"
python -c 'import numpy; print("NumPy", numpy.__version__)'

RUN_DIR="$PWD/runs/stage42c7af_${SLURM_JOB_ID}"

python -u stage42c7af_temporal_pair_lopo.py \
  --input-dir "$HOME/stage42c7m/runs/stage42c7x_9144721/input_bundle" \
  --embeddings-dir "$HOME/stage42c7m/runs/stage42c7x_9144721/evo2_embeddings" \
  --genotypes "$HOME/stage42c7m/temporal_clone_variant_genotypes.csv" \
  --output "$RUN_DIR/temporal_pair_lopo"

echo "RESULTS=$RUN_DIR/temporal_pair_lopo"
