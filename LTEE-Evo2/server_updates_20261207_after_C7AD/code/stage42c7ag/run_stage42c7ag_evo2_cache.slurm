#!/bin/bash
#SBATCH --job-name=c7ag-evo2cache
#SBATCH --account=r00998
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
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
OUT="$HOME/stage42c7af/evo2_simulator_cache"
mkdir -p "$HOME/stage42c7af/logs"
python -u stage42c7ag_evo2_cache.py \
  --sim-dir "$SIM_DIR" \
  --output "$OUT" \
  --model evo2_7b \
  --layer blocks.28.mlp.l3 \
  --batch-size 4 \
  --projection-dim 16
