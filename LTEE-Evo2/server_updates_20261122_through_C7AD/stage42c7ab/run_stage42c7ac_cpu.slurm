#!/bin/bash
#SBATCH --job-name=c7ac-horizon
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$HOME/stage42c7ab"
module purge
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

BASE="$PWD/runs/9169608"
python -u stage42c7ac_history_horizon_ablation.py \
  --input-dir "$BASE/input_bundle" \
  --output "$BASE/history_horizon_ablation"

echo "RESULTS=$BASE/history_horizon_ablation"
