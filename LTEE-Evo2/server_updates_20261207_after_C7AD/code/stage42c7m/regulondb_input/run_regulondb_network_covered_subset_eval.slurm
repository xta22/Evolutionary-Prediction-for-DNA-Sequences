#!/bin/bash
#SBATCH --account=r00998
#SBATCH --job-name=regdb-net-sub
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=logs/regdb-net-sub-%j.out
#SBATCH --error=logs/regdb-net-sub-%j.err

set -euo pipefail
cd "$HOME/stage42c7m"
mkdir -p logs
python3 regulondb_input/regulondb_network_covered_subset_eval.py \
  --root "$HOME/stage42c7m" \
  --run-id 9110885 \
  --alpha 0.1
