#!/bin/bash
#SBATCH --account=r00998
#SBATCH --job-name=regdb-net-cov
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=logs/regdb-net-cov-%j.out
#SBATCH --error=logs/regdb-net-cov-%j.err

set -euo pipefail
cd "$HOME/stage42c7m"
mkdir -p logs
python3 regulondb_input/regulondb_network_feature_coverage.py \
  --root "$HOME/stage42c7m" \
  --run-id 9110885
