#!/bin/bash
#SBATCH --account=r00998
#SBATCH --job-name=regdb-net-ab
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:30:00
#SBATCH --output=logs/regdb-net-ab-%j.out
#SBATCH --error=logs/regdb-net-ab-%j.err

set -euo pipefail
cd "$HOME/stage42c7m"
mkdir -p logs
python3 regulondb_input/regulondb_tf_network_ablation.py \
  --root "$HOME/stage42c7m" \
  --run-id 9110885 \
  --alpha 0.1
