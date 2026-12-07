#!/bin/bash
#SBATCH --account=r00998
#SBATCH --job-name=regdb-tfgene
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=logs/regdb-tfgene-%j.out
#SBATCH --error=logs/regdb-tfgene-%j.err

set -euo pipefail
cd "$HOME/stage42c7m"
mkdir -p logs
python3 regulondb_input/regulondb_tf_gene_coverage.py \
  --root "$HOME/stage42c7m" \
  --run-id 9110885
