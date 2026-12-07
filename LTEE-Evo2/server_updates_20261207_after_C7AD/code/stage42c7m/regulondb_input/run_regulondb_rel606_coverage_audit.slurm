#!/bin/bash
#SBATCH --job-name=regdb_cov
#SBATCH --partition=general
#SBATCH --time=00:15:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/regdb_cov-%j.out
#SBATCH --error=logs/regdb_cov-%j.err
#SBATCH --account=r00998
set -euo pipefail
cd "$HOME/stage42c7m"
mkdir -p logs
module load python/gpu/3.11.5

python3 "$HOME/stage42c7m/regulondb_input/regulondb_rel606_coverage_audit.py" \
  --regulator-gene "$HOME/stage42c7m/regulondb_input/NetworkRegulatorGene.tsv" \
  --tf-riset "$HOME/stage42c7m/regulondb_input/TF-RISet.tsv" \
  --annotations "$HOME/stage42c7m/runs/9110885/ltee_complex_annotations_eggnog/variant_index_complex_annotations.csv" \
  --forecast-rows "$HOME/stage42c7m/runs/9110885/input_bundle/forecast_rows.csv" \
  --output "$HOME/stage42c7m/runs/9110885/regulondb_rel606_coverage_audit"
