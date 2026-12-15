#!/bin/bash
#SBATCH --account=r00998
#SBATCH --job-name=c7ak-regdbsim
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:30:00
#SBATCH --output=logs/c7ak-regdbsim-%j.out
#SBATCH --error=logs/c7ak-regdbsim-%j.err

set -euo pipefail
cd "$HOME/stage42c7ah"
mkdir -p logs

module load python/gpu/3.11.5
source "$HOME/envs/evo2/bin/activate"

python "$HOME/stage42c7ah/stage42c7ak_simulator_regulondb_network_test.py" \
  --input-dir "$HOME/stage42c7ah/expanded_30seed/public" \
  --edges "$HOME/stage42c7m/runs/9110885/regulondb_tf_gene_coverage/tf_gene_edges_rel606.csv" \
  --output "$HOME/stage42c7ah/runs/regulondb_network_test" \
  --train-seeds $(seq 1000 1017) \
  --calibration-seeds $(seq 1018 1023) \
  --test-seeds $(seq 1024 1029) \
  --scenarios neutral context_mutation tag_selection epistasis \
  --alpha 0.1
