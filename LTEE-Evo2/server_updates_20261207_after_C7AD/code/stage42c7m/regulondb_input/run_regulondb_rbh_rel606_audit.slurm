#!/bin/bash
#SBATCH --job-name=regdb_rbh
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --time=00:30:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/regdb_rbh-%j.out
#SBATCH --error=logs/regdb_rbh-%j.err

set -euo pipefail
cd "$HOME/stage42c7m"
mkdir -p logs
module load python/gpu/3.11.5

PROTEOME_DIR="$HOME/stage42c7m/regulondb_input/proteomes"
BLAST_BIN="$HOME/opt/ncbi-blast/bin"

python3 "$HOME/stage42c7m/regulondb_input/regulondb_rbh_rel606_audit.py" \
  --rel606-proteins "$PROTEOME_DIR/REL606_protein.faa.gz" \
  --k12-proteins "$PROTEOME_DIR/K12_MG1655_protein.faa.gz" \
  --rel606-gff "$PROTEOME_DIR/REL606_genomic.gff.gz" \
  --k12-gff "$PROTEOME_DIR/K12_MG1655_genomic.gff.gz" \
  --regulator-gene "$HOME/stage42c7m/regulondb_input/NetworkRegulatorGene.tsv" \
  --annotations "$HOME/stage42c7m/runs/9110885/ltee_complex_annotations_eggnog/variant_index_complex_annotations.csv" \
  --forecast-rows "$HOME/stage42c7m/runs/9110885/input_bundle/forecast_rows.csv" \
  --blast-bin "$BLAST_BIN" \
  --threads "$SLURM_CPUS_PER_TASK" \
  --output "$HOME/stage42c7m/runs/9110885/regulondb_rel606_rbh_audit"
