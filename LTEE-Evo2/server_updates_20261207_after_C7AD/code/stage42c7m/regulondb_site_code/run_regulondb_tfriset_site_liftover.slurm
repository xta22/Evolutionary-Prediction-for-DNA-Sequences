#!/bin/bash
#SBATCH --job-name=regdb-site-lift
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/regdb-site-lift-%j.out
#SBATCH --error=logs/regdb-site-lift-%j.err

set -euo pipefail
cd "$HOME/stage42c7m"
mkdir -p logs
module load python/gpu/3.11.5

REGDB="$HOME/stage42c7m/regulondb_input/TF-RISet.tsv"
REL606_GBK="$HOME/stage42c7m/REL606.gbk"
# Matches the variant bundle used in the earlier LTEE RegulonDB coverage audit.
# Override VARIANT_INDEX at submission if you want a newer bundle.
if [[ -z "${VARIANT_INDEX:-}" ]]; then
  C7AB_INDEX="$HOME/stage42c7ab/runs/9169608/evo2_embeddings/embedded_variant_index.csv"
  C7M_INDEX="$HOME/stage42c7m/runs/9110885/input_bundle/variant_index.csv"
  if [[ -f "$C7AB_INDEX" ]]; then
    VARIANT_INDEX="$C7AB_INDEX"
  else
    VARIANT_INDEX="$C7M_INDEX"
  fi
fi
BLAST_BIN="$HOME/opt/ncbi-blast/bin"
OUT="$HOME/stage42c7m/runs/9110885/regulondb_tfriset_rel606_site_mapping"
mkdir -p "$OUT"

"$BLAST_BIN/blastn" -version
python3 "$HOME/stage42c7m/regulondb_site_code/regulondb_tfriset_site_liftover.py" \
  --tfriset "$REGDB" \
  --rel606-genbank "$REL606_GBK" \
  --variants "$VARIANT_INDEX" \
  --blast-bin "$BLAST_BIN" \
  --threads "$SLURM_CPUS_PER_TASK" \
  --evalue 1.0 \
  --max-hsps 20 \
  --output "$OUT"

echo "RESULTS=$OUT"
