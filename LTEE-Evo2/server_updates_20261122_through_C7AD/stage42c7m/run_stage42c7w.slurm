#!/bin/bash
#SBATCH --job-name=c7w_annot
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%j.out
#SBATCH --error=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%j.err

set -euo pipefail
cd "$HOME/stage42c7m"

module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

PACKAGE="$HOME/stage42c7m/stage42c7w_unpack/stage42c7w_delivery"
INPUT="$HOME/stage42c7m/runs/9110885/input_bundle"
EMBEDDINGS="$HOME/stage42c7m/runs/9110885/evo2_embeddings"

python -u "$PACKAGE/stage42c7w_annotate_variants.py" \
  --variant-index "$INPUT/variant_index.csv" \
  --reference "$HOME/stage42c7m/REL606.gbk" \
  --output "$HOME/stage42c7m/variant_annotations.csv"

python -u "$PACKAGE/stage42c7w_annotation_lopo.py" \
  --input-dir "$INPUT" \
  --embeddings-dir "$EMBEDDINGS" \
  --annotations "$HOME/stage42c7m/variant_annotations.csv" \
  --output "$HOME/stage42c7m/runs/9110885/annotation_ablation"

echo "RESULTS=$HOME/stage42c7m/runs/9110885/annotation_ablation"
