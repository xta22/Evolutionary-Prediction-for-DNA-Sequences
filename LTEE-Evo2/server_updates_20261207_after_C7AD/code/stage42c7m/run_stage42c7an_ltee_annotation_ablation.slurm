#!/bin/bash
#SBATCH --job-name=c7an-ltee-annot
#SBATCH --account=r00998
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --output=logs/c7an-ltee-annot-%j.out
#SBATCH --error=logs/c7an-ltee-annot-%j.err

set -euo pipefail
cd "$HOME/stage42c7m"
mkdir -p logs

module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

HIST="$HOME/stage42c7ae/temporal_forecast_rows.jsonl"
ANNOT="$HOME/stage42c7m/runs/9110885/ltee_complex_annotations_eggnog/variant_index_complex_annotations.csv"
ANNOTATOR="$HOME/stage42c7m/stage42c7ai_code/stage42c7ai_complex_variant_annotation.py"
REFERENCE="$HOME/stage42c7m/REL606.gbk"
FUNCTION_MAP="$HOME/stage42c7m/runs/9110885/functional_annotation/function_map.tsv"
OUT="$HOME/stage42c7m/runs/stage42c7an_${SLURM_JOB_ID}/annotation_ablation"
mkdir -p "$OUT"

python -c 'import torch; print("torch",torch.__version__,"CUDA",torch.cuda.is_available()); assert torch.cuda.is_available()'
python -u stage42c7an_ltee_annotation_ablation.py \
  --histories "$HIST" \
  --annotations "$ANNOT" \
  --annotation-script "$ANNOTATOR" \
  --reference "$REFERENCE" \
  --function-map "$FUNCTION_MAP" \
  --output "$OUT" \
  --hash-dim 256 \
  --epochs 30 \
  --batch-size 1 \
  --hidden 32 \
  --latents 32 \
  --bootstrap-replicates 2000

echo "RESULTS=$OUT"
