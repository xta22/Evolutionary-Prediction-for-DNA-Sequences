#!/bin/bash
#SBATCH --job-name=c7aj-annot
#SBATCH --account=r00998
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=0-12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/N/u/xta1/BigRed200/stage42c7ah/logs/%x-%j.out
#SBATCH --error=/N/u/xta1/BigRed200/stage42c7ah/logs/%x-%j.err

set -euo pipefail
cd "$HOME/stage42c7ah"
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

INPUT_DIR="$HOME/stage42c7ah/expanded_30seed/public"
ANNOTATION_DIR="$HOME/stage42c7ah/expanded_30seed/complex_annotations_eggnog"
OUT="$HOME/stage42c7ah/runs/${SLURM_JOB_ID}/annotation_gru_ablation"
mkdir -p "$OUT"

echo "HOST=$(hostname)"
nvidia-smi
python -c 'import torch; print("torch",torch.__version__,"CUDA",torch.cuda.is_available()); assert torch.cuda.is_available()'

python -u stage42c7aj_code/stage42c7aj_annotation_gru_ablation.py \
  --input-dir "$INPUT_DIR" \
  --annotation-dir "$ANNOTATION_DIR" \
  --output "$OUT" \
  --train-seeds $(seq 1000 1017) \
  --calibration-seeds $(seq 1018 1023) \
  --test-seeds $(seq 1024 1029) \
  --scenarios neutral context_mutation tag_selection epistasis \
  --epochs 40 \
  --batch-size 4 \
  --bootstrap-replicates 2000

echo "RESULTS=$OUT"
