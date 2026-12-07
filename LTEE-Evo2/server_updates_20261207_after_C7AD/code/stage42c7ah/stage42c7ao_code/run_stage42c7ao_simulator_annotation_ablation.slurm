#!/bin/bash
#SBATCH --job-name=c7ao-sim-annot
#SBATCH --account=r00998
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --output=logs/c7ao-sim-annot-%j.out
#SBATCH --error=logs/c7ao-sim-annot-%j.err

set -euo pipefail
cd "$HOME/stage42c7ah"
mkdir -p logs

module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

INPUT_DIR="$HOME/stage42c7ah/expanded_30seed/public"
ANNOTATION_DIR="$HOME/stage42c7ah/expanded_30seed/complex_annotations_eggnog"
OUT="$HOME/stage42c7ah/runs/${SLURM_JOB_ID}/simulator_annotation_ablation"
mkdir -p "$OUT"

echo "HOST=$(hostname)"
python -c 'import torch; print("torch",torch.__version__,"CUDA",torch.cuda.is_available()); assert torch.cuda.is_available()'

python -u stage42c7ao_code/stage42c7ao_simulator_annotation_ablation.py \
  --input-dir "$INPUT_DIR" \
  --annotation-dir "$ANNOTATION_DIR" \
  --output "$OUT" \
  --train-seeds $(seq 1000 1017) \
  --calibration-seeds $(seq 1018 1023) \
  --test-seeds $(seq 1024 1029) \
  --scenarios neutral context_mutation tag_selection epistasis \
  --epochs 40 \
  --batch-size 4 \
  --hidden 32 \
  --latents 32 \
  --annotation-dim 12 \
  --bootstrap-replicates 2000

echo "RESULTS=$OUT"
