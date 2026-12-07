#!/bin/bash
#SBATCH --job-name=c7am-simgru
#SBATCH --account=r00998
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --output=logs/c7am-simgru-%j.out
#SBATCH --error=logs/c7am-simgru-%j.err

set -euo pipefail
cd "$HOME/stage42c7ah"
mkdir -p logs

module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

INPUT_DIR="$HOME/stage42c7ah/expanded_30seed/public"
OUT="$HOME/stage42c7ah/runs/${SLURM_JOB_ID}/latent_cross_variant_gru"
mkdir -p "$OUT"

python -c 'import torch; print("torch",torch.__version__,"CUDA",torch.cuda.is_available()); assert torch.cuda.is_available()'
python -u stage42c7am_simulator_latent_gru.py \
  --input-dir "$INPUT_DIR" \
  --output "$OUT" \
  --train-seeds $(seq 1000 1017) \
  --calibration-seeds $(seq 1018 1023) \
  --test-seeds $(seq 1024 1029) \
  --scenarios neutral context_mutation tag_selection epistasis \
  --epochs 40 \
  --batch-size 4 \
  --hidden 32 \
  --latents 32 \
  --bootstrap-replicates 2000

echo "RESULTS=$OUT"
