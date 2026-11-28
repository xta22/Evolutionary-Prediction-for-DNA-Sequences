#!/bin/bash
#SBATCH --job-name=c7ab-varh
#SBATCH --account=r00998
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$HOME/stage42c7ab"
module purge
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

echo "HOST=$(hostname)"
nvidia-smi
python -c 'import torch; from evo2 import Evo2; print("torch",torch.__version__,"CUDA",torch.cuda.is_available(),"Evo2 import OK"); assert torch.cuda.is_available()'

RUN_DIR="$PWD/runs/${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR"
unzip -o variable_horizon_transfer.zip -d "$RUN_DIR/input_bundle"

python -u stage42c7m_evo2_embed.py \
  --input-dir "$RUN_DIR/input_bundle" \
  --output "$RUN_DIR/evo2_embeddings" \
  --model evo2_7b \
  --layer blocks.28.mlp.l3

python -u stage42c7ab_variable_horizon_lopo.py \
  --input-dir "$RUN_DIR/input_bundle" \
  --embeddings-dir "$RUN_DIR/evo2_embeddings" \
  --output "$RUN_DIR/results"

echo "RESULTS=$RUN_DIR/results"
