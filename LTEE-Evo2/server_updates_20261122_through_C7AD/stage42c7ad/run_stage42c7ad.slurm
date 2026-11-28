#!/bin/bash
#SBATCH --job-name=c7ad-nt500
#SBATCH --account=r00998
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$HOME/stage42c7ad"
module purge
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"
export PYTHONPATH="$HOME/envs/nt500m_transformers${PYTHONPATH:+:$PYTHONPATH}"

INPUT_DIR="$HOME/stage42c7ab/runs/9169608/input_bundle"
RUN_DIR="$PWD/runs/${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR"

echo "HOST=$(hostname)"
nvidia-smi
python - <<'PY'
import torch
import transformers
print("torch", torch.__version__, "CUDA", torch.cuda.is_available(), torch.version.cuda)
print("transformers", transformers.__version__)
assert torch.cuda.is_available()
PY

python -u stage42c7ad_nt500m_embed.py \
  --input-dir "$INPUT_DIR" \
  --output "$RUN_DIR/nt_embeddings" \
  --batch-sequences 8

python -u stage42c7ad_nt500m_lopo_eval.py \
  --input-dir "$INPUT_DIR" \
  --embeddings-dir "$RUN_DIR/nt_embeddings" \
  --output "$RUN_DIR/lopo_results"

echo "RESULTS=$RUN_DIR/lopo_results"
