#!/bin/bash
#SBATCH --job-name=c7af-joint
#SBATCH --account=r00998
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/c7af-%j.out
#SBATCH --error=logs/c7af-%j.err

set -euo pipefail
cd "$HOME/stage42c7af"
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

SIM="$HOME/stage42c7af/sim_data"
OUT="$HOME/stage42c7af/runs/${SLURM_JOB_ID}"
mkdir -p "$OUT"

python -u stage42c7af_train_joint.py \
  --sim-dir "$SIM" \
  --output "$OUT" \
  --train-seeds 1000 1001 1002 1003 1004 1005 1006 1007 1008 1009 1010 1011 1012 1013 1014 \
  --calibration-seeds 1015 1016 1017 1018 1019 \
  --test-seeds 1020 1021 1022 1023 1024 1025 1026 1027 1028 1029 \
  --epochs 40 \
  --batch-size 8

echo "RESULTS=$OUT"
