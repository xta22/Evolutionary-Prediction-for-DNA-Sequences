#!/bin/bash
#SBATCH --job-name=c7ai_ltee_egg
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%j.out
#SBATCH --error=/N/u/xta1/BigRed200/stage42c7m/logs/%x-%j.err

set -euo pipefail
cd /N/u/xta1/BigRed200/stage42c7m
module load python/gpu/3.11.5
source "$HOME/envs/evo2/bin/activate"

BASE="$HOME/stage42c7m/runs/9110885"
python -u stage42c7ai_code/stage42c7ai_complex_variant_annotation.py \
  --input "$BASE/input_bundle/variant_index.csv" \
  --reference "$HOME/stage42c7m/REL606.gbk" \
  --function-map "$BASE/functional_annotation/function_map.tsv" \
  --output-dir "$BASE/ltee_complex_annotations_eggnog"
