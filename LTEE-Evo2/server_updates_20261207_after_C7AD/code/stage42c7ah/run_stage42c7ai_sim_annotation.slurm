#!/bin/bash
#SBATCH --job-name=c7ai_sim_ann
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/N/u/xta1/BigRed200/stage42c7ah/logs/%x-%j.out
#SBATCH --error=/N/u/xta1/BigRed200/stage42c7ah/logs/%x-%j.err

set -euo pipefail
cd /N/u/xta1/BigRed200/stage42c7ah

module load python/gpu/3.11.5
source "$HOME/envs/evo2/bin/activate"

python -u "$HOME/stage42c7m/stage42c7ai_code/stage42c7ai_complex_variant_annotation.py" \
  --input "$HOME/stage42c7ah/expanded_30seed/public" \
  --reference "$HOME/stage42c7m/REL606.gbk" \
  --function-map "$HOME/stage42c7m/runs/9110885/functional_annotation/function_map.tsv" \
  --output-dir "$HOME/stage42c7ah/expanded_30seed/complex_annotations_eggnog"
