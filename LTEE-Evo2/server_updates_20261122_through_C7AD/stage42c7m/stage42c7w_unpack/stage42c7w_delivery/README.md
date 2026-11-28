# Stage 4.2C.7W — REL606 annotation feature ablation

This experiment asks whether low-dimensional mutation annotations add predictive value to the existing LTEE history and frozen Evo2 pipeline. Evo2 weights and embeddings are unchanged. The evaluator keeps the existing nested leave-one-population-out design and scores the same 24 confirmation folds.

## 1. Create the annotation table in WSL

Unpack the C7M transfer bundle if needed and use its `variant_index.csv`. The reference must be the same REL606 GenBank used to prepare the C7M windows.

```bash
cd "$HOME/evolution-repo-wsl"
V3="LTEE-WSL-Research-Snapshot/ltee_v3"
ZIP="/mnt/c/Users/xiaoyuetang.DESKTOP-09PBS3S/Downloads/stage42c7w_annotation_ablation.zip"
mkdir -p "$V3/_stage42c7w_unpack"
unzip -o "$ZIP" -d "$V3/_stage42c7w_unpack"

# Point these to the existing C7M variant index and REL606 GenBank.
VARIANT_INDEX="$HOME/LTEE-Ecoli/LTEE_prospective/v3c_stage42c7m_evo2_windows/variant_index.csv"
REFERENCE="$HOME/LTEE-Ecoli/reference/REL606.gbk"
ANNOTATIONS="$HOME/LTEE-Ecoli/LTEE_prospective/v3c_stage42c7m_evo2_windows/variant_annotations.csv"

python -m pip install biopython
python -u "$V3/_stage42c7w_unpack/stage42c7w_delivery/stage42c7w_annotate_variants.py" \
  --variant-index "$VARIANT_INDEX" \
  --reference "$REFERENCE" \
  --output "$ANNOTATIONS"
```

If your C7M folder has a different suffix, change only `VARIANT_INDEX` and `ANNOTATIONS` to that folder. The annotation file contains consequence indicators and gene IDs; gene indicators are selected from each outer training split only by the evaluator.

## 2. Copy the scripts and annotation CSV to Big Red

From WSL, set `REMOTE` to the directory where the C7M run is stored:

```bash
SERVER="xta1@bigred200.uits.iu.edu"
REMOTE="/N/u/xta1/BigRed200/stage42c7m"
scp "$V3/_stage42c7w_unpack/stage42c7w_delivery/stage42c7w_annotation_lopo.py" \
    "$ANNOTATIONS" "$SERVER:$REMOTE/"
```

Copy `stage42c7w_annotate_variants.py` only if you also want to regenerate the annotation table on Big Red. The evaluation script needs only NumPy and the existing C7M run files.

## 3. Run on Big Red

Run from an allocated node where the Evo2 environment has been activated. It reuses the C7M embeddings and creates a new output folder:

```bash
cd "$HOME/stage42c7m"
module load python/gpu/3.11.5
module load cudatoolkit/12.8
source "$HOME/envs/evo2/bin/activate"

python -u stage42c7w_annotation_lopo.py \
  --input-dir runs/9110885/input_bundle \
  --embeddings-dir runs/9110885/evo2_embeddings \
  --annotations variant_annotations.csv \
  --output runs/9110885/annotation_ablation
```

Use a fresh output path if that directory already exists.

## Models compared

- `history_only`: current frequency plus past frequency trend.
- `history_plus_evo2`: the C7M feature set and frozen Evo2 embeddings.
- `history_plus_annotation`: history plus coding/consequence indicators and up to 32 gene indicators selected using training rows only.
- `history_plus_evo2_annotation`: both Evo2 and annotations.

Ridge penalty and persistence blend are selected on calibration rows only. Population-macro target-clone log loss is the selection criterion. MAE, Brier score, and log loss are reported. Negative deltas in `paired_deltas.csv` favor the left model. Confidence intervals resample the 12 populations as clusters.

## Limits

This is exploratory development evidence: the LTEE confirmation outcomes have already been examined. Annotation is computed from the focal SNP and REL606 GenBank; it does not include clone-specific local sequence backgrounds. Direction 3 (clone-background sequence contexts) requires the cutoff-clone GD files and is a separate Evo2 embedding run.
