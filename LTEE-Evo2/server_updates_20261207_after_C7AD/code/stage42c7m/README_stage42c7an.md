# C7AN: LTEE complex-annotation prediction ablation

Tests whether REL606/eggNOG annotations add predictive value to the current LTEE temporal models.

## Conditions

- `no_annotation`: zero annotation vector appended to existing coordinate/allele features.
- `true_annotation`: annotation terms joined to variant IDs and appended to model inputs.
- `shuffled_annotation`: same annotation vectors reassigned among variants with a fixed permutation.

Both the per-variant GRU and latent cross-variant attention GRU are retrained under each condition. Initialization and training order are matched across conditions. Each model selects its persistence blend using calibration populations only.

The annotation encoding tokenizes mutation consequence, overlapping feature, gene name/product, upstream status, and external eggNOG terms. Tokens are signed-hashed into 256 dimensions and L2-normalized; model input layers learn how to use that vector. This is a compact first-pass encoding, not a pretrained annotation-language model. If a history variant is absent from the original annotation table, the script annotates it from its position/alternate allele using the same REL606 GenBank and eggNOG function map before building the vectors.

## Inputs

```text
$HOME/stage42c7ae/temporal_forecast_rows.jsonl
$HOME/stage42c7m/runs/9110885/ltee_complex_annotations_eggnog/variant_index_complex_annotations.csv
```

The Python file imports `stage42c7al_ltee_crosssite_gru.py` from `$HOME/stage42c7m`. Keep that file in the same directory.

## Submit

Put `stage42c7an_ltee_annotation_ablation.py` and `run_stage42c7an_ltee_annotation_ablation.slurm` in `$HOME/stage42c7m`, then run:

```bash
cd "$HOME/stage42c7m"
sbatch run_stage42c7an_ltee_annotation_ablation.slurm
```

The job requests one GPU, 4 GB host memory, and 1 hour. Results are written to `runs/stage42c7an_JOBID/annotation_ablation/`.

## Outputs and interpretation

The main files are `report.json`, `overall_model_metrics.csv`, `paired_annotation_deltas.csv`, `outer_model_selections.csv`, and `heldout_predictions.csv`. Negative annotation-minus-control deltas favor true annotations. Population-cluster intervals are descriptive because there are only 12 populations and the LTEE confirmation outcomes have already been inspected.

This evaluates predictive association of static annotations. It does not estimate causal fitness effects. The population-held-out split permits the same variant's static annotation to appear in training rows from another population, matching the existing LTEE validation protocol.
