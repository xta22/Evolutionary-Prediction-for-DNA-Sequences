# C7AF LTEE temporal pair-dependency test

This experiment replaces the previous 16-dimensional random projection of a clone's co-carried SNPs with explicit, directed SNP-pair features.

For focal SNP `i` and partner SNP `j`, it computes at the previous and cutoff snapshots:

`D_ij = P(i and j in the same sampled clone) - P(i) P(j)`

The model receives cutoff `D_ij` and its change from previous to cutoff per 10,000 generations. The focal/partner pairs are selected by recurrence in the outer training populations only; calibration chooses the number of pairs, ridge alpha, and persistence blend. This tests predictive value beyond each SNP's marginal frequency. It does not establish causal epistasis.

Models: history only, history + frozen Evo2, history + explicit temporal pairs, history + Evo2 + pairs, and matched shuffled-pair controls. The shuffled control preserves each SNP's carrier count per snapshot while breaking which mutations share a clone. The same selected pair identities are used for real and shuffled models.

## WSL: prepare previous/cutoff clone genotypes

Download this code ZIP to Windows Downloads, then from WSL:

```bash
CODE="$HOME/LTEE-Ecoli/LTEE_prospective/stage42c7af_code"
INPUT="$HOME/LTEE-Ecoli/LTEE_prospective/v3c_stage42c7af_input"
GENO="$HOME/LTEE-Ecoli/LTEE_prospective/v3c_stage42c7af_temporal_pair_genotypes"

mkdir -p "$CODE" "$INPUT"
unzip -o /mnt/c/Users/xiaoyuetang.DESKTOP-09PBS3S/Downloads/stage42c7af_temporal_pair_test_code.zip -d "$CODE"
unzip -o "$HOME/LTEE-Ecoli/LTEE_prospective/v3c_stage42c7x_clone_contexts_run2_transfer.zip" -d "$INPUT"

python -u "$CODE/stage42c7af_prepare_temporal_pair_genotypes.py" \
  --input-dir "$INPUT" \
  --manifest "$HOME/LTEE-Ecoli/LTEE_prospective/manifests/observed_clone_manifest.csv" \
  --gd-dir "$HOME/LTEE-Ecoli/LTEE-clone-curated" \
  --output-dir "$GENO"
```

The script auto-detects common manifest column names. If it cannot infer them, pass `--manifest-population-column`, `--manifest-generation-column`, and `--manifest-clone-column` using the printed CSV headers. Review `report.json` and confirm all requested GD files were matched.

## Transfer to Big Red and submit

```bash
scp "$GENO/temporal_clone_variant_genotypes.csv" \
  "$CODE/stage42c7af_temporal_pair_lopo.py" \
  "$CODE/run_stage42c7af_temporal_pair.slurm" \
  xta1@bigred200.uits.iu.edu:~/stage42c7m/
```

On Big Red:

```bash
cd "$HOME/stage42c7m"
sbatch run_stage42c7af_temporal_pair.slurm
```

The evaluation reuses the existing C7X embeddings and requests no GPU. It writes `report.json`, `outer_model_selections.csv`, `outer_selected_pairs.csv`, `paired_population_deltas.csv`, `overall_model_metrics.csv`, `population_model_metrics.csv`, and `heldout_predictions.csv` under `runs/stage42c7af_JOBID/temporal_pair_lopo/`.
