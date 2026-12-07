# C7AG: Evo2 head and site-interaction GRU on the same simulator

This package compares the prior lightweight Evo2 approach and a new spatial-temporal GRU on the same C7AF simulator split.

## Models

- **Persistence:** predict each site's current A/C/G/T frequencies unchanged.
- **Per-site GRU:** the current temporal baseline; each site's sampled frequency history is processed independently by shared GRU weights.
- **Site-attention GRU:** at every historical snapshot, site representations exchange information through self-attention; a temporal GRU then processes each site's sequence and predicts its four-base frequency. Site identity is retained throughout. This avoids reducing the whole sampled population to one pooled genome vector.
- **History logistic:** lightweight multinomial logistic ridge using the current frequency and recent frequency change.
- **Evo2 + history logistic:** same lightweight head plus a frozen Evo2 representation of each possible single-base substitution in that simulation seed's founder genome. This adapts the old Evo2-plus-history idea to four-base simulator outputs.

All heads predict per-site marginal frequencies, not whole future haplotypes. The simulator has 96 synthetic bases and is out of distribution for Evo2, so Evo2 results only speak to these simulator settings.

## Files

- `stage42c7ag_evo2_cache.py`: GPU-only frozen Evo2 inference. It reads only generation-zero founder genomes, embeds the founder and all single-base substitutions, and writes a fixed 16-dimensional projection cache.
- `stage42c7ag_train_compare.py`: same-split model training, calibration, testing, metrics, and paired test-seed comparisons.
- `run_stage42c7ag_evo2_cache.slurm`: GPU embedding-cache job.
- `run_stage42c7ag_compare.slurm`: model-comparison job.

## Big Red 200 commands

Transfer and extract this code ZIP into `~/stage42c7af`. The simulator data should already be at `~/stage42c7af/sim_data`.

```bash
cd "$HOME/stage42c7af"
mkdir -p logs
sbatch run_stage42c7ag_evo2_cache.slurm
```

After the embedding job completes successfully, submit the comparison:

```bash
sbatch run_stage42c7ag_compare.slurm
```

To submit both jobs with a dependency, first submit the cache job and record its ID:

```bash
EMB_JOB=$(sbatch --parsable run_stage42c7ag_evo2_cache.slurm)
sbatch --dependency=afterok:"$EMB_JOB" run_stage42c7ag_compare.slurm
```

## Results

The comparison writes to `runs/JOBID/evo2_gru_comparison/`:

- `report.json`
- `heldout_fold_metrics.csv`
- `model_selections.csv`
- `summary_by_scenario.csv`
- `paired_deltas_by_scenario.csv`
- model checkpoints

The main comparisons are `site_attention_gru - per_site_gru`, `evo2_history_logistic - history_logistic`, and each model versus persistence. Negative deltas favor the left-hand model. Calibration uses seeds 1015–1019; test performance uses seeds 1020–1029.

## Evo2 cache details

For each founder and site, the cache stores `Evo2(mutant sequence) - Evo2(founder sequence)`, mean-pooled across the 96 token positions, then projected to 16 dimensions with a fixed random matrix. The founder allele receives a zero vector. The model's weights are frozen. No future target genomes or simulator outcome labels are used to build this cache.

The transfer bundle contains code only; it does not duplicate the simulator data or the large Evo2 cache.
