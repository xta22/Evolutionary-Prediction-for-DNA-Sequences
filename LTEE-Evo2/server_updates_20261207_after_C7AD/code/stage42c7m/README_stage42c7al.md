# C7AL: LTEE cross-variant attention-GRU test

This experiment compares persistence, a shared per-variant temporal GRU, and a cross-variant attention + temporal GRU on the same LTEE forecast rows.

## Model difference

- `persistence`: predict the cutoff frequency.
- `per_variant_gru`: each variant's own sampled-frequency history is processed by a shared GRU. Variants do not exchange information.
- `cross_variant_latent_attention_gru`: at every historical snapshot, variant tokens exchange information through 32 learned latent tokens, then a temporal GRU forecasts each variant. The latent bottleneck avoids the quadratic memory cost of full attention over thousands of variants.

Both learned models use the same temporal inputs: sampled frequency, clone sample count, generation, generation gap, and a history-observed indicator. Static inputs are normalized genome coordinate and focal allele identity. There are no Evo2, gene-function, RegulonDB, or pairwise clone-co-occurrence features.

## Validation

For each held-out population, train on `TRAIN_CANDIDATE` snapshots from the other populations, choose the persistence blend using those populations' `CALIBRATION_CANDIDATE` snapshots, and score only the held-out population's `CONFIRMATION_CANDIDATE` snapshots. All three methods use the same held-out rows. Metrics are averaged within snapshot and then population; uncertainty resamples populations.

## Inputs and outputs

Input history file:

```text
$HOME/stage42c7ae/temporal_forecast_rows.jsonl
```

Outputs are written under:

```text
$HOME/stage42c7m/runs/stage42c7al_JOBID/
```

The output includes `report.json`, held-out predictions, model selections, overall metrics, paired population deltas, and checkpoints.

## Submit on Big Red

Copy the Python file and Slurm file into `$HOME/stage42c7m`, then run:

```bash
cd "$HOME/stage42c7m"
sbatch run_stage42c7al_ltee_crosssite_gru.slurm
```

The Slurm file requests one GPU, 8 GB host memory, and 12 hours; it includes the required `--account=r00998` directive.

## Interpretation note

This is a scalable latent-attention version of cross-variant attention, not the full all-pairs Transformer used on small simulator folds. Improvement over per-variant GRU would support cross-variant predictive signal; it would not establish causal regulation. This is exploratory evidence because LTEE confirmation outcomes have already been inspected.
