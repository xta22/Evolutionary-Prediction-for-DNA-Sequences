# LTEE Evo 2 projection-dimension experiments

## Scope

This directory archives exploratory LTEE analyses from Big Red job arrays:

- `9528038`: C7M and C7X projection pilot.
- `9528102`: expanded dimensions and a second projection seed.
- `9528289`: C7T matched-regularization diagnostic.

The `results/` directories contain the original job output files. The
`scripts/` directory contains server-side evaluation and Slurm scripts copied
at the time of archiving. The `logs/` directory contains Slurm logs found on
the server. The original 4,096-dimensional embedding matrices and forecast
input bundles are not included in this archive.

## Experimental design

The analyses reused frozen Evo 2 7B alternate-minus-reference embeddings from
layer `blocks.28.mlp.l3`. Each embedding had 4,096 dimensions and was obtained
by mean pooling over a 2,048-bp local sequence window.

- **C7M** used a focal variant on the REL606 reference background.
- **C7X** used focal-variant representations on sampled cutoff-clone SNP
  backgrounds and averaged the relevant clone-context features for each
  forecast record.

The projected embedding was combined with cutoff frequency and historical
trend in a Ridge prediction head. The experiments used fixed Gaussian random
projections of dimensions 16, 64, 256, and 512 and projection seeds
20261118 and 20261119. Ridge penalty and persistence-blend weight were
selected on calibration data by log loss. The outer evaluation held out one
population at a time. Population is the biological resampling unit; the two
projection seeds are not independent population replicates.

## Projection-dimension results

The table shows mean frequency MAE across held-out populations. Lower is
better. Each cell reports seed 20261118 / seed 20261119.

| Background | 16 | 64 | 256 | 512 |
|---|---:|---:|---:|---:|
| REL606 | 0.2119 / 0.2149 | 0.2170 / 0.2151 | 0.2317 / 0.2324 | 0.2323 / 0.2329 |
| Cutoff-clone context | 0.2119 / 0.2149 | 0.2171 / 0.2150 | 0.2317 / 0.2313 | 0.2323 / 0.2329 |

For reference, history-only MAE was 0.1520 and persistence MAE was 0.1399.
Within this projection-and-head pipeline, increasing projected width did not
improve the mean MAE over the history-only model. Two seeds are insufficient
to characterize all random projections. Different widths use different
random matrices and can lead to different calibrated model settings.

## Matched-regularization diagnostic

C7T compared:

1. History-only OLS.
2. History-only Ridge with its own selected penalty.
3. History-only Ridge using the penalty selected for the joint model.
4. Joint history-plus-Evo 2 Ridge.

Each model calibrated its persistence-blend weight separately. For the
REL606 256-dimensional run with seed 20261118, mean MAE was:

| Model | MAE |
|---|---:|
| History OLS | 0.1520 |
| History Ridge: own penalty | 0.1837 |
| History Ridge: joint-selected penalty | 0.2297 |
| History + Evo 2 Ridge | 0.2317 |

The paired joint-minus-history-at-joint-penalty MAE difference was +0.00194
(95% population-bootstrap CI: -0.00326 to +0.00714). This comparison
indicates sensitivity to the regularization configuration. It does not
identify a unique cause of the performance difference: feature sets differ
and blend weights are calibrated separately. An interval containing zero does
not establish equivalence. Model selection used calibration log loss,
whereas this example reports MAE.

## Interpretation and limitations

The current results do not determine whether predictive information was
absent from the embeddings, lost during pooling or projection, or not
extracted effectively by the downstream head. Unprojected 4,096-dimensional
features and Evo 2 backbone fine-tuning were not evaluated in these runs.

The clone-background and REL606 results are numerically close, but equality
of rounded overall scores does not establish equivalence; a paired comparison
is needed. Previously inspected confirmation outcomes make these analyses
exploratory, rather than an untouched final blind evaluation.

Potential follow-ups include residual prediction heads, separate
regularization of history and sequence features, and additional random
projection seeds. Any further comparison should preserve population-level
pairing and document its calibration procedure.
