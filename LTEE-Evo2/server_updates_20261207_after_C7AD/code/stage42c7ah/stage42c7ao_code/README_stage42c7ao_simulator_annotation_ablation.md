# C7AO: complex annotations on the simulator with latent cross-variant GRU

This is the simulator counterpart to the LTEE annotation ablation. It compares:

- `no_annotation`: frequency history, time, coordinate, and ref/alt only;
- `complex_annotation`: the correct C7AI annotation bundle for each variant;
- `shuffled_complex_annotation`: complete annotation bundles permuted across variants within each scenario/seed/population run.

Each arm refits both the per-variant GRU and the C7AM latent cross-variant attention GRU. The split is the existing 30-seed split: train 1000–1017, calibration 1018–1023, and test 1024–1029. Calibration seeds choose the persistence blend; test seeds are only scored. Annotation token vocabularies are built from training seeds.

The annotation files must already exist under:

```text
$HOME/stage42c7ah/expanded_30seed/complex_annotations_eggnog/
```

The public simulator forecasts must be under:

```text
$HOME/stage42c7ah/expanded_30seed/public/
```

This is an information ablation, not a causal positive control: simulator selection is not defined from these biological annotations. Six test seeds remain a small number of independent units.

## Install and submit on Big Red

Copy this ZIP to `$HOME/stage42c7ah/`, then run:

```bash
cd "$HOME/stage42c7ah"
mkdir -p stage42c7ao_code logs
unzip -o stage42c7ao_simulator_annotation_ablation_code.zip -d stage42c7ao_code
sbatch stage42c7ao_code/run_stage42c7ao_simulator_annotation_ablation.slurm
```

The ZIP includes the new runner plus its C7AM model and C7AH benchmark dependencies. The Slurm job requests 4 GB RAM, one GPU, and 2 hours. The earlier C7AM run was much shorter, but this ablation fits six models per scenario (three annotation inputs × two architectures).

## Inspect results

After the job completes, replace `JOBID` with the `sbatch` number:

```bash
sacct -j JOBID --format=JobID,State,Elapsed,ExitCode,MaxRSS
OUT="$HOME/stage42c7ah/runs/JOBID/simulator_annotation_ablation"
cat "$OUT/report.json"
column -s, -t "$OUT/paired_annotation_deltas_by_scenario.csv"
column -s, -t "$OUT/summary_by_scenario.csv"
```

A negative paired delta favors the left-hand arm. Prioritize comparisons of true annotations against both no annotation and shuffled annotation, especially for `tag_selection` and `epistasis`; neutral and context-mutation scenarios are controls.
