# C7AH 30-seed functional-tag test on Big Red

This expands the current 5-seed pilot to 30 independent simulator seeds, then
runs the same tag ablation on Big Red. The split is seed-level, so no population
run from a test seed is used for fitting or calibration:

- Train: 1000–1017 (18 seeds)
- Calibration: 1018–1023 (6 seeds)
- Test: 1024–1029 (6 seeds)

The simulator settings match the pilot: REL606 reference and its tag file, 3
populations, 1,000 individuals, sample size 64, 500 generations, snapshots
every 25 generations, and mutation rate 0.0005. Reuse the exact same
`REL606.fasta` and `rel606_tags.tsv` inputs used for the five-seed pilot.

## 1. Generate data in WSL

Download `stage42c7ah_expand_seeds_bigred.zip` to Windows Downloads, then run
in WSL:

```bash
WORK="$HOME/LTEE-Ecoli/LTEE_prospective/stage42c7ah"
PKG="/mnt/c/Users/xiaoyuetang.DESKTOP-09PBS3S/Downloads/stage42c7ah_expand_seeds_bigred.zip"
mkdir -p "$WORK/code"
unzip -o "$PKG" -d "$WORK/code"

python3 "$WORK/code/stage42c7ah_sparse_genome_simulator.py" \
  --reference-fasta "$WORK/input/REL606.fasta" \
  --tags-tsv "$WORK/input/rel606_tags.tsv" \
  --output "$WORK/expanded_30seed" \
  --seeds $(seq 1000 1029) \
  --scenarios neutral context_mutation tag_selection epistasis \
  --populations 3 \
  --individuals 1000 \
  --sample-size 64 \
  --generations 500 \
  --observe-step 25 \
  --horizon 25 \
  --mutation-rate 0.0005
```

The generated `public/` directory is the training input. Keep
`truth_RESTRICTED/` out of the transfer and model run; it contains simulator
fitness mechanisms and is not an allowed model input.

## 2. Transfer code and public data to Big Red

From WSL, replace `xta1` only if the Big Red login differs:

```bash
DEST="/N/u/xta1/BigRed200/stage42c7ah"
ssh xta1@bigred200.uits.iu.edu "mkdir -p '$DEST/logs' '$DEST/expanded_30seed/public'"
rsync -avP -e ssh \
  "$WORK/expanded_30seed/public/" \
  xta1@bigred200.uits.iu.edu:"$DEST/expanded_30seed/public/"
rsync -avP -e ssh \
  "$WORK/code/stage42c7ah_gru_benchmark.py" \
  "$WORK/code/stage42c7ah_tagger_gru_benchmark.py" \
  "$WORK/code/run_stage42c7ah_tagger_bigred.slurm" \
  xta1@bigred200.uits.iu.edu:"$DEST/"
```

The first command may trigger the usual password/Duo prompts. `rsync` can be
rerun safely if the connection drops; it resumes/copies only missing changes.

## 3. Submit on Big Red

SSH to Big Red and run:

```bash
cd "$HOME/stage42c7ah"
sbatch run_stage42c7ah_tagger_bigred.slurm
```

Track the job with `squeue -u "$USER"`. After it finishes, find its output:

```bash
ls -lt logs/c7ah-tags-*.out logs/c7ah-tags-*.err
sacct -j JOBID --format=JobID,State,Elapsed,ExitCode,MaxRSS
```

The results are under `runs/JOBID/tagger_benchmark/`. Main files are
`summary_by_scenario.csv`, `paired_tag_deltas_by_scenario.csv`,
`outer_model_selections.csv`, and `report.json`.

## Interpretation

The primary comparison is in `tag_selection`: true functional tags should beat
both the no-tag and shuffled-tag versions if the model learns the intended
tag-linked selection signal. The other scenarios are controls. Confidence
intervals resample six test seeds, not the many within-seed population folds;
the independent replication unit is the seed.
