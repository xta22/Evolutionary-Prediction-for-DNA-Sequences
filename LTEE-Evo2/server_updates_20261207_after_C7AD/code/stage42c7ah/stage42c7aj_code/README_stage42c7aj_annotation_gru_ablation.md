# C7AJ: simulator annotation input ablation

This run compares the existing C7AH temporal prediction heads with three input
sets, on the same 30-seed split already used for the C7AH tag benchmark:

| Arm | Per-variant annotation input |
|---|---|
| `no_annotation` | None; same position/ref/alt and temporal-frequency inputs as the baseline |
| `basic_tag` | The simulator's coarse `functional_tag` |
| `complex_annotation` | C7AI consequence, feature overlap, gene/locus/product, upstream context, and eggNOG terms when present |

Both `per_variant_gru` and `cross_variant_attention_gru` are refit for each
arm. The complex arm uses learned embeddings for typed annotation tokens.
Token vocabulary is made from training seeds only; new test tokens map to an
unknown token. No restricted simulator truth is read. Calibration seeds only
choose the same persistence/GRU blend used by the prior benchmark.

## Upload and run on Big Red

Copy `stage42c7aj_annotation_gru_ablation.zip` to
`/N/u/xta1/BigRed200/stage42c7ah/`, then:

```bash
cd "$HOME/stage42c7ah"
mkdir -p stage42c7aj_code logs
unzip -o stage42c7aj_annotation_gru_ablation.zip -d stage42c7aj_code
sbatch stage42c7aj_code/run_stage42c7aj.slurm
```

The script expects the 360 C7AI files under
`$HOME/stage42c7ah/expanded_30seed/complex_annotations_eggnog/` and public
simulator inputs under `expanded_30seed/public/`.

Check results with:

```bash
squeue -u "$USER"
# after it exits, replace JOBID with the submitted ID
sacct -j JOBID --format=JobID,State,Elapsed,ExitCode,MaxRSS
cat "$HOME/stage42c7ah/runs/JOBID/annotation_gru_ablation/report.json"
column -s, -t "$HOME/stage42c7ah/runs/JOBID/annotation_gru_ablation/paired_annotation_deltas_by_scenario.csv"
```

For every comparison, a negative metric delta favors the left-hand arm. The
primary interpretation should focus on `tag_selection` and `epistasis`, while
`neutral` and `context_mutation` are useful controls. Six test seeds are still
a modest number of independent replicates.
