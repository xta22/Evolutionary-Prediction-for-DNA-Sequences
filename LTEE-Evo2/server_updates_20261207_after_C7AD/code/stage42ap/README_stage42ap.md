# Stage42AP: LTEE screen for 11 regulatory-site candidates

This is a descriptive screen using the variable-horizon LTEE `forecast_rows.csv` and the 11 candidate SNPs extracted from the RegulonDB site-overlap table.

For each population and adjacent observed cutoff-to-target interval, the script sums each variant's sampled frequency once. The sum approximates the expected number of represented SNP alleles per sampled clone. It then records each candidate SNP's cutoff/target frequency alongside the change in this burden by the next snapshot.

**Interpretation limit:** LTEE snapshots are cross-sectional, not lineage matched. Burden changes can reflect selection, drift, sampling, variants entering or disappearing from the sample, and the finite forecast variant set. This is not a per-generation mutation-rate estimate or a causal test. Treat it as a prioritization screen. A stronger mutation-rate test needs lineage-resolved mutation accumulation / clone phylogeny or experimental mutation-rate assays.

## Files
- `stage42ap_candidate_burden.py`: analysis script.
- `rel606_regulatory_11_candidate_review.csv`: the 11 site candidates and their RegulonDB edge metadata.
- `run_stage42ap_candidate_burden.slurm`: small CPU job; includes Big Red RT account `r00998`.

## Big Red 200
Copy/extract the ZIP into `$HOME/stage42c7ap_code`, then verify the input path exists:

```bash
ls -lh "$HOME/stage42c7ab/runs/9169608/input_bundle/forecast_rows.csv"
```

If that exact file is absent, locate the C7AB forecast table and update `FORECAST` in the Slurm file. Submit:

```bash
mkdir -p "$HOME/stage42c7m/logs"
cd "$HOME/stage42c7m"
sbatch "$HOME/stage42c7ap_code/run_stage42ap_candidate_burden.slurm"
```

After the job completes:

```bash
OUT="$HOME/stage42c7m/runs/9110885/regulatory_11_candidate_burden_screen"
cat "$OUT/report.json"
column -s, -t "$OUT/candidate_summary.csv"
```
