# RegulonDB TF binding-site coordinate mapping to REL606

This one-time audit maps RegulonDB TF-RISet binding-site sequence contexts from K-12 onto the REL606 chromosome, then overlaps unique LTEE SNP coordinates with the mapped binding-site cores. It does not repeat coordinate mapping per clone. It preserves the RegulonDB edge confidence and evidence, but that confidence describes the TF-to-target edge, not the effect of an individual mutation.

## Mapping and outputs

The script runs BLASTN-short using `tfrsSeq` (including the flanking bases) against the REL606 GenBank sequence. Uppercase bases in `tfrsSeq` are treated as the binding-site core. It calls a site uniquely mapped only when there is a high-identity, high-coverage placement separated from other placements by a score margin. Ambiguous/low-quality placements are not used to call SNP overlaps.

Outputs:

- `tfriset_site_coordinate_mapping.csv`: each RegulonDB site and its REL606 mapping status, coordinates, edge evidence and confidence;
- `variant_regulatory_site_hits.csv`: each unique LTEE variant overlapping a uniquely mapped binding site, with its TF, target, function, evidence and confidence;
- `variant_regulatory_site_summary.csv`: one row per unique variant, including mapped-site overlap and C/S/W edge counts;
- `report.json`: coverage totals and limits.

An overlap value of 0 means no overlap with the uniquely mapped sites in this database file; it does not establish that the SNP has no regulatory effect. This audit does not yet calculate whether ref-to-alt changes motif affinity.

## Big Red paths

The Slurm file uses:

- `$HOME/stage42c7m/regulondb_input/TF-RISet.tsv`
- `$HOME/stage42c7m/REL606.gbk`
- `$HOME/stage42c7m/runs/9110885/input_bundle/variant_index.csv`
- `$HOME/opt/ncbi-blast/bin/{blastn,makeblastdb}`

The Slurm file automatically uses the C7AB embedded variant index when it finds it at `stage42c7ab/runs/9169608/evo2_embeddings/embedded_variant_index.csv`; otherwise it falls back to the variant index from the prior LTEE network audit. To select a different bundle, submit with an override, for example:

```bash
sbatch --export=ALL,VARIANT_INDEX="$HOME/stage42c7ab/PATH_TO_VARIANT_INDEX.csv" \
  regulondb_site_code/run_regulondb_tfriset_site_liftover.slurm
```

## Install and submit

Copy the ZIP to `$HOME/stage42c7m/`, then:

```bash
cd "$HOME/stage42c7m"
mkdir -p regulondb_site_code logs
unzip -o regulondb_tfriset_site_liftover_code.zip -d regulondb_site_code
sbatch regulondb_site_code/run_regulondb_tfriset_site_liftover.slurm
```

To keep short-sequence BLAST from accumulating excessive repetitive hits, the job caps output at 20 HSPs per query, uses E-value 1.0, and requests 8 GB RAM, 2 CPUs, and one hour. Queries hitting the cap are marked ambiguous rather than called unique. `--account=r00998` is included.

## Check results

After the job finishes:

```bash
sacct -j JOBID --format=JobID,State,Elapsed,ExitCode,MaxRSS
OUT="$HOME/stage42c7m/runs/9110885/regulondb_tfriset_rel606_site_mapping"
cat "$OUT/report.json"
column -s, -t "$OUT/variant_regulatory_site_summary.csv" | head -n 20
```
