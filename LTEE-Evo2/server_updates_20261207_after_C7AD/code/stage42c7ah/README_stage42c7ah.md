# C7AH: sparse, reference-scale evolutionary simulator

This version moves beyond 96-base toy genomes. It represents each clone as a
set of mutation IDs on one shared reference sequence, so it does not save a
4.63 Mb string for every individual. NumPy is the only dependency for the
simulator. Biopython is needed only to prepare REL606 tags from GenBank.

## What is simulated

- A haploid Wright–Fisher population of `--individuals` genomes. Each new
  generation samples parents with replacement, weighted by their fitness.
- A per-genome, per-generation mutation rate `U` (`--mutation-rate`). The
  number of new mutations in a generation is Poisson with mean `N*U`. Each
  event is assigned a genomic coordinate from normalized site weights.
- Point mutations are represented sparsely as IDs with coordinate, reference
  and alternate allele, local trinucleotide, gene tag and functional tag.
- At each snapshot, the simulator samples `--sample-size` clones and records
  their mutation lists and sampled alternate-allele frequencies.
- A forecast row is created only for variants observed by its cutoff. Its
  `history_q` contains sampled frequencies through cutoff; `target_q` is the
  fraction in the next sampled snapshot. A variant first seen after cutoff is
  not included as a forecast candidate.
- `variant_annotations.csv` only lists variants that appear as a candidate in
  at least one forecast; variants first observed at the final target are not
  exposed there.

The four scenarios separate mechanisms:

| Scenario | Mutation input | Fitness mechanism |
| --- | --- | --- |
| `neutral` | Uniform across coordinates | No selection |
| `context_mutation` | Depends on local GC/trinucleotide and coding/intergenic tag | No selection |
| `tag_selection` | Uniform across coordinates | Beneficial effects are more likely in two hidden functional-tag classes |
| `epistasis` | Uniform across coordinates | Additive effects plus a bonus when mutations from two tag classes coexist |

The functional-tag to fitness relationship is fixed across simulation seeds,
but the causal classes and mutation effects are hidden in `truth_RESTRICTED/`.
This lets a tag-aware predictor learn a repeatable relationship across
independent seeds. The public files contain the tag itself and a
`functional_tag_shuffled` negative-control feature. Never use restricted truth
files for fitting, feature selection, or calibration.

Mutation weights are simulator assumptions, not estimates of REL606 mutation
rates. In `context_mutation`, relative weights depend on adjacent GC bases, a
CG motif, and coding/RNA/intergenic status. They are normalized before drawing
mutation coordinates, so their genome-wide sum remains the specified `U`.
The simulator uses an infinite-sites approximation (a coordinate is used only
once in a run); recurrent and back mutations are omitted.

## Prepare REL606 reference and tags in WSL

```bash
WORK="$HOME/LTEE-Ecoli/LTEE_prospective/stage42c7ah"
mkdir -p "$WORK/code" "$WORK/input"

# Unzip this delivery into $WORK/code first.
python3 "$WORK/code/stage42c7ah_make_tags.py" \
  --genbank "$HOME/LTEE-Ecoli/reference/REL606.gbk" \
  --output "$WORK/input/rel606_tags.tsv" \
  --fasta-output "$WORK/input/REL606.fasta"
```

## Small pilot first

This CPU-only pilot uses 5 independent seeds, 3 replicate populations per seed,
1,000 census individuals, 64 sampled clones, 500 generations and snapshots every
25 generations. It creates approximately 20 forecasts per run. Use separate
seed groups for fitting, calibration and final evaluation (for example seeds
1000–1002 / 1003 / 1004); do not randomly split rows from the same seed.

```bash
python3 "$WORK/code/stage42c7ah_sparse_genome_simulator.py" \
  --reference-fasta "$WORK/input/REL606.fasta" \
  --tags-tsv "$WORK/input/rel606_tags.tsv" \
  --output "$WORK/pilot" \
  --seeds 1000 1001 1002 1003 1004 \
  --scenarios neutral context_mutation tag_selection epistasis \
  --populations 3 \
  --individuals 1000 \
  --sample-size 64 \
  --generations 500 \
  --observe-step 25 \
  --horizon 25 \
  --mutation-rate 0.0005
```

The forecast horizon is the interval to the next regular snapshot. The final
interval may be shorter if `generations` is not divisible by `observe-step`;
the actual interval is written in each row. Set `horizon=observe-step`.

## Scale after reviewing the pilot

An initial larger run can use census size 5,000, 2,000 generations, snapshots
every 50 generations, 64 sampled clones, and 20 seeds. Start with two or three
scenarios if disk/runtime is a concern:

```bash
python3 "$WORK/code/stage42c7ah_sparse_genome_simulator.py" \
  --reference-fasta "$WORK/input/REL606.fasta" \
  --tags-tsv "$WORK/input/rel606_tags.tsv" \
  --output "$WORK/scale1" \
  --seeds $(seq 2000 2019) \
  --scenarios neutral tag_selection epistasis \
  --populations 6 \
  --individuals 5000 \
  --sample-size 64 \
  --generations 2000 \
  --observe-step 50 \
  --horizon 50 \
  --mutation-rate 0.0005
```

`N` (census individuals) controls the total supply of new mutations `N*U`.
`sample-size` controls how finely the measured frequencies resolve; it is not
the population census. At sample size 64, observed frequencies change in steps
of 1/64.

## Output layout

```text
OUTPUT/
  public/
    config.json
    reference_info.json
    run_summary.csv
    tag_vocabulary.csv
    SCENARIO/seed_SEED/P00/
      forecast_rows.csv
      sampled_clone_mutations.csv
      variant_annotations.csv
  truth_RESTRICTED/
    global_tag_mechanism.json
    SCENARIO/seed_SEED/P00/
      fitness_effects.csv
      mechanism.json
```

`forecast_rows.csv` is the direct input for a next-snapshot frequency model.
For a tag experiment, compare identical held-out seeds and rows using:

1. history-only temporal model;
2. history plus `functional_tag`;
3. history plus `functional_tag_shuffled`;
4. optionally cross-site attention with the same history and tag inputs.

Keep seeds as the unit for train/calibration/test splitting and bootstrap
uncertainty. Do not split individual mutation rows across those sets.

## Scope and limitations

This is a transparent synthetic model for comparing forecasting architectures,
not a calibrated LTEE digital twin. The mutation spectrum and fitness rules are
chosen by the researcher; the model does not infer them. The current simulator
is haploid and primarily clonal, uses point mutations only, has no recurrent or
back mutation, and does not simulate indels, structural variants, transfer,
resource dynamics, or changing environments. The `epistasis` bonus is a
controlled positive case, not an estimate of biological epistasis in LTEE.
The code does not use Evo2 or NT embeddings; those can be added as separate
variant features after the simulator and tag controls are validated.
