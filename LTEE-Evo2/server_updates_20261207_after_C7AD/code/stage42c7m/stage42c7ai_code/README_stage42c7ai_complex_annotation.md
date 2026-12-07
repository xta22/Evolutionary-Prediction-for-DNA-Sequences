# C7AI: shared complex annotations for LTEE and simulator variants

This package creates a common per-variant annotation table for LTEE SNPs and
the C7AH sparse-genome simulator. Both datasets must be mapped to the same
REL606 GenBank reference.

## What it writes

For each input variant row, it preserves the original columns and adds:

- verified reference coordinate and ref/alt change;
- reference and alternate 7 bp sequence context, transition/transversion;
- overlapping GenBank feature types, including coding, RNA, and annotated
  regulatory features;
- predicted coding consequence, codon change, and amino-acid change (including
  bacterial alternative start codons under the GenBank translation table);
- gene/locus IDs, gene products, GenBank notes, database cross-references,
  inference/evidence qualifiers;
- nearest coding feature and strand-aware upstream gene distance.

REL606 GenBank is the initial database source for gene products, notes,
cross-references, and any existing inference/evidence qualifiers. An optional
function-map TSV can add independent database terms and pathways by
`locus_tag`. Its header template is included. A blank template adds no terms;
fill it from a documented database export before using it.

The `truth_RESTRICTED` directory is never read. The annotations describe
sequence and reference-genome records; they are not measured or inferred
fitness effects. Original simulator columns are retained for auditing, but
the old coarse `functional_tag` should be excluded from the new-annotation
model features. This version accepts SNVs only; indels and structural
variants are rejected.

## WSL: LTEE and simulator runs

Unzip this package into your project `code` folder. Set paths to the files you
already have, then run the same script once for each dataset:

```bash
WORK="$HOME/LTEE-Ecoli/LTEE_prospective/stage42c7ai"
CODE="$WORK/code"
REF="$HOME/LTEE-Ecoli/reference/REL606.gbk"
LTEE_INDEX="$HOME/LTEE-Ecoli/LTEE_prospective/v3c_stage42c7m_evo2_windows/variant_index.csv"
SIM_PUBLIC="$HOME/LTEE-Ecoli/LTEE_prospective/stage42c7ah/expanded_30seed/public"

python3 "$CODE/stage42c7ai_complex_variant_annotation.py" \
  --input "$LTEE_INDEX" \
  --reference "$REF" \
  --output-dir "$WORK/ltee_complex_annotations"

python3 "$CODE/stage42c7ai_complex_variant_annotation.py" \
  --input "$SIM_PUBLIC" \
  --reference "$REF" \
  --output-dir "$WORK/simulator_complex_annotations"
```

If using the earlier five-seed pilot instead, set `SIM_PUBLIC` to
`$HOME/LTEE-Ecoli/LTEE_prospective/stage42c7ah/pilot/public`.

If `Bio` is missing from the Python environment, install Biopython in the
environment used for these commands (`python3 -m pip install biopython`).

## Big Red

Run the annotation on WSL first; this CPU-only step does not need Big Red. To
move outputs to Big Red, copy the output directories with the transfer method
you normally use. Model training should then use the same annotation columns
and the same held-out population/seed splits as the existing benchmarks.

## Optional function-map input

If you prepare a locus-tag keyed TSV from a documented database export, add
`--function-map /path/to/function_map.tsv` to both commands. Use the same file
for LTEE and simulator and retain its database release/date. Do not silently
map K-12 coordinates onto REL606; map stable ortholog/locus identifiers and
preserve the source and evidence fields.
