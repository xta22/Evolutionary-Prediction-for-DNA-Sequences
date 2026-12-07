# C7AI external gene-function annotation workflow (Big Red + eggNOG-mapper)

This workflow adds orthology-based gene functions to the REL606 variant
annotations. It does not infer variant fitness. Use the same REL606 reference,
protein FASTA, and function map for the LTEE and C7AH simulator.

## 1. Upload and unpack the code package

Copy `stage42c7ai_eggnog_annotation_code.zip` from Windows Downloads to
`/N/u/xta1/BigRed200/stage42c7m/` with PowerShell:

```powershell
scp "$HOME\Downloads\stage42c7ai_eggnog_annotation_code.zip" `
  xta1@bigred200.uits.iu.edu:/N/u/xta1/BigRed200/stage42c7m/
```

On Big Red:

```bash
cd "$HOME/stage42c7m"
mkdir -p stage42c7ai_code
unzip -o stage42c7ai_eggnog_annotation_code.zip -d stage42c7ai_code
module load python/gpu/3.11.5
source "$HOME/envs/evo2/bin/activate"
```

## 2. Export the REL606 protein sequences

```bash
OUT="$HOME/stage42c7m/runs/9110885/functional_annotation"
mkdir -p "$OUT"
python -u stage42c7ai_code/stage42c7ai_export_rel606_proteins.py \
  --reference "$HOME/stage42c7m/REL606.gbk" \
  --output-dir "$OUT"
cat "$OUT/protein_export_report.json"
```

The FASTA headers are the GenBank `locus_tag` values. Keep
`REL606_locus_map.csv`; it is used to join the web-service results back to the
exact REL606 genes.

## 3. Run eggNOG-mapper v3 online

For this ~4,000-protein reference set, use the eggNOG-mapper v3 web service
instead of downloading its approximately 45–50 GB local database. From
PowerShell, copy both files from Big Red to Windows Downloads:

```powershell
scp xta1@bigred200.uits.iu.edu:/N/u/xta1/BigRed200/stage42c7m/runs/9110885/functional_annotation/REL606_proteins.faa "$HOME\Downloads\"
scp xta1@bigred200.uits.iu.edu:/N/u/xta1/BigRed200/stage42c7m/runs/9110885/functional_annotation/REL606_locus_map.csv "$HOME\Downloads\"
```

Open <https://eggnog-mapper.cgmlab.org/submit/>. Upload `REL606_proteins.faa`,
choose **Protein sequences**, and select the current v3 / eggNOG 7 option.
Keep the default orthology and annotation settings. Submit the job and download
the `.emapper.annotations` result. Record the exact mapper/database version
shown by the service.

## 4. Return results and build the locus-tag function map

Use PowerShell to send the downloaded annotations file back to Big Red. Replace
the local filename below with the actual downloaded filename:

```powershell
scp "$HOME\Downloads\REL606_proteins.emapper.annotations" `
  xta1@bigred200.uits.iu.edu:/N/u/xta1/BigRed200/stage42c7m/runs/9110885/functional_annotation/
```

On Big Red, set `EGG` to the actual uploaded filename and convert it:

```bash
cd "$HOME/stage42c7m"
module load python/gpu/3.11.5
source "$HOME/envs/evo2/bin/activate"
OUT="$HOME/stage42c7m/runs/9110885/functional_annotation"
EGG="$OUT/REL606_proteins.emapper.annotations"

python -u stage42c7ai_code/stage42c7ai_eggnog_to_function_map.py \
  --eggnog "$EGG" \
  --locus-map "$OUT/REL606_locus_map.csv" \
  --output "$OUT/function_map.tsv"

cat "$OUT/function_map_report.json"
```

The report should have zero query IDs missing from the locus map. If it does
not, stop and inspect the FASTA IDs and downloaded result before joining.

## 5. Re-annotate LTEE with the added function map

Run the annotation into a new directory so the GenBank-only table remains
available for the ablation:

```bash
sbatch stage42c7ai_code/run_stage42c7ai_ltee_eggnog.slurm
```

Check the returned job ID with `squeue -u "$USER"`, then inspect the output
directory `$HOME/stage42c7m/runs/9110885/ltee_complex_annotations_eggnog`.

Outputs include all original eggNOG fields in
`external_function_annotations_json`, along with GO, COG, KEGG, EC, PFAM,
orthology, and confidence information. The same `function_map.tsv` can later
be passed when recursively annotating simulator `variant_annotations.csv`
files, keeping the source and gene mapping identical.

The web service is external compute. Its results are database-derived
orthology transfers; confidence/source fields must be retained, and these are
not experimentally measured effects of LTEE mutations.
