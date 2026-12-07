#!/usr/bin/env python3
"""Audit direct RegulonDB TF-gene edges against REL606 LTEE variant coverage."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


def clean(value):
    """Normalize table headers, including RegulonDB headers such as '1)id'."""
    value = value.strip().lstrip("\ufeff").lower().replace(" ", "").replace("_", "")
    if ")" in value and value.split(")", 1)[0].isdigit():
        value = value.split(")", 1)[1]
    return value


def parse_gff_attributes(value):
    result = {}
    for item in value.split(";"):
        if "=" in item:
            key, val = item.split("=", 1)
            result[key] = val
    return result


def read_gene_proteins_from_gff(path):
    """Return gene symbol -> protein IDs from CDS features in a GFF."""
    opener = gzip.open if str(path).endswith(".gz") else open
    genes = defaultdict(set)

    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue

            columns = line.rstrip("\n").split("\t")
            if len(columns) != 9 or columns[2] != "CDS":
                continue

            attributes = parse_gff_attributes(columns[8])
            gene = attributes.get("gene", "").strip().lower()
            protein_id = attributes.get("protein_id", "").strip()

            if gene and protein_id:
                genes[gene].add(protein_id.lower())

    return genes


def find_tsv_header(rows, required_fields):
    """Find the header row even if RegulonDB has metadata lines before it."""
    for index, row in enumerate(rows):
        header = {clean(value): col for col, value in enumerate(row)}
        if all(field in header for field in required_fields):
            return index, header

    raise ValueError(
        "Could not find a TF-RISet header containing: "
        + ", ".join(required_fields)
    )


def get_value(row, header, field):
    column = header.get(clean(field))
    if column is None or column >= len(row):
        return ""
    return row[column].strip()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default=str(Path.home() / "stage42c7m"),
        help="Project directory on Big Red",
    )
    parser.add_argument("--run-id", default="9110885")
    parser.add_argument("--regulondb-dir", default="regulondb_input")
    args = parser.parse_args()

    root = Path(args.root)
    run_dir = root / "runs" / args.run_id
    regulondb_dir = root / args.regulondb_dir

    paths = {
        "tfriset": regulondb_dir / "TF-RISet.tsv",
        "k12_gff": regulondb_dir / "proteomes" / "K12_MG1655_genomic.gff.gz",
        "rbh": run_dir / "regulondb_rel606_rbh_audit" / "reciprocal_best_hits.csv",
        "annotations": (
            run_dir
            / "ltee_complex_annotations_eggnog"
            / "variant_index_complex_annotations.csv"
        ),
        "forecast": run_dir / "input_bundle" / "forecast_rows.csv",
    }

    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required input files:\n" + "\n".join(missing)
        )

    # K-12 gene symbol -> its protein IDs, as listed in the K-12 CDS GFF.
    k12_gene_to_proteins = read_gene_proteins_from_gff(paths["k12_gff"])

    # K-12 protein ID -> candidate REL606 locus tag, from the existing RBH table.
    k12_protein_to_rel606_loci = defaultdict(set)
    with open(paths["rbh"], newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            k12_protein = row.get("k12_protein_id", "").strip().lower()
            rel606_locus = row.get("rel606_locus_tag", "").strip()

            if k12_protein and rel606_locus:
                k12_protein_to_rel606_loci[k12_protein].add(rel606_locus)

    # REL606 locus tag -> variants annotated in that locus.
    variants_by_locus = defaultdict(set)
    with open(paths["annotations"], newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            variant_id = row.get("variant_id", "").strip()
            locus_tags = row.get("locus_tags", "")
            for locus in locus_tags.split(";"):
                locus = locus.strip()
                if locus and variant_id:
                    variants_by_locus[locus].add(variant_id)

    # Variant ID -> number of forecast rows that include that variant.
    forecast_rows_by_variant = Counter()
    with open(paths["forecast"], newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            variant_id = row.get("evo2_variant_id", "").strip()
            if variant_id:
                forecast_rows_by_variant[variant_id] += 1

    with open(paths["tfriset"], encoding="utf-8-sig", newline="") as handle:
        tfriset_rows = list(csv.reader(handle, delimiter="\t"))

    required = [
        "id",
        "type",
        "regulatorname",
        "targettuorgene",
        "rievidence",
        "tfrsevidence",
    ]
    header_index, header = find_tsv_header(tfriset_rows, required)

    edge_rows = []

    for row in tfriset_rows[header_index + 1:]:
        if not row or not any(value.strip() for value in row):
            continue

        if get_value(row, header, "type") != "TF-gene":
            continue

        regulator = get_value(row, header, "regulatorName")
        target_field = get_value(row, header, "targetTuOrGene")
        target_gene = (
            target_field.rsplit(":", 1)[-1].strip()
            if ":" in target_field
            else target_field.strip()
        )

        # The GFF lookup returns protein IDs; use those protein IDs to query RBH.
        regulator_proteins = k12_gene_to_proteins.get(regulator.lower(), set())
        target_proteins = k12_gene_to_proteins.get(target_gene.lower(), set())

        regulator_loci = sorted({
            locus
            for protein in regulator_proteins
            for locus in k12_protein_to_rel606_loci.get(protein.lower(), set())
        })
        target_loci = sorted({
            locus
            for protein in target_proteins
            for locus in k12_protein_to_rel606_loci.get(protein.lower(), set())
        })

        regulator_variants = sorted({
            variant
            for locus in regulator_loci
            for variant in variants_by_locus.get(locus, set())
        })
        target_variants = sorted({
            variant
            for locus in target_loci
            for variant in variants_by_locus.get(locus, set())
        })

        edge_rows.append({
            "regulondb_id": get_value(row, header, "id"),
            "regulator": regulator,
            "target_field": target_field,
            "target_gene_symbol": target_gene,
            "function": get_value(row, header, "riFunction"),
            "confidence": get_value(row, header, "confidenceLevel"),
            "tfrs_evidence": get_value(row, header, "tfrsEvidence"),
            "ri_evidence": get_value(row, header, "riEvidence"),
            "additional_evidence": get_value(row, header, "addEvidence"),
            "k12_regulator_protein_count": len(regulator_proteins),
            "k12_target_protein_count": len(target_proteins),
            "rel606_regulator_loci": ";".join(regulator_loci),
            "rel606_target_loci": ";".join(target_loci),
            "regulator_variant_ids": ";".join(regulator_variants),
            "target_variant_ids": ";".join(target_variants),
            "regulator_forecast_rows": sum(
                forecast_rows_by_variant[v] for v in regulator_variants
            ),
            "target_forecast_rows": sum(
                forecast_rows_by_variant[v] for v in target_variants
            ),
            "regulator_mapped": int(bool(regulator_loci)),
            "target_mapped": int(bool(target_loci)),
            "regulator_mutated": int(bool(regulator_variants)),
            "target_mutated": int(bool(target_variants)),
        })

    output_dir = run_dir / "regulondb_tf_gene_coverage"
    write_csv(output_dir / "tf_gene_edges_rel606.csv", edge_rows)

    mapping_status = Counter()
    for row in edge_rows:
        if row["regulator_mapped"] and row["target_mapped"]:
            mapping_status["both_mapped"] += 1
        elif row["regulator_mapped"]:
            mapping_status["regulator_only_mapped"] += 1
        elif row["target_mapped"]:
            mapping_status["target_only_mapped"] += 1
        else:
            mapping_status["neither_mapped"] += 1

    unique_regulator_variants = {
        variant
        for row in edge_rows
        for variant in row["regulator_variant_ids"].split(";")
        if variant
    }
    unique_target_variants = {
        variant
        for row in edge_rows
        for variant in row["target_variant_ids"].split(";")
        if variant
    }

    report = {
        "status": "REL606_REGULONDB_TF_GENE_COVERAGE_SCREEN",
        "scope": "TF-RISet type=TF-gene only; TF-promoter and TF-TU omitted",
        "mapping": (
            "Exact K-12 gene-symbol lookup in K-12 CDS GFF, followed by "
            "K-12 protein ID to candidate REL606 locus mapping using the "
            "supplied reciprocal-best-hit table."
        ),
        "edge_rows": len(edge_rows),
        "mapping_status": dict(mapping_status),
        "edges_with_regulator_mutation": sum(
            row["regulator_mutated"] for row in edge_rows
        ),
        "edges_with_target_mutation": sum(
            row["target_mutated"] for row in edge_rows
        ),
        "edges_with_both_endpoint_mutations": sum(
            row["regulator_mutated"] and row["target_mutated"]
            for row in edge_rows
        ),
        "unique_regulator_variants": len(unique_regulator_variants),
        "unique_target_variants": len(unique_target_variants),
        "unique_regulator_forecast_rows": sum(
            forecast_rows_by_variant[v] for v in unique_regulator_variants
        ),
        "unique_target_forecast_rows": sum(
            forecast_rows_by_variant[v] for v in unique_target_variants
        ),
        "outputs": ["tf_gene_edges_rel606.csv", "report.json"],
        "limitations": [
            "RBH is candidate orthology, not curated orthology.",
            "Gene symbols are matched exactly after case folding.",
            "Only protein-coding TF-gene edges are counted; cis binding-site coordinates are not lifted to REL606.",
            "RegulonDB relationships are K-12 evidence and do not prove the same regulatory activity in REL606.",
        ],
    }

    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
