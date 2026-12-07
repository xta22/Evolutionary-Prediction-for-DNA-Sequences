#!/usr/bin/env python3
"""Audit exact gene-symbol coverage of RegulonDB edges in REL606 LTEE variants.

This is a variant-coverage audit, not a whole-genome gene orthology caller. It
maps RegulonDB K-12 gene symbols to symbols present in the supplied REL606
variant annotation table using exact, case-insensitive matches. TF binding-site coordinates are
reported but not overlapped with REL606 coordinates because they are K-12
coordinates and require a coordinate lift-over first.

Only Python's standard library is required.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def norm_header(value: str) -> str:
    value = (value or "").strip()
    value = re.sub(r"^\s*\d+\)\s*", "", value)
    return re.sub(r"[^a-z0-9]", "", value.lower())


def open_tsv_with_header(path: Path, required: set[str]):
    """Return DictReader positioned at the first matching header row."""
    fh = path.open("r", encoding="utf-8-sig", newline="")
    for line_no, line in enumerate(fh, start=1):
        fields = next(csv.reader([line], delimiter="\t"))
        normalized = [norm_header(x) for x in fields]
        if required.issubset(set(normalized)):
            fh.seek(0)
            for _ in range(line_no - 1):
                fh.readline()
            reader = csv.DictReader(fh, delimiter="\t")
            reader.fieldnames = fields
            return fh, reader
    fh.close()
    raise ValueError(f"Could not find header containing {sorted(required)} in {path}")


def get(row: dict, name: str) -> str:
    wanted = norm_header(name)
    for key, value in row.items():
        if norm_header(key) == wanted:
            return (value or "").strip()
    return ""


def split_symbols(value: str) -> list[str]:
    # Annotation gene fields use semicolons; accept comma/pipe as well.
    return [x.strip() for x in re.split(r"[;,|]", value or "") if x.strip()]


def norm_symbol(value: str) -> str:
    return (value or "").strip().casefold()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--regulator-gene", required=True, type=Path)
    ap.add_argument("--tf-riset", required=True, type=Path)
    ap.add_argument("--annotations", required=True, type=Path,
                    help="REL606 variant_index_complex_annotations.csv")
    ap.add_argument("--forecast-rows", required=True, type=Path,
                    help="LTEE forecast_rows.csv for counting forecast-row coverage")
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # Map REL606 gene symbols to variants and variants back to gene symbols.
    symbol_to_variants: dict[str, set[str]] = defaultdict(set)
    variant_to_symbols: dict[str, set[str]] = defaultdict(set)
    annotation_rows = 0
    with args.annotations.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "variant_id" not in reader.fieldnames:
            raise ValueError("Annotation CSV needs a variant_id column")
        if "gene_ids" not in reader.fieldnames:
            raise ValueError("Annotation CSV needs a gene_ids column")
        for row in reader:
            vid = (row.get("variant_id") or "").strip()
            if not vid:
                continue
            annotation_rows += 1
            for symbol in split_symbols(row.get("gene_ids", "")):
                key = norm_symbol(symbol)
                symbol_to_variants[key].add(vid)
                variant_to_symbols[vid].add(symbol)

    # Read gene-level regulator -> target edges. Preserve all rows and their
    # database confidence labels; do not collapse evidence in this audit.
    regulator_gene_nodes: set[str] = set()
    target_gene_nodes: set[str] = set()
    mapped_edges: list[dict] = []
    edge_rows = 0
    fh, reader = open_tsv_with_header(
        args.regulator_gene,
        {"regulatorid", "regulatorgenename", "regulatedgeneid", "regulatedgenename",
         "function", "confidencelevel"},
    )
    with fh:
        for row in reader:
            rid = get(row, "regulatorId")
            tid = get(row, "regulatedGeneId")
            if not rid.startswith("RDBECOLIC") or not tid.startswith("RDBECOLIGN"):
                continue
            edge_rows += 1
            rname = get(row, "RegulatorGeneName")
            tname = get(row, "regulatedGeneName")
            rkey, tkey = norm_symbol(rname), norm_symbol(tname)
            r_hit = bool(rkey and rkey in symbol_to_variants)
            t_hit = bool(tkey and tkey in symbol_to_variants)
            if rkey:
                regulator_gene_nodes.add(rkey)
            if tkey:
                target_gene_nodes.add(tkey)
            mapped_edges.append({
                "regulator_id": rid,
                "regulator_name": get(row, "regulatorName"),
                "regulator_gene_name": rname,
                "regulator_symbol_seen_in_rel606_variant_annotations": int(r_hit),
                "regulator_variant_count": len(symbol_to_variants.get(rkey, set())),
                "target_gene_id": tid,
                "target_gene_name": tname,
                "target_symbol_seen_in_rel606_variant_annotations": int(t_hit),
                "target_variant_count": len(symbol_to_variants.get(tkey, set())),
                "function": get(row, "function"),
                "confidence_level": get(row, "confidenceLevel"),
                "both_endpoints_seen_in_rel606_variant_annotations": int(r_hit and t_hit),
            })

    edge_fields = [
        "regulator_id", "regulator_name", "regulator_gene_name",
        "regulator_symbol_seen_in_rel606_variant_annotations", "regulator_variant_count",
        "target_gene_id", "target_gene_name", "target_symbol_seen_in_rel606_variant_annotations",
        "target_variant_count", "function", "confidence_level",
        "both_endpoints_seen_in_rel606_variant_annotations",
    ]
    write_csv(args.output / "regulator_gene_edge_mapping.csv", mapped_edges, edge_fields)

    # Summarize variant hits by role. A variant may have multiple annotations.
    role_variants: dict[str, dict[str, set[str]]] = {
        "regulator": defaultdict(set), "target": defaultdict(set),
        "regulator_and_target": defaultdict(set),
    }
    for vid, symbols in variant_to_symbols.items():
        keys = {norm_symbol(s) for s in symbols}
        in_reg = keys & regulator_gene_nodes
        in_tar = keys & target_gene_nodes
        for symbol in in_reg:
            role_variants["regulator"][symbol].add(vid)
        for symbol in in_tar:
            role_variants["target"][symbol].add(vid)
        for symbol in in_reg & in_tar:
            role_variants["regulator_and_target"][symbol].add(vid)

    variant_hits = []
    variant_role_map: dict[str, set[str]] = defaultdict(set)
    for role in ("regulator", "target"):
        role_nodes = regulator_gene_nodes if role == "regulator" else target_gene_nodes
        for symbol, vids in role_variants[role].items():
            for vid in sorted(vids):
                variant_role_map[vid].add(role)
                variant_hits.append({"variant_id": vid, "role": role, "rel606_gene_symbol": symbol})
    # Add a combined label for variants that overlap both node classes.
    for vid, roles in variant_role_map.items():
        if roles == {"regulator", "target"}:
            variant_hits.append({"variant_id": vid, "role": "regulator_and_target", "rel606_gene_symbol": ""})
    write_csv(args.output / "variant_gene_network_hits.csv", variant_hits,
              ["variant_id", "role", "rel606_gene_symbol"])

    # Count forecast rows whose variant has a gene-symbol network hit.
    forecast_counts = Counter()
    forecast_unique_variants: dict[str, set[str]] = defaultdict(set)
    forecast_total = 0
    with args.forecast_rows.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError("Forecast CSV is empty")
        variant_col = "evo2_variant_id" if "evo2_variant_id" in reader.fieldnames else "variant_id"
        for row in reader:
            vid = (row.get(variant_col) or "").strip()
            if not vid:
                continue
            forecast_total += 1
            roles = variant_role_map.get(vid, set())
            if not roles:
                forecast_counts["no_network_gene_hit"] += 1
            else:
                forecast_counts["at_least_one_network_gene_hit"] += 1
                forecast_unique_variants["at_least_one_network_gene_hit"].add(vid)
                if "regulator" in roles:
                    forecast_counts["regulator_gene_hit"] += 1
                    forecast_unique_variants["regulator_gene_hit"].add(vid)
                if "target" in roles:
                    forecast_counts["target_gene_hit"] += 1
                    forecast_unique_variants["target_gene_hit"].add(vid)
                if roles == {"regulator", "target"}:
                    forecast_counts["both_roles_hit"] += 1
                    forecast_unique_variants["both_roles_hit"].add(vid)

    # TF-RISet rows are summarized by relation type and first target gene.
    # K-12 TFBS coordinates are reported as not directly comparable to REL606.
    riset_type_rows = Counter()
    riset_type_target_match_rows = Counter()
    riset_data_rows = 0
    riset_site_coordinate_rows = 0
    fh, reader = open_tsv_with_header(
        args.tf_riset,
        {"id", "type", "regulatorname", "tfrsleft", "tfrsright", "firstgene",
         "targettuorgene", "tfrsevidence", "rievidence"},
    )
    with fh:
        for row in reader:
            iid = get(row, "id")
            if not iid.startswith("RDBECOLIRIC"):
                continue
            riset_data_rows += 1
            reltype = get(row, "type")
            riset_type_rows[reltype] += 1
            if get(row, "tfrsLeft") and get(row, "tfrsRight"):
                riset_site_coordinate_rows += 1
            first_gene = get(row, "firstGene")
            if first_gene and norm_symbol(first_gene) in symbol_to_variants:
                riset_type_target_match_rows[reltype] += 1

    mapped_endpoint_rows = sum(int(r["regulator_symbol_seen_in_rel606_variant_annotations"]) for r in mapped_edges)
    mapped_target_rows = sum(int(r["target_symbol_seen_in_rel606_variant_annotations"]) for r in mapped_edges)
    both_endpoint_rows = sum(int(r["both_endpoints_seen_in_rel606_variant_annotations"]) for r in mapped_edges)
    report = {
        "status": "REL606_REGULONDB_EXACT_SYMBOL_COVERAGE_AUDIT",
        "mapping_method": "Exact case-insensitive gene-symbol match between RegulonDB gene names and gene_ids present in the REL606 variant annotation table.",
        "interpretation_limit": "This measures overlap with genes represented among LTEE variants; it is not whole-genome orthology mapping. Unmatched nodes may have REL606 orthologs with different symbols or may simply have no observed variant in this bundle.",
        "coordinate_limit": "TF-RISet binding-site coordinates are from the K-12 reference and were not overlapped with REL606 coordinates; coordinate lift-over is required.",
        "inputs": {
            "regulator_gene": str(args.regulator_gene),
            "tf_riset": str(args.tf_riset),
            "rel606_annotations": str(args.annotations),
            "forecast_rows": str(args.forecast_rows),
        },
        "rel606_variant_annotation_rows": annotation_rows,
        "rel606_gene_symbols_with_variant_annotations": len(symbol_to_variants),
        "network_regulator_gene": {
            "data_rows": edge_rows,
            "unique_regulator_gene_symbols": len(regulator_gene_nodes),
            "unique_target_gene_symbols": len(target_gene_nodes),
            "regulator_endpoint_rows_with_symbol_seen_among_ltee_variant_genes": mapped_endpoint_rows,
            "target_endpoint_rows_with_symbol_seen_among_ltee_variant_genes": mapped_target_rows,
            "edges_with_both_endpoint_symbols_seen_among_ltee_variant_genes": both_endpoint_rows,
            "edges_with_regulator_gene_symbol_not_seen_among_ltee_variant_genes": edge_rows - mapped_endpoint_rows,
            "edges_with_target_gene_symbol_not_seen_among_ltee_variant_genes": edge_rows - mapped_target_rows,
            "unique_variants_in_regulator_genes": len({v for s in role_variants["regulator"].values() for v in s}),
            "unique_variants_in_target_genes": len({v for s in role_variants["target"].values() for v in s}),
            "confidence_distribution": dict(Counter(r["confidence_level"] or "(blank)" for r in mapped_edges)),
            "effect_distribution": dict(Counter(r["function"] or "(blank)" for r in mapped_edges)),
        },
        "forecast_row_coverage": {
            "forecast_rows": forecast_total,
            "rows_by_role": dict(forecast_counts),
            "unique_variants_by_role": {k: len(v) for k, v in forecast_unique_variants.items()},
        },
        "tf_riset": {
            "data_rows": riset_data_rows,
            "rows_by_type": dict(riset_type_rows),
            "rows_with_first_gene_exactly_matching_rel606_variant_annotation_by_type": dict(riset_type_target_match_rows),
            "rows_with_k12_site_coordinates_not_lifted_to_rel606": riset_site_coordinate_rows,
        },
        "outputs": [
            "regulator_gene_edge_mapping.csv",
            "variant_gene_network_hits.csv",
            "report.json",
        ],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
