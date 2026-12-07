#!/usr/bin/env python3
"""Convert eggNOG-mapper v3 annotations to the C7AI locus-tag function map."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_header(path):
    comments, header = [], None
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("##"):
                comments.append(line)
                continue
            if line.startswith("#"):
                line = line[1:]
            header = next(csv.reader([line], delimiter="\t"))
            break
    if not header:
        raise ValueError("No tabular header found in eggNOG-mapper output")
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        data_lines = []
        found_header = False
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            if not found_header:
                clean_line = line[1:] if line.startswith("#") and not line.startswith("##") else line
                if next(csv.reader([clean_line], delimiter="\t")) == header:
                    found_header = True
                continue
            if line.startswith("#"):
                continue
            data_lines.append(line)
    reader = csv.DictReader(data_lines, fieldnames=header, delimiter="\t")
    rows.extend(dict(r) for r in reader)
    return comments, header, rows


def join_terms(row, columns):
    vals = []
    for col in columns:
        val = (row.get(col) or "").strip()
        if val and val not in {"-", "N/A", "NA"}:
            vals.append(f"{col}={val}")
    return "; ".join(vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eggnog", required=True, type=Path, help="downloaded *.emapper.annotations TSV")
    ap.add_argument("--locus-map", required=True, type=Path, help="REL606_locus_map.csv from protein export")
    ap.add_argument("--output", required=True, type=Path, help="function_map.tsv")
    a = ap.parse_args()
    comments, header, egg_rows = split_header(a.eggnog)
    qcol = "query" if "query" in header else "#query" if "#query" in header else None
    if not qcol:
        raise ValueError(f"Cannot find query column in eggNOG header: {header}")
    with a.locus_map.open(newline="", encoding="utf-8-sig") as f:
        locus_rows = list(csv.DictReader(f))
    locus_map = {r["locus_tag"]: r for r in locus_rows}
    out, unknown, seen = [], [], set()
    function_cols = ["Preferred_name", "COG_category", "GOs", "EC", "KEGG_ko", "PFAMs", "CAZy"]
    pathway_cols = ["KEGG_Pathway", "KEGG_Module", "KEGG_Reaction", "KEGG_rclass", "BRITE", "KEGG_TC", "BiGG_Reaction"]
    for er in egg_rows:
        query = (er.get(qcol) or "").strip()
        if not query:
            continue
        if query not in locus_map:
            unknown.append(query)
            continue
        if query in seen:
            raise ValueError(f"Multiple eggNOG rows for protein ID {query}; inspect input/run settings")
        seen.add(query)
        lm = locus_map[query]
        row = {
            "locus_tag": query,
            "gene": lm.get("gene", ""),
            "product": lm.get("product", ""),
            "function_terms": join_terms(er, function_cols),
            "pathway_terms": join_terms(er, pathway_cols),
            "evidence": "annotation_confidence=" + (er.get("annotation_confidence") or ""),
            "source": "eggNOG-mapper",
            "source_id": er.get("seed_ortholog", ""),
        }
        for col in header:
            row["eggnog_" + col.lstrip("#")] = er.get(col, "") or ""
        out.append(row)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(out[0]) if out else ["locus_tag", "gene", "product", "function_terms", "pathway_terms", "evidence", "source", "source_id"]
    with a.output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader(); w.writerows(out)
    report = {
        "status": "EGGNOG_FUNCTION_MAP_CREATED",
        "eggnog_input": str(a.eggnog), "eggnog_input_sha256": sha256(a.eggnog),
        "locus_map": str(a.locus_map), "locus_map_sha256": sha256(a.locus_map),
        "output": str(a.output), "output_sha256": sha256(a.output),
        "n_locus_tags_in_reference_map": len(locus_map),
        "n_function_map_rows": len(out), "n_query_ids_not_in_locus_map": len(unknown),
        "n_reference_locus_tags_without_eggnog_row": len(set(locus_map) - seen),
        "unmatched_query_examples": unknown[:20],
        "eggnog_header": header, "eggnog_metadata_lines": comments,
        "source_note": "Retains eggNOG output fields including orthology, functional terms, and confidence; terms are transferred annotations, not variant-specific experiments.",
    }
    (a.output.parent / "function_map_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
