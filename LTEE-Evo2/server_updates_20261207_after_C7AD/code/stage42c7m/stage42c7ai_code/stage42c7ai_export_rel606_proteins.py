#!/usr/bin/env python3
"""Export REL606 CDS proteins with stable locus_tag FASTA IDs for eggNOG-mapper."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from Bio import SeqIO


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    a = ap.parse_args()
    record = SeqIO.read(str(a.reference), "genbank")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    fasta = a.output_dir / "REL606_proteins.faa"
    mapping = a.output_dir / "REL606_locus_map.csv"
    seen = set()
    rows = []
    with fasta.open("w", encoding="ascii", newline="\n") as out:
        for feat in record.features:
            if feat.type != "CDS":
                continue
            q = feat.qualifiers
            locus = (q.get("locus_tag") or [""])[0].strip()
            protein = (q.get("translation") or [""])[0]
            protein = re.sub(r"\s+", "", protein).upper().rstrip("*")
            if not locus or not protein:
                continue
            if locus in seen:
                raise ValueError(f"Duplicate CDS locus_tag: {locus}")
            seen.add(locus)
            out.write(f">{locus}\n")
            for i in range(0, len(protein), 80):
                out.write(protein[i:i + 80] + "\n")
            rows.append({
                "locus_tag": locus,
                "gene": (q.get("gene") or [""])[0],
                "product": (q.get("product") or [""])[0],
                "protein_id": (q.get("protein_id") or [""])[0],
                "start_1based": int(feat.location.start) + 1,
                "end_1based": int(feat.location.end),
                "strand": int(feat.location.strand or 0),
                "translation_length_aa": len(protein),
            })
    if not rows:
        raise ValueError("No translated CDS features with locus_tag found")
    with mapping.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    report = {
        "status": "REL606_PROTEIN_FASTA_EXPORTED",
        "reference_record": record.id,
        "reference_length": len(record.seq),
        "reference_sha256": sha256(a.reference),
        "n_proteins": len(rows),
        "fasta": str(fasta), "fasta_sha256": sha256(fasta),
        "locus_map": str(mapping), "locus_map_sha256": sha256(mapping),
        "fasta_id_rule": "one unique GenBank locus_tag per translated CDS",
        "note": "Use the protein FASTA as eggNOG-mapper input and retain the locus map for joining annotations.",
    }
    (a.output_dir / "protein_export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
