#!/usr/bin/env python3
"""Create compact genomic tag intervals from a GenBank reference.

Requires Biopython. Output coordinates are 0-based, half-open. Functional
labels are deliberately broad and are covariates, not claims of causal effect.
"""
import argparse
import csv
import re
from Bio import SeqIO


def classify(text):
    x = text.lower()
    groups = {
        "regulation": ("regulat", "transcription factor", "repressor", "activator", "sigma factor"),
        "transport": ("transport", "permease", "transporter", "channel", "efflux"),
        "metabolism": ("metabol", "biosynthesis", "dehydrogenase", "synthase", "kinase", "catabol"),
        "stress_response": ("stress", "oxidative", "heat shock", "chaperone", "dna repair", "resistance"),
        "translation": ("ribosomal", "trna", "rrna", "translation", "aminoacyl"),
        "cell_structure": ("membrane", "cell wall", "flagell", "pilus", "envelope"),
        "replication": ("replication", "helicase", "polymerase", "topoisomerase", "recombinase"),
    }
    for label, words in groups.items():
        if any(w in x for w in words):
            return label
    return "other_coding"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--genbank", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--fasta-output", help="also export the same GenBank record as a single-record FASTA")
    a = ap.parse_args()
    rec = SeqIO.read(a.genbank, "genbank")
    rows = []
    for feat in rec.features:
        if feat.type not in ("CDS", "rRNA", "tRNA", "ncRNA", " tmRNA".strip()):
            continue
        quals = feat.qualifiers
        locus = (quals.get("locus_tag") or quals.get("gene") or ["unknown"])[0]
        product = (quals.get("product") or [feat.type])[0]
        gene = (quals.get("gene") or [locus])[0]
        for part in feat.location.parts:
            start, end = int(part.start), int(part.end)
            rows.append({
                "start0": start, "end0": end, "gene_tag": locus,
                "gene_name": gene, "functional_tag": classify(product) if feat.type == "CDS" else feat.type.lower(),
                "region_type": "coding" if feat.type == "CDS" else "rna",
                "strand": int(part.strand or 0), "product": re.sub(r"\s+", " ", product),
            })
    rows.sort(key=lambda r: (r["start0"], r["end0"], r["gene_tag"]))
    fields = ["start0", "end0", "gene_tag", "gene_name", "functional_tag", "region_type", "strand", "product"]
    with open(a.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader(); w.writerows(rows)
    if a.fasta_output:
        with open(a.fasta_output, "w", encoding="utf-8") as f:
            f.write(f">{rec.id}\n")
            seq = str(rec.seq).upper()
            for i in range(0, len(seq), 80): f.write(seq[i:i + 80] + "\n")
    print(f"wrote {len(rows)} tagged intervals from {rec.id} ({len(rec.seq)} bp) to {a.output}")


if __name__ == "__main__":
    main()
