#!/usr/bin/env python3
"""Annotate C7M SNPs from a REL606 GenBank record for a nested-LOPO ablation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant-index", required=True, type=Path)
    ap.add_argument("--reference", required=True, type=Path, help="REL606 GenBank file")
    ap.add_argument("--output", required=True, type=Path, help="Output CSV path")
    a = ap.parse_args()
    records = list(SeqIO.parse(str(a.reference), "genbank"))
    if len(records) != 1:
        raise ValueError(f"Expected one GenBank record, found {len(records)}")
    record = records[0]
    seq = record.seq.upper()
    coding, rna = [], []
    for feat in record.features:
        if feat.type == "CDS":
            coding.append(feat)
        elif feat.type in {"rRNA", "tRNA", "ncRNA", "tmRNA", "RNA"}:
            rna.append(feat)

    def indexes(feat):
        out = []
        for part in feat.location.parts:
            lo, hi = int(part.start), int(part.end)
            out.extend(range(lo, hi) if part.strand != -1 else range(hi - 1, lo - 1, -1))
        return out

    index_maps = [(feat, {p: i for i, p in enumerate(indexes(feat))}) for feat in coding]
    rows = []
    with a.variant_index.open(newline="", encoding="utf-8-sig") as f:
        variants = list(csv.DictReader(f))
    if not variants:
        raise ValueError("variant-index CSV is empty")
    for v in variants:
        pos1 = int(v["position_1based"])
        pos0 = pos1 - 1
        ref = v["reference_allele"].upper()
        alt = v["alternate_allele"].upper()
        if not (0 <= pos0 < len(seq)) or str(seq[pos0]) != ref:
            raise ValueError(f"Reference mismatch at {pos1}: index={ref}, GenBank={seq[pos0]}")
        overlaps = [(feat, mp[pos0]) for feat, mp in index_maps if pos0 in mp]
        in_rna = any(pos0 in feat.location for feat in rna)
        consequences = set()
        genes = []
        for feat, tx_i in overlaps:
            q = feat.qualifiers
            gene = (q.get("gene") or q.get("locus_tag") or q.get("protein_id") or [""])[0]
            if gene:
                genes.append(gene)
            cds = feat.extract(seq)
            codon_start = int((q.get("codon_start") or ["1"])[0]) - 1
            adj_i = tx_i - codon_start
            if adj_i < 0:
                consequences.add("other_coding")
                continue
            codon_i = (adj_i // 3) * 3
            if codon_i + 3 > len(cds):
                consequences.add("other_coding")
                continue
            old = str(cds[codon_i:codon_i + 3])
            new = list(old)
            alt_tx = alt if feat.location.parts[0].strand != -1 else str(Seq(alt).complement())
            # Use the strand of the genomic position's containing part.
            part_strand = next((p.strand for p in feat.location.parts if pos0 in p), 1)
            alt_tx = alt if part_strand != -1 else str(Seq(alt).complement())
            new[adj_i % 3] = alt_tx
            try:
                aa0, aa1 = str(Seq(old).translate()), str(Seq("".join(new)).translate())
            except Exception:
                consequences.add("other_coding")
                continue
            if aa0 == aa1:
                consequences.add("synonymous")
            elif aa1 == "*":
                consequences.add("stop_gained")
            elif aa0 == "*":
                consequences.add("stop_lost")
            elif adj_i < 3 and aa0 == "M" and aa1 != "M":
                consequences.add("start_lost")
            else:
                consequences.add("missense")
        if not overlaps:
            consequences.add("rna" if in_rna else "intergenic_or_noncoding")
        transition = {ref, alt} in ({"A", "G"}, {"C", "T"})
        rows.append({
            "variant_id": v["variant_id"],
            "is_coding": int(bool(overlaps)),
            "is_rna": int(in_rna),
            "is_intergenic_or_noncoding": int(not overlaps and not in_rna),
            "is_transition": int(transition),
            "is_transversion": int(not transition),
            **{f"effect_{x}": int(x in consequences) for x in
               ("synonymous", "missense", "stop_gained", "stop_lost", "start_lost", "other_coding")},
            "gene_ids": ";".join(sorted(set(genes))),
        })
    fields = list(rows[0])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(a.output, rows, fields)
    print(json.dumps({"status": "VARIANT_ANNOTATIONS_CREATED", "n_variants": len(rows),
                      "reference_record": record.id, "reference_length": len(seq),
                      "reference_sha256": sha256(a.reference), "variant_index_sha256": sha256(a.variant_index),
                      "annotation_sha256": sha256(a.output), "features": fields[1:-1],
                      "note": "Gene IDs are carried as metadata; the evaluator chooses frequent gene indicators from each outer training split only."}, indent=2))


if __name__ == "__main__":
    main()
