#!/usr/bin/env python3
"""Create a detailed, provenance-preserving annotation table for LTEE or simulator SNPs.

Inputs may be an LTEE variant_index.csv or a directory of simulator
variant_annotations.csv files. The script uses one GenBank reference for both
datasets, predicts SNP consequences from sequence/coordinates, preserves the
reference annotation's function/evidence qualifiers, and can append an
independent gene-function map (TSV) keyed by locus_tag.

This is annotation, not a fitness-effect predictor. Only single nucleotide
variants are supported in this first version; indels/SVs need separate logic.
Requires Biopython.
"""
import argparse
import bisect
import csv
import hashlib
import json
import re
from pathlib import Path

from Bio import SeqIO
from Bio.Data import CodonTable
from Bio.Seq import Seq


ID_FIELDS = ("variant_id", "evo2_variant_id", "mutation_id")
POS_FIELDS = ("position_1based", "position", "pos")
REF_FIELDS = ("reference_allele", "ref", "reference")
ALT_FIELDS = ("alternate_allele", "alt", "alternate")
GENE_TYPES = {"gene", "CDS", "rRNA", "tRNA", "ncRNA", "tmRNA", "RNA"}
REG_TYPES = {"regulatory", "promoter", "promoter_region", "attenuator", "terminator",
             "regulatory_region", "misc_binding", "misc_feature"}
RNA_TYPES = {"rRNA", "tRNA", "ncRNA", "tmRNA", "RNA"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean(values):
    return ";".join(sorted({re.sub(r"\s+", " ", str(x)).strip() for x in values if str(x).strip()}))


def first(row, names, required=True):
    for name in names:
        if name in row and str(row[name]).strip():
            return str(row[name]).strip()
    if required:
        raise ValueError(f"Missing required column; expected one of {names}; found {list(row)}")
    return ""


def read_function_map(path):
    if not path:
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not reader.fieldnames or "locus_tag" not in reader.fieldnames:
            raise ValueError("function-map TSV must include a locus_tag column")
        for r in reader:
            key = r["locus_tag"].strip()
            if not key:
                continue
            out.setdefault(key, []).append({k: v.strip() for k, v in r.items() if v and v.strip()})
    return out


def feature_segments(feature):
    return [(int(p.start), int(p.end)) for p in feature.location.parts]


def tx_index_map(feature):
    """Map genomic 0-based base positions to feature-extract/transcript index."""
    out, k = {}, 0
    for part in feature.location.parts:
        lo, hi = int(part.start), int(part.end)
        coords = range(lo, hi) if part.strand != -1 else range(hi - 1, lo - 1, -1)
        for p in coords:
            out[p] = k
            k += 1
    return out


def gene_name(feature):
    q = feature.qualifiers
    return (q.get("gene") or q.get("locus_tag") or q.get("protein_id") or [""])[0]


def gene_locus(feature):
    q = feature.qualifiers
    return (q.get("locus_tag") or q.get("gene") or q.get("protein_id") or [""])[0]


def get_feature_records(record):
    seq = record.seq.upper()
    feats = []
    for f in record.features:
        if not f.location or f.type in {"source", "assembly_gap"}:
            continue
        parts = feature_segments(f)
        if not parts:
            continue
        lo = min(s for s, _ in parts)
        hi = max(e for _, e in parts)
        q = f.qualifiers
        feats.append({
            "feature": f, "start0": lo, "end0": hi, "type": f.type,
            "strand": int(f.location.strand or 0), "gene": gene_name(f),
            "locus": gene_locus(f), "product": (q.get("product") or [""])[0],
            "note": clean(q.get("note", [])), "function": clean(q.get("function", [])),
            "gene_synonym": clean(q.get("gene_synonym", [])),
            "db_xref": clean(q.get("db_xref", [])),
            "inference": clean(q.get("inference", [])),
            "experiment": clean(q.get("experiment", [])),
            "evidence": clean(q.get("evidence", [])),
            "transcript_map": tx_index_map(f) if f.type == "CDS" else {},
        })
    feats.sort(key=lambda x: (x["start0"], x["end0"], x["type"], x["locus"]))
    starts, prefix_max = [], []
    max_end = -1
    for x in feats:
        starts.append(x["start0"])
        max_end = max(max_end, x["end0"])
        prefix_max.append(max_end)
    return seq, feats, starts, prefix_max


def overlaps_at(pos0, feats, starts, prefix_max):
    i = bisect.bisect_right(starts, pos0) - 1
    found = []
    while i >= 0 and prefix_max[i] > pos0:
        f = feats[i]
        if f["start0"] <= pos0 < f["end0"]:
            # For compound features, require the base to fall in an actual part.
            if any(s <= pos0 < e for s, e in feature_segments(f["feature"])):
                found.append(f)
        i -= 1
    return found


def cds_effect(seq, feature, pos0, alt):
    tx_i = feature["transcript_map"].get(pos0)
    if tx_i is None:
        return "", "", "", ""
    q = feature["feature"].qualifiers
    cds = feature["feature"].extract(seq).upper()
    codon_start = int((q.get("codon_start") or ["1"])[0]) - 1
    adj = tx_i - codon_start
    if adj < 0:
        return "coding_sequence_variant", "", "", ""
    ci = (adj // 3) * 3
    if ci + 3 > len(cds):
        return "coding_sequence_variant", "", "", ""
    old = str(cds[ci:ci + 3])
    strand = next((p.strand for p in feature["feature"].location.parts
                   if int(p.start) <= pos0 < int(p.end)), feature["strand"])
    alt_tx = alt if strand != -1 else str(Seq(alt).complement())
    new = list(old)
    new[adj % 3] = alt_tx
    new = "".join(new)
    table_id = int((q.get("transl_table") or ["11"])[0])
    try:
        aa0 = str(Seq(old).translate(table=table_id))
        aa1 = str(Seq(new).translate(table=table_id))
    except Exception:
        return "coding_sequence_variant", old, new, ""
    start_codons = set(CodonTable.unambiguous_dna_by_id[table_id].start_codons)
    if adj < 3 and old in start_codons and new not in start_codons:
        effect = "start_lost"
    elif adj < 3 and old in start_codons and new in start_codons:
        effect = "start_retained_variant"
    elif aa0 == aa1:
        effect = "synonymous_variant"
    elif aa1 == "*":
        effect = "stop_gained"
    elif aa0 == "*":
        effect = "stop_lost"
    else:
        effect = "missense_variant"
    return effect, old, new, f"{aa0}>{aa1}"


def annotate_one(v, seq, feats, coding_genes, starts, prefix_max, function_map, upstream_window):
    pos1 = int(first(v, POS_FIELDS))
    pos0 = pos1 - 1
    ref = first(v, REF_FIELDS).upper()
    alt = first(v, ALT_FIELDS).upper()
    variant_id = first(v, ID_FIELDS, required=False)
    if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT":
        raise ValueError(f"Only single-base A/C/G/T substitutions supported: {variant_id} {ref}>{alt}")
    if not 0 <= pos0 < len(seq):
        raise ValueError(f"Position {pos1} outside reference length {len(seq)}")
    ref_genome = str(seq[pos0])
    if ref != ref_genome:
        raise ValueError(f"Reference mismatch {variant_id} at {pos1}: input={ref}, reference={ref_genome}")
    hits = overlaps_at(pos0, feats, starts, prefix_max)
    cds_hits = [x for x in hits if x["type"] == "CDS"]
    rna_hits = [x for x in hits if x["type"] in RNA_TYPES]
    reg_hits = [x for x in hits if x["type"] in REG_TYPES]
    genes = [x for x in hits if x["type"] in GENE_TYPES and x["locus"]]
    effects = []
    codon_changes, aa_changes = [], []
    for f in cds_hits:
        effect, codon0, codon1, aa = cds_effect(seq, f, pos0, alt)
        if effect:
            effects.append(effect)
        if codon0:
            codon_changes.append(f"{f['locus']}:{codon0}>{codon1}")
        if aa:
            aa_changes.append(f"{f['locus']}:{aa}")
    if not effects:
        if rna_hits:
            effects.append("non_coding_transcript_variant")
        elif reg_hits:
            effects.append("regulatory_region_variant")
        else:
            effects.append("intergenic_variant")
    if len(cds_hits) > 1:
        consequence = "&".join(sorted(set(effects))) + ";multiple_CDS_overlap"
    else:
        consequence = "&".join(sorted(set(effects)))

    # Distances to nearby coding genes and strand-aware upstream direction.
    left, right = [], []
    for f in coding_genes:
        if f["end0"] <= pos0:
            left.append((pos0 - (f["end0"] - 1), f))
        elif f["start0"] > pos0:
            right.append((f["start0"] - pos0, f))
    left_near = min(left, key=lambda z: z[0]) if left else None
    right_near = min(right, key=lambda z: z[0]) if right else None
    nearest_candidates = [x for x in (left_near, right_near) if x]
    nearest = min(nearest_candidates, key=lambda z: z[0]) if nearest_candidates else None
    up_gene, up_dist = "", ""
    # A CDS's transcription start is its low coordinate on + strand and high-1 on - strand.
    upstream_candidates = []
    for f in coding_genes:
        if f["strand"] == 1 and pos0 < f["start0"]:
            d = f["start0"] - pos0
        elif f["strand"] == -1 and pos0 >= f["end0"]:
            d = pos0 - (f["end0"] - 1)
        else:
            continue
        if d <= upstream_window:
            upstream_candidates.append((d, f))
    if upstream_candidates:
        d, f = min(upstream_candidates, key=lambda z: z[0])
        up_gene, up_dist = f["locus"], d

    # Record broad function annotations without reducing one gene to one label.
    function_records = []
    all_gene_hits = genes or cds_hits or rna_hits
    for g in all_gene_hits:
        function_records.append({
            "gene_id": g["gene"], "locus_tag": g["locus"], "product": g["product"],
            "function": g["function"], "note": g["note"], "db_xref": g["db_xref"],
            "inference": g["inference"], "experiment": g["experiment"], "evidence": g["evidence"],
            "annotation_source": "REL606_GenBank",
        })
        for row in function_map.get(g["locus"], []):
            function_records.append({
                "gene_id": g["gene"], "locus_tag": g["locus"],
                "function_terms": row.get("function_terms", row.get("function", "")),
                "pathway_terms": row.get("pathway_terms", row.get("pathway", "")),
                "evidence": row.get("evidence", ""),
                "annotation_source": row.get("source", row.get("database", "external_function_map")),
                "source_id": row.get("source_id", ""),
                "external_annotation_fields": row,
            })
    gene_objects = [{k: g[k] for k in ("gene", "locus", "product", "type", "strand", "start0", "end0",
                                      "function", "note", "db_xref", "inference", "experiment", "evidence")}
                    for g in all_gene_hits]
    flank_start = max(0, pos0 - 3)
    flank = str(seq[flank_start:min(len(seq), pos0 + 4)])
    focal_i = pos0 - flank_start
    alt_flank = flank[:focal_i] + alt + flank[focal_i + 1:]
    dinuc_left = str(seq[pos0 - 1:pos0 + 1]) if pos0 > 0 else ""
    dinuc_right = str(seq[pos0:pos0 + 2]) if pos0 + 1 < len(seq) else ""
    transition = {ref, alt} in ({"A", "G"}, {"C", "T"})
    return {
        "variant_id": variant_id, "position_1based": pos1, "ref": ref, "alt": alt,
        "reference_base_verified": 1, "mutation_class": "transition" if transition else "transversion",
        "sequence_context_7mer_ref": flank, "sequence_context_7mer_alt": alt_flank,
        "left_dinucleotide_ref": dinuc_left, "right_dinucleotide_ref": dinuc_right,
        "feature_types_overlapping": clean(x["type"] for x in hits),
        "consequence_terms": consequence,
        "n_overlapping_CDS": len(cds_hits), "n_overlapping_RNA_features": len(rna_hits),
        "n_overlapping_regulatory_features": len(reg_hits),
        "gene_ids": clean(x["gene"] for x in all_gene_hits),
        "locus_tags": clean(x["locus"] for x in all_gene_hits),
        "gene_products": clean(x["product"] for x in all_gene_hits),
        "coding_codon_changes": clean(codon_changes), "coding_amino_acid_changes": clean(aa_changes),
        "nearest_CDS_locus_tag": nearest[1]["locus"] if nearest else "",
        "nearest_CDS_distance_bp": nearest[0] if nearest else "",
        "nearest_CDS_side": ("left" if nearest and nearest is left_near else "right") if nearest else "",
        "nearest_strand_aware_upstream_locus_tag": up_gene,
        "distance_to_strand_aware_upstream_gene_bp": up_dist,
        "within_upstream_window": int(bool(up_gene)),
        "gene_annotation_json": json.dumps(gene_objects, sort_keys=True, ensure_ascii=False),
        "function_evidence_json": json.dumps(function_records, sort_keys=True, ensure_ascii=False),
        "external_function_annotations_json": json.dumps(
            [r for r in function_records if "external_annotation_fields" in r],
            sort_keys=True, ensure_ascii=False),
        "annotation_method": "coordinate_map_to_GenBank;SNV_effect_predicted_from_reference_codon",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path,
                    help="variant index CSV or directory containing LTEE/simulator variant CSVs")
    ap.add_argument("--reference", required=True, type=Path, help="single-record REL606 GenBank")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--function-map", type=Path,
                    help="optional TSV keyed by locus_tag, e.g. eggNOG/UniProt terms plus source/evidence")
    ap.add_argument("--upstream-window", type=int, default=300,
                    help="distance in bp for a strand-aware upstream-near-gene flag")
    a = ap.parse_args()
    if a.upstream_window < 0:
        ap.error("--upstream-window must be nonnegative")
    record = SeqIO.read(str(a.reference), "genbank")
    seq, feats, starts, prefix_max = get_feature_records(record)
    f_map = read_function_map(a.function_map)
    if a.input.is_file():
        sources = [a.input]
    else:
        sources = sorted(set(a.input.rglob("variant_index.csv")) |
                         set(a.input.rglob("variant_annotations.csv")))
    if not sources:
        raise FileNotFoundError(f"No variant_index.csv or variant_annotations.csv under {a.input}")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    coding_genes = [x for x in feats if x["type"] == "CDS"]
    input_root = a.input if a.input.is_dir() else a.input.parent
    for source in sources:
        with source.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            input_rows = list(reader)
            input_fields = reader.fieldnames or []
        if not input_rows:
            continue
        out_rows = []
        for v in input_rows:
            ann = annotate_one(v, seq, feats, coding_genes, starts, prefix_max, f_map, a.upstream_window)
            out_rows.append({**v, **ann})
        ann_fields = list(out_rows[0])
        # Encode the relative parent path to avoid collisions across simulator runs.
        rel = source.relative_to(input_root)
        name = "__".join(rel.parent.parts + (rel.stem,)) if rel.parent.parts else rel.stem
        out_path = a.output_dir / f"{name}_complex_annotations.csv"
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=ann_fields, extrasaction="ignore")
            w.writeheader(); w.writerows(out_rows)
        summary.append({"input": str(source), "output": str(out_path), "rows": len(out_rows),
                        "input_sha256": sha256(source), "output_sha256": sha256(out_path)})
    report = {
        "status": "COMPLEX_VARIANT_ANNOTATIONS_CREATED",
        "reference_record": record.id, "reference_length": len(seq),
        "reference_sha256": sha256(a.reference),
        "function_map": str(a.function_map) if a.function_map else None,
        "function_map_sha256": sha256(a.function_map) if a.function_map else None,
        "upstream_window_bp": a.upstream_window, "files": summary,
        "annotation_fields": ["coordinate/ref-alt", "sequence_context", "mutation_class",
                              "feature overlaps", "predicted coding consequence and codon/amino-acid change",
                              "gene/product/function/evidence provenance", "nearest CDS and strand-aware upstream distance"],
        "limitations": [
            "Only single nucleotide substitutions are supported; indels and structural variants are rejected.",
            "Predicted molecular consequence is not an experimentally established fitness effect.",
            "GenBank qualifiers are preserved as evidence metadata; function-map annotations remain source-labeled.",
            "The script does not read or use simulator truth_RESTRICTED files.",
        ],
    }
    (a.output_dir / "annotation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
