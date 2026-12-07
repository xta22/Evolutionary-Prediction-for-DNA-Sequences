#!/usr/bin/env python3
"""Map RegulonDB TF-RISet binding-site sequences onto REL606 and overlap SNPs.

Uses each TF-RISet tfrsSeq (including its flanking sequence) as a short BLASTN
query against REL606. Only unique, high-coverage, high-identity placements are
called mapped. The uppercase segment in tfrsSeq identifies the binding-site
core in the downloaded RegulonDB table. This is a coordinate/coverage audit,
not proof that the K-12 interaction is functional in REL606.
"""
import argparse
import csv
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


def norm(s):
    s = s.strip().lstrip("\ufeff").lower().replace(" ", "").replace("_", "")
    if ")" in s and s.split(")", 1)[0].isdigit():
        s = s.split(")", 1)[1]
    return s


def read_tsv_with_header(path, required):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    for i, row in enumerate(rows):
        header = {norm(x): j for j, x in enumerate(row)}
        if all(k in header for k in required):
            return rows[i + 1 :], header
    raise ValueError(f"Could not locate TSV header with fields: {required}")


def get(row, header, field):
    j = header.get(norm(field))
    return row[j].strip() if j is not None and j < len(row) else ""


def genbank_sequence(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    match = re.search(r"(?im)^ORIGIN\s*$([\s\S]*?)^//\s*$", text)
    if not match:
        raise ValueError(f"No GenBank ORIGIN sequence found in {path}")
    seq = "".join(re.findall(r"[ACGTacgt]+", match.group(1))).upper()
    if len(seq) < 1_000_000:
        raise ValueError(f"Unexpectedly short REL606 sequence ({len(seq)} bp)")
    return seq


def write_fasta(path, seq):
    with open(path, "w", encoding="ascii") as f:
        f.write(">REL606\n")
        for i in range(0, len(seq), 80):
            f.write(seq[i : i + 80] + "\n")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if fields:
            w.writeheader()
            w.writerows(rows)


def run_blast(rows, header, rel606_fasta, db_prefix, blast_bin, threads, workdir, evalue, max_hsps):
    makeblastdb = str(Path(blast_bin) / "makeblastdb")
    blastn = str(Path(blast_bin) / "blastn")
    for exe in (makeblastdb, blastn):
        if not Path(exe).is_file():
            raise FileNotFoundError(f"BLAST executable not found: {exe}")
    fasta = workdir / "tfriset_queries.fasta"
    query_info = {}
    with fasta.open("w", encoding="ascii") as f:
        for i, row in enumerate(rows):
            seq_raw = get(row, header, "tfrsSeq")
            seq = re.sub(r"[^ACGTNacgtn]", "", seq_raw).upper().replace("U", "T")
            if len(seq) < 18:
                continue
            qid = f"site{i:06d}"
            query_info[qid] = {
                "row": row,
                "regulondb_id": get(row, header, "id"),
                "query_sequence": seq,
                "motif_query_positions": [j + 1 for j, c in enumerate(seq_raw) if c in "ACGT"],
            }
            f.write(f">{qid}\n{seq}\n")
    db_cmd = [makeblastdb, "-in", str(rel606_fasta), "-dbtype", "nucl", "-parse_seqids", "-out", str(db_prefix)]
    subprocess.run(db_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    outfmt = "6 qseqid sstart send pident length qlen qstart qend qseq sseq bitscore evalue"
    blast_out = workdir / "site_blastn.tsv"
    cmd = [blastn, "-task", "blastn-short", "-query", str(fasta), "-db", str(db_prefix),
           "-dust", "no", "-soft_masking", "false", "-evalue", str(evalue), "-word_size", "7",
           "-max_target_seqs", "100", "-max_hsps", str(max_hsps),
           "-num_threads", str(threads), "-outfmt", outfmt,
           "-out", str(blast_out)]
    subprocess.run(cmd, check=True)
    hits = defaultdict(list)
    if blast_out.exists():
        with blast_out.open(encoding="utf-8") as f:
            for line in f:
                c = line.rstrip("\n").split("\t")
                if len(c) != 12:
                    continue
                qid, sstart, send, pident, length, qlen, qstart, qend, qseq, sseq, bitscore, evalue = c
                hits[qid].append({"sstart": int(sstart), "send": int(send), "pident": float(pident),
                    "length": int(length), "qlen": int(qlen), "qstart": int(qstart), "qend": int(qend),
                    "qseq": qseq, "sseq": sseq, "bitscore": float(bitscore), "evalue": evalue})
    return query_info, hits


def project_motif(hit, motif_query_positions):
    wanted = set(motif_query_positions)
    qpos, spos = hit["qstart"], hit["sstart"]
    sstep = 1 if hit["send"] >= hit["sstart"] else -1
    mapped = []
    for qc, sc in zip(hit["qseq"], hit["sseq"]):
        this_q = qpos if qc != "-" else None
        this_s = spos if sc != "-" else None
        if qc != "-":
            qpos += 1
        if sc != "-":
            spos += sstep
        if this_q in wanted and this_s is not None:
            mapped.append(this_s)
    return mapped


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tfriset", required=True)
    ap.add_argument("--rel606-genbank", required=True)
    ap.add_argument("--variants", required=True, help="variant_index.csv with variant ID and 1-based position")
    ap.add_argument("--blast-bin", required=True, help="Directory containing blastn and makeblastdb")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--min-identity", type=float, default=85.0)
    ap.add_argument("--min-query-coverage", type=float, default=0.90)
    ap.add_argument("--min-top-score-gap", type=float, default=2.0)
    ap.add_argument("--evalue", type=float, default=1.0)
    ap.add_argument("--max-hsps", type=int, default=20,
                    help="Cap reported genomic placements per short query to bound BLAST memory use")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "blast_work"
    work.mkdir(exist_ok=True)

    required = [norm(x) for x in ("id", "type", "regulatorName", "tfrsLeft", "tfrsRight", "strand",
                                    "tfrsSeq", "riFunction", "targetTuOrGene", "confidenceLevel",
                                    "tfrsEvidence", "riEvidence", "addEvidence")]
    tf_rows, header = read_tsv_with_header(a.tfriset, required)
    tf_rows = [r for r in tf_rows if get(r, header, "id") and get(r, header, "tfrsSeq")]
    seq = genbank_sequence(a.rel606_genbank)
    rel_fasta = work / "REL606.fasta"
    write_fasta(rel_fasta, seq)
    db_prefix = work / "rel606_db"
    qinfo, blast_hits = run_blast(tf_rows, header, rel_fasta, db_prefix, a.blast_bin,
                                  a.threads, work, a.evalue, a.max_hsps)

    mapping = []
    accepted_sites = []
    for qid, info in qinfo.items():
        row = info["row"]
        candidates = []
        for h in blast_hits.get(qid, []):
            qcov = (h["qend"] - h["qstart"] + 1) / max(1, h["qlen"])
            if h["pident"] < a.min_identity or qcov < a.min_query_coverage:
                continue
            motif_coords = project_motif(h, info["motif_query_positions"])
            if not motif_coords or len(motif_coords) < 0.95 * len(info["motif_query_positions"]):
                continue
            start, end = min(motif_coords), max(motif_coords)
            candidates.append({**h, "qcov": qcov, "motif_start": start, "motif_end": end,
                               "rel606_strand": "+" if h["send"] >= h["sstart"] else "-"})
        # Collapse BLAST's duplicate alignments at an identical REL606 interval.
        distinct = {}
        for h in candidates:
            key = (h["motif_start"], h["motif_end"], h["rel606_strand"])
            if key not in distinct or h["bitscore"] > distinct[key]["bitscore"]:
                distinct[key] = h
        ranked = sorted(distinct.values(), key=lambda x: (-x["bitscore"], -x["pident"], -x["qcov"]))
        if not ranked:
            status, best = "unmapped_or_low_quality", None
        elif len(ranked) >= a.max_hsps:
            status, best = "ambiguous_hit_cap_reached", ranked[0]
        elif len(ranked) > 1 and ranked[0]["bitscore"] - ranked[1]["bitscore"] < a.min_top_score_gap:
            status, best = "ambiguous_multiple_placements", ranked[0]
        else:
            status, best = "unique_high_quality", ranked[0]
        base_row = {
            "regulondb_id": info["regulondb_id"], "type": get(row, header, "type"),
            "regulator_id": get(row, header, "regulatorId"), "regulator": get(row, header, "regulatorName"),
            "target_field": get(row, header, "targetTuOrGene"), "function": get(row, header, "riFunction"),
            "confidence_level": get(row, header, "confidenceLevel"),
            "tfrs_evidence": get(row, header, "tfrsEvidence"), "ri_evidence": get(row, header, "riEvidence"),
            "additional_evidence": get(row, header, "addEvidence"),
            "k12_left": get(row, header, "tfrsLeft"), "k12_right": get(row, header, "tfrsRight"),
            "k12_strand": get(row, header, "strand"), "query_length": len(info["query_sequence"]),
            "uppercase_motif_length": len(info["motif_query_positions"]), "mapping_status": status,
            "candidate_placements": len(ranked),
        }
        if best:
            base_row.update({"rel606_site_start": best["motif_start"], "rel606_site_end": best["motif_end"],
                "rel606_strand": best["rel606_strand"], "percent_identity": best["pident"],
                "query_coverage": best["qcov"], "bitscore": best["bitscore"], "evalue": best["evalue"]})
        mapping.append(base_row)
        if status == "unique_high_quality":
            accepted_sites.append(base_row)

    # Read and de-duplicate variant coordinates. This mapping is done once per
    # unique SNP, not once per clone or forecast row.
    with open(a.variants, newline="", encoding="utf-8-sig") as f:
        variant_rows = list(csv.DictReader(f))
    if not variant_rows:
        raise ValueError("Variant-index file is empty")
    vh = {norm(k): k for k in variant_rows[0]}
    vid_col = vh.get("variantid") or vh.get("variant")
    pos_col = vh.get("position1based") or vh.get("position") or vh.get("pos")
    if not pos_col:
        raise ValueError(f"No position_1based column in variants file; columns={list(variant_rows[0])}")
    dedup = {}
    for i, r in enumerate(variant_rows):
        vid = r.get(vid_col, "").strip() if vid_col else f"variant_row_{i}"
        pos = int(r[pos_col])
        if vid in dedup and dedup[vid]["position_1based"] != pos:
            raise ValueError(f"Variant ID {vid} occurs at multiple coordinates")
        dedup.setdefault(vid, {"variant_id": vid, "position_1based": pos,
            "reference_allele": r.get(vh.get("referenceallele", ""), r.get(vh.get("ref", ""), "")),
            "alternate_allele": r.get(vh.get("alternateallele", ""), r.get(vh.get("alt", ""), ""))})
    sites_at_pos = defaultdict(list)
    for s in accepted_sites:
        for p in range(int(s["rel606_site_start"]), int(s["rel606_site_end"]) + 1):
            sites_at_pos[p].append(s)
    variant_hits, variant_summary = [], []
    for v in dedup.values():
        hits = sites_at_pos.get(v["position_1based"], [])
        for s in hits:
            variant_hits.append({**v, "regulondb_id": s["regulondb_id"], "type": s["type"],
                "regulator": s["regulator"], "target_field": s["target_field"],
                "function": s["function"], "confidence_level": s["confidence_level"],
                "tfrs_evidence": s["tfrs_evidence"], "ri_evidence": s["ri_evidence"],
                "rel606_site_start": s["rel606_site_start"], "rel606_site_end": s["rel606_site_end"],
                "rel606_strand": s["rel606_strand"]})
        levels = Counter(s["confidence_level"] or "?" for s in hits)
        variant_summary.append({**v, "overlaps_mapped_tfriset_site": int(bool(hits)),
            "n_mapped_site_hits": len(hits), "n_C_edges": levels.get("C", 0),
            "n_S_edges": levels.get("S", 0), "n_W_edges": levels.get("W", 0),
            "n_unknown_confidence_edges": levels.get("?", 0),
            "regulondb_ids": ";".join(s["regulondb_id"] for s in hits)})

    write_csv(out / "tfriset_site_coordinate_mapping.csv", mapping)
    write_csv(out / "variant_regulatory_site_hits.csv", variant_hits)
    write_csv(out / "variant_regulatory_site_summary.csv", variant_summary)
    map_counts = Counter(r["mapping_status"] for r in mapping)
    conf = Counter(r["confidence_level"] or "?" for r in mapping)
    hit_variants = [r for r in variant_summary if r["overlaps_mapped_tfriset_site"]]
    report = {
        "status": "REGULONDB_TFRISET_REL606_SITE_MAPPING_AND_VARIANT_OVERLAP_COMPLETE",
        "method": "BLASTN-short of RegulonDB tfrsSeq (flanks included) against REL606; uppercase bases in tfrsSeq define the TF-binding core.",
        "mapping_thresholds": {"minimum_identity_percent": a.min_identity,
            "minimum_query_coverage": a.min_query_coverage, "minimum_unique_top_bitscore_gap": a.min_top_score_gap,
            "blast_evalue": a.evalue, "maximum_hsps_per_query": a.max_hsps},
        "inputs": {"tfriset": str(Path(a.tfriset).resolve()), "rel606_genbank": str(Path(a.rel606_genbank).resolve()),
                   "variants": str(Path(a.variants).resolve())},
        "rel606_length": len(seq), "tfriset_rows_with_sequence": len(mapping),
        "site_mapping_status_counts": dict(map_counts), "confidence_level_counts": dict(conf),
        "unique_high_quality_mapped_sites": len(accepted_sites),
        "unique_variants_checked": len(variant_summary), "variants_overlapping_mapped_sites": len(hit_variants),
        "overlap_by_confidence": {level: sum(r[f"n_{level}_edges"] for r in hit_variants) for level in ("C", "S", "W")},
        "interpretation": "overlaps_mapped_tfriset_site=0 means no overlap with the uniquely mapped sites in this RegulonDB file; it does not prove absence of regulatory effect. Confidence_level describes the database edge, not the effect of the particular SNP.",
        "limitations": [
            "BLASTN sequence placement is a candidate coordinate transfer; ambiguous and low-quality sites are excluded from SNP-overlap positives.",
            "RegulonDB confidence is edge-level evidence, not variant-specific functional validation.",
            "No TF motif-affinity delta was calculated for ref versus alt alleles.",
            "SNP coordinates are mapped once per unique variant; clone-specific frequency histories are not processed here.",
        ],
        "outputs": ["tfriset_site_coordinate_mapping.csv", "variant_regulatory_site_hits.csv", "variant_regulatory_site_summary.csv", "report.json"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
