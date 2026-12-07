#!/usr/bin/env python3
"""Map RegulonDB K-12 regulator->gene edges to REL606 by reciprocal best hits.

Requires NCBI BLAST+ (makeblastdb, blastp). Uses only Python standard library.
The RBH mapping is a first-pass orthology proxy, not a curated orthology set.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote


def text_open(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if str(path).endswith(".gz") else path.open("r", encoding="utf-8", errors="replace")


def parse_attrs(s: str) -> dict[str, str]:
    out = {}
    for item in s.strip().split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[unquote(k)] = unquote(v)
    return out


def gff_protein_map(path: Path) -> dict[str, dict[str, str]]:
    result = {}
    with text_open(path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) != 9 or f[2] != "CDS":
                continue
            a = parse_attrs(f[8])
            pid = a.get("protein_id", "")
            if pid:
                result[pid] = {
                    "gene": a.get("gene", ""),
                    "locus_tag": a.get("locus_tag", ""),
                    "product": a.get("product", ""),
                }
    return result


def fasta_ids(path: Path) -> set[str]:
    ids = set()
    with text_open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                ids.add(line[1:].split()[0])
    return ids


def ensure_plain_fasta(source: Path, destination: Path) -> Path:
    """Decompress compressed FASTA inputs before passing them to BLAST."""
    if str(source).endswith(".gz"):
        with gzip.open(source, "rb") as src, destination.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    else:
        shutil.copyfile(source, destination)
    return destination


def find_header(path: Path, required: set[str]):
    fh = path.open("r", encoding="utf-8-sig", newline="")
    for n, line in enumerate(fh, start=1):
        fields = next(csv.reader([line], delimiter="\t"))
        names = {re.sub(r"^\d+\)", "", x.strip()).lower() for x in fields}
        if required <= names:
            fh.seek(0)
            for _ in range(n - 1):
                fh.readline()
            reader = csv.DictReader(fh, delimiter="\t")
            reader.fieldnames = fields
            return fh, reader
    fh.close()
    raise ValueError(f"Could not locate expected TSV header in {path}")


def val(row: dict, name: str) -> str:
    target = name.lower()
    for k, v in row.items():
        kk = re.sub(r"^\d+\)", "", (k or "").strip()).lower()
        if kk == target:
            return (v or "").strip()
    return ""


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def canonical_seqid(raw: str) -> str:
    """Normalize BLAST database IDs such as gb|ACT37694.1| to accession."""
    raw = raw.strip()
    if "|" not in raw:
        return raw
    parts = [p for p in raw.split("|") if p]
    return parts[-1] if parts else raw


def blast_hits(path: Path) -> dict[str, list[dict]]:
    hits = defaultdict(list)
    with path.open() as fh:
        for line in fh:
            q, s, ident, length, qlen, slen, evalue, bitscore = line.rstrip("\n").split("\t")
            hits[q].append({"subject": canonical_seqid(s), "pident": float(ident), "length": int(length),
                            "qlen": int(qlen), "slen": int(slen), "evalue": float(evalue),
                            "bitscore": float(bitscore)})
    for q in hits:
        hits[q].sort(key=lambda x: (-x["bitscore"], x["evalue"], -x["pident"], x["subject"]))
    return hits


def unique_best(hits: dict[str, list[dict]], q: str):
    arr = hits.get(q, [])
    if not arr:
        return None, "no_hit"
    top = arr[0]["bitscore"]
    tied = [x for x in arr if abs(x["bitscore"] - top) < 1e-6]
    if len(tied) != 1:
        return None, "tied_best_hit"
    return tied[0], "unique_best_hit"


def split_multi(s: str) -> list[str]:
    return [x.strip() for x in re.split(r"[;,|]", s or "") if x.strip()]


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("rel606-proteins", "k12-proteins", "rel606-gff", "k12-gff",
                "regulator-gene", "annotations", "forecast-rows", "output"):
        ap.add_argument("--" + arg, required=True, type=Path)
    ap.add_argument("--blast-bin", type=Path, default=Path.home() / "opt/ncbi-blast/bin")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    blastp = args.blast_bin / "blastp"
    makeblastdb = args.blast_bin / "makeblastdb"
    if not blastp.exists() or not makeblastdb.exists():
        raise FileNotFoundError(f"Expected blastp and makeblastdb under {args.blast_bin}")

    k12_meta = gff_protein_map(args.k12_gff)
    rel_meta = gff_protein_map(args.rel606_gff)
    k12_ids, rel_ids = fasta_ids(args.k12_proteins), fasta_ids(args.rel606_proteins)
    # Create explicit uncompressed FASTAs; .faa.gz should not be passed
    # directly to makeblastdb or blastp.
    rel_fasta = ensure_plain_fasta(args.rel606_proteins, out / "REL606_protein.faa")
    k12_fasta = ensure_plain_fasta(args.k12_proteins, out / "K12_MG1655_protein.faa")
    k12_genes = defaultdict(set)
    for pid, m in k12_meta.items():
        if pid in k12_ids and m["gene"]:
            k12_genes[m["gene"].casefold()].add(pid)

    db_rel, db_k12 = out / "blastdb_rel606", out / "blastdb_k12"
    for old in out.glob("blastdb_rel606.*"):
        old.unlink()
    for old in out.glob("blastdb_k12.*"):
        old.unlink()
    run([str(makeblastdb), "-in", str(rel_fasta), "-dbtype", "prot", "-parse_seqids", "-out", str(db_rel)])
    run([str(makeblastdb), "-in", str(k12_fasta), "-dbtype", "prot", "-parse_seqids", "-out", str(db_k12)])
    fmt = "6 qseqid sseqid pident length qlen slen evalue bitscore"
    kq = out / "k12_vs_rel606.tsv"
    rq = out / "rel606_vs_k12.tsv"
    kq.unlink(missing_ok=True)
    rq.unlink(missing_ok=True)
    run([str(blastp), "-query", str(k12_fasta), "-db", str(db_rel), "-out", str(kq), "-outfmt", fmt,
         "-max_target_seqs", "20", "-max_hsps", "1", "-evalue", "1e-5", "-num_threads", str(args.threads)])
    run([str(blastp), "-query", str(rel_fasta), "-db", str(db_k12), "-out", str(rq), "-outfmt", fmt,
         "-max_target_seqs", "20", "-max_hsps", "1", "-evalue", "1e-5", "-num_threads", str(args.threads)])
    forward, reverse = blast_hits(kq), blast_hits(rq)

    rbh = {}
    rbh_rows = []
    for kp in sorted(k12_ids & set(k12_meta)):
        h, status = unique_best(forward, kp)
        if h is None:
            continue
        back, back_status = unique_best(reverse, h["subject"])
        if back is None or back["subject"] != kp:
            continue
        rm = rel_meta.get(h["subject"], {})
        km = k12_meta.get(kp, {})
        qcov, scov = h["length"] / max(1, h["qlen"]), h["length"] / max(1, h["slen"])
        rbh[kp] = h["subject"]
        rbh_rows.append({"k12_protein_id": kp, "k12_gene": km.get("gene", ""), "k12_locus_tag": km.get("locus_tag", ""),
                         "rel606_protein_id": h["subject"], "rel606_gene": rm.get("gene", ""),
                         "rel606_locus_tag": rm.get("locus_tag", ""), "percent_identity": h["pident"],
                         "alignment_length": h["length"], "k12_coverage": round(qcov, 4), "rel606_coverage": round(scov, 4),
                         "evalue": h["evalue"], "bitscore": h["bitscore"]})
    write_csv(out / "reciprocal_best_hits.csv", rbh_rows,
              ["k12_protein_id", "k12_gene", "k12_locus_tag", "rel606_protein_id", "rel606_gene", "rel606_locus_tag",
               "percent_identity", "alignment_length", "k12_coverage", "rel606_coverage", "evalue", "bitscore"])

    # Build RegulonDB K-12 gene symbol -> reciprocal-hit REL606 locus map.
    k12_gene_to_rel = defaultdict(set)
    for gene, pids in k12_genes.items():
        for pid in pids:
            rel_pid = rbh.get(pid)
            if rel_pid and rel_meta.get(rel_pid, {}).get("locus_tag"):
                k12_gene_to_rel[gene].add(rel_meta[rel_pid]["locus_tag"])

    variant_loci = defaultdict(set)
    locus_to_variants = defaultdict(set)
    with args.annotations.open("r", encoding="utf-8-sig", newline="") as fh:
        rd = csv.DictReader(fh)
        for row in rd:
            vid = (row.get("variant_id") or "").strip()
            for locus in split_multi(row.get("locus_tags", "")):
                if vid and locus:
                    variant_loci[vid].add(locus)
                    locus_to_variants[locus].add(vid)

    fh, rd = find_header(args.regulator_gene,
        {"regulatorid", "regulatorgenename", "regulatedgeneid", "regulatedgenename", "function", "confidencelevel"})
    edges = []
    with fh:
        for row in rd:
            rid, tid = val(row, "regulatorId"), val(row, "regulatedGeneId")
            if not rid.startswith("RDBECOLIC") or not tid.startswith("RDBECOLIGN"):
                continue
            rg_field, regulator_entity = val(row, "RegulatorGeneName"), val(row, "regulatorName")
            tg = val(row, "regulatedGeneName")
            # NetworkRegulatorGene often leaves RegulatorGeneName blank for
            # regulator entities. Many TF entity names (e.g. GadW) are also
            # the K-12 gene symbol, so use that only when it exactly exists
            # in the K-12 GFF gene-symbol map. Non-gene entities (e.g. ppGpp)
            # remain unmapped rather than being guessed.
            rg = rg_field or (regulator_entity if regulator_entity.casefold() in k12_gene_to_rel else "")
            regulator_source = "RegulatorGeneName" if rg_field else ("regulatorName_exact_gene_symbol" if rg else "unmapped_non_gene_or_alias")
            rl = sorted(k12_gene_to_rel.get(rg.casefold(), set())) if rg else []
            tl = sorted(k12_gene_to_rel.get(tg.casefold(), set())) if tg else []
            rv = sorted({v for l in rl for v in locus_to_variants.get(l, set())})
            tv = sorted({v for l in tl for v in locus_to_variants.get(l, set())})
            edges.append({"regulator_entity": regulator_entity, "regulator_gene_symbol_used": rg,
                          "regulator_mapping_source": regulator_source,
                          "regulator_rel606_loci": ";".join(rl),
                          "regulator_variant_count": len(rv), "regulator_variant_ids": ";".join(rv),
                          "target_k12": tg, "target_rel606_loci": ";".join(tl),
                          "target_variant_count": len(tv), "target_variant_ids": ";".join(tv),
                          "function": val(row, "function"), "confidence_level": val(row, "confidenceLevel"),
                          "regulator_mapped": int(bool(rl)), "target_mapped": int(bool(tl)),
                          "both_mapped": int(bool(rl) and bool(tl)),
                          "regulator_mutated": int(bool(rv)), "target_mutated": int(bool(tv))})
    write_csv(out / "regulator_gene_edges_rel606.csv", edges, list(edges[0]) if edges else
              ["regulator_entity", "regulator_gene_symbol_used", "regulator_mapping_source",
               "regulator_rel606_loci", "target_k12", "target_rel606_loci", "function", "confidence_level"])

    roles = defaultdict(set)
    for e in edges:
        for locus in split_multi(e.get("regulator_rel606_loci", "")):
            roles[locus].add("regulator")
        for locus in split_multi(e.get("target_rel606_loci", "")):
            roles[locus].add("target")
    row_counts = Counter()
    uniq_variants = defaultdict(set)
    total_forecast = 0
    with args.forecast_rows.open("r", encoding="utf-8-sig", newline="") as fh:
        rd = csv.DictReader(fh)
        for row in rd:
            vid = (row.get("evo2_variant_id") or row.get("variant_id") or "").strip()
            if not vid:
                continue
            total_forecast += 1
            vroles = set().union(*(roles.get(l, set()) for l in variant_loci.get(vid, set())))
            if not vroles:
                row_counts["no_mapped_network_gene_hit"] += 1
                continue
            row_counts["at_least_one_mapped_network_gene_hit"] += 1
            uniq_variants["at_least_one_mapped_network_gene_hit"].add(vid)
            for role in sorted(vroles):
                row_counts[role + "_gene_hit"] += 1
                uniq_variants[role + "_gene_hit"].add(vid)
            if vroles == {"regulator", "target"}:
                row_counts["both_roles_hit"] += 1
                uniq_variants["both_roles_hit"].add(vid)

    status_counts = Counter()
    for e in edges:
        status_counts["both_endpoints_mapped" if e["both_mapped"] else
                      "regulator_only_mapped" if e["regulator_mapped"] else
                      "target_only_mapped" if e["target_mapped"] else "neither_mapped"] += 1
    report = {
        "status": "REL606_REGULONDB_RBH_COVERAGE_AUDIT",
        "orthology_method": "Reciprocal unique best BLASTP hit; candidate orthology only, not curated orthology.",
        "blastp_version": subprocess.check_output([str(blastp), "-version"], text=True).splitlines()[0],
        "inputs": {"rel606_proteins": str(args.rel606_proteins), "k12_proteins": str(args.k12_proteins),
                   "rel606_gff": str(args.rel606_gff), "k12_gff": str(args.k12_gff),
                   "regulator_gene": str(args.regulator_gene), "annotations": str(args.annotations),
                   "forecast_rows": str(args.forecast_rows)},
        "protein_counts": {"rel606_fasta_ids": len(rel_ids), "k12_fasta_ids": len(k12_ids),
                           "rel606_gff_proteins": len(rel_meta), "k12_gff_proteins": len(k12_meta),
                           "reciprocal_best_hit_pairs": len(rbh_rows)},
        "regulator_gene_edge_counts": {"rows": len(edges), "mapping_status": dict(status_counts),
            "edges_with_regulator_mutation": sum(e["regulator_mutated"] for e in edges),
            "edges_with_target_mutation": sum(e["target_mutated"] for e in edges),
            "edges_with_both_endpoint_mutations": sum(e["regulator_mutated"] and e["target_mutated"] for e in edges)},
        "forecast_row_coverage": {"rows": total_forecast, "rows_by_role": dict(row_counts),
                                  "unique_variants_by_role": {k: len(v) for k, v in uniq_variants.items()}},
        "limitations": ["RBH can miss one-to-many orthologs and can confuse paralogs.",
                        "No TF binding-site coordinate lift-over or cis-site overlap was performed.",
                        "RegulonDB edges remain K-12-derived; orthology transfer does not experimentally validate REL606 regulation.",
                        "Variant coverage uses locus tags from the LTEE annotation bundle."],
        "outputs": ["reciprocal_best_hits.csv", "regulator_gene_edges_rel606.csv", "report.json"]}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
