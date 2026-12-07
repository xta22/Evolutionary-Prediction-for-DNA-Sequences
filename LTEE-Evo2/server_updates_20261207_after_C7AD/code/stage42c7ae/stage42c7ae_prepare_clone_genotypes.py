#!/usr/bin/env python3
"""Export cutoff-clone SNP carrier states for the C7X LTEE bundle.

This is the CPU-only preparation step for an LTEE mutation co-occurrence test.
It reads the clone IDs and focal SNPs from C7X variant_index.csv, matches each
clone to a curated breseq GenomeDiff (.gd) file, and writes one row per
clone-by-focal-SNP context with an explicit 0/1 alternate-allele state.

Only SNP records are used. Indels and structural variants are not represented
in this output. No target-generation clone files are opened.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_clone_name(name: str) -> str:
    # The clone audit documented aliases such as
    # Ara-2_30000gen_30K_11832 -> Ara-2_30000gen_11832.
    return name.replace("_30K_", "_")


def find_gd_files(gd_dir: Path) -> dict[str, Path]:
    by_clone: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(gd_dir.rglob("*.gd")):
        by_clone[normalized_clone_name(path.stem)].append(path)
    ambiguous = {clone: paths for clone, paths in by_clone.items() if len(paths) > 1}
    if ambiguous:
        details = "; ".join(f"{key}: {[str(p) for p in paths]}" for key, paths in ambiguous.items())
        raise ValueError(f"Multiple .gd files map to the same normalized clone ID: {details}")
    return {clone: paths[0] for clone, paths in by_clone.items()}


def read_snp_calls(path: Path) -> dict[tuple[str, int], str]:
    """Read final SNP alleles from standard tab-delimited breseq GD rows.

    GenomeDiff SNP columns are: type, id, parent_ids, seq_id, position,
    new_seq. Position is 1-based. If a file contains more than one SNP call
    at the same position, the last listed call is retained.
    """
    calls: dict[tuple[str, int], str] = {}
    with path.open(encoding="utf-8-sig") as handle:
        for line_no, raw in enumerate(handle, 1):
            line = raw.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if fields[0] != "SNP":
                continue
            if len(fields) < 6:
                raise ValueError(f"Malformed SNP row in {path}:{line_no}: {line!r}")
            seq_id = fields[3]
            try:
                position = int(fields[4])
            except ValueError as exc:
                raise ValueError(f"Invalid SNP position in {path}:{line_no}: {fields[4]!r}") from exc
            new_seq = fields[5].upper()
            if len(new_seq) != 1 or new_seq not in "ACGTN":
                # Multi-base substitutions belong to SUB, not SNP.
                raise ValueError(f"Unexpected SNP new_seq in {path}:{line_no}: {new_seq!r}")
            calls[(seq_id, position)] = new_seq
    return calls


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="C7X input bundle containing variant_index.csv")
    parser.add_argument("--gd-dir", type=Path, required=True,
                        help="Curated LTEE clone .gd directory; use cutoff clones only")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    input_dir = args.input_dir.expanduser().resolve()
    gd_dir = args.gd_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    index_path = input_dir / "variant_index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(index_path)
    if not gd_dir.is_dir():
        raise NotADirectoryError(gd_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory must be absent or empty: {output_dir}")

    index_rows = read_csv(index_path)
    if not index_rows:
        raise ValueError("variant_index.csv is empty")
    required = {
        "context_id", "variant_id", "population", "cutoff_generation",
        "target_generation", "clone_id", "sequence_id", "position_1based",
        "alternate_allele",
    }
    missing = required - set(index_rows[0])
    if missing:
        raise ValueError(f"variant_index.csv missing columns: {sorted(missing)}")

    gd_lookup = find_gd_files(gd_dir)
    clone_ids = sorted({row["clone_id"].strip() for row in index_rows})
    missing_clones = [clone for clone in clone_ids if normalized_clone_name(clone) not in gd_lookup]
    if missing_clones:
        raise FileNotFoundError(
            f"No matching .gd files for {len(missing_clones)} cutoff clones; "
            f"examples: {missing_clones[:20]}"
        )

    calls_by_clone: dict[str, dict[tuple[str, int], str]] = {}
    matched_gd_paths: set[Path] = set()
    for clone in clone_ids:
        gd_path = gd_lookup[normalized_clone_name(clone)]
        matched_gd_paths.add(gd_path)
        calls_by_clone[clone] = read_snp_calls(gd_path)

    output_rows: list[dict[str, object]] = []
    seen_contexts: set[str] = set()
    for row in index_rows:
        context_id = row["context_id"].strip()
        if context_id in seen_contexts:
            raise ValueError(f"Duplicate context_id in variant_index.csv: {context_id}")
        seen_contexts.add(context_id)
        clone = row["clone_id"].strip()
        seq_id = row["sequence_id"].strip()
        position = int(row["position_1based"])
        alt = row["alternate_allele"].strip().upper()
        if len(alt) != 1 or alt not in "ACGT":
            raise ValueError(f"Not a single-base alternate allele for {context_id}: {alt!r}")
        observed_alt = calls_by_clone[clone].get((seq_id, position)) == alt
        output_rows.append({
            "context_id": context_id,
            "population": row["population"].strip(),
            "cutoff_generation": int(row["cutoff_generation"]),
            "target_generation": int(row["target_generation"]),
            "clone_id": clone,
            "variant_id": row["variant_id"].strip(),
            "sequence_id": seq_id,
            "position_1based": position,
            "reference_allele": row.get("reference_allele", "").strip().upper(),
            "alternate_allele": alt,
            "alt_present": int(observed_alt),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    genotypes_path = output_dir / "cutoff_clone_variant_genotypes.csv"
    write_csv(genotypes_path, output_rows, [
        "context_id", "population", "cutoff_generation", "target_generation",
        "clone_id", "variant_id", "sequence_id", "position_1based",
        "reference_allele", "alternate_allele", "alt_present",
    ])

    n_alt = sum(int(row["alt_present"]) for row in output_rows)
    report = {
        "status": "CUTOFF_CLONE_SNP_GENOTYPES_EXPORTED",
        "n_variant_context_rows": len(output_rows),
        "n_unique_cutoff_clones": len(clone_ids),
        "n_matched_gd_files": len(matched_gd_paths),
        "n_alternate_allele_calls": n_alt,
        "n_reference_or_other_calls": len(output_rows) - n_alt,
        "inputs_sha256": {
            "variant_index": sha256_file(index_path),
            "matched_gd_files": {
                path.name: sha256_file(path) for path in sorted(matched_gd_paths)
            },
        },
        "output_sha256": sha256_file(genotypes_path),
        "notes": [
            "Rows are limited to cutoff clone contexts listed by the C7X variant index.",
            "Only SNP calls are tested; indels and structural variants are omitted.",
            "This table records clone-level carrier states needed to form pairwise co-occurrence features.",
            "GD clone filenames with the documented _30K_ alias are matched after alias normalization.",
        ],
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
