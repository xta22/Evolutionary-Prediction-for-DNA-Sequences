#!/usr/bin/env python3
"""Prepare previous/cutoff clone SNP states for the C7X temporal-pair test.

Reads only sampled clone .gd files at the previous and cutoff snapshots. It
exports carrier states for the SNP candidates already listed in the C7X
variant_index.csv. No target-generation clone data is read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_column(fields: list[str], requested: str | None, candidates: tuple[str, ...], label: str) -> str:
    if requested:
        if requested not in fields:
            raise ValueError(f"Manifest column {requested!r} for {label} not found. Columns: {fields}")
        return requested
    lower = {name.lower(): name for name in fields}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    raise ValueError(f"Could not infer manifest {label} column. Columns: {fields}; pass its --manifest-{label}-column")


def parse_generation(value: str) -> int:
    match = re.search(r"\d+", value.replace(",", ""))
    if not match:
        raise ValueError(f"Cannot read generation number from {value!r}")
    return int(match.group(0))


def normalize_clone(name: str) -> str:
    return name.strip().replace("_30K_", "_")


def find_gd_files(gd_dir: Path) -> dict[str, Path]:
    matches: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(gd_dir.rglob("*.gd")):
        matches[normalize_clone(path.stem)].append(path)
    duplicate = {k: v for k, v in matches.items() if len(v) > 1}
    if duplicate:
        example = {k: [str(p) for p in v] for k, v in list(duplicate.items())[:10]}
        raise ValueError(f"Ambiguous .gd clone aliases after normalization: {example}")
    return {k: v[0] for k, v in matches.items()}


def read_snp_calls(path: Path) -> dict[tuple[str, int], str]:
    """Read breseq GD SNP rows: type, id, parent_ids, seq_id, position, new_seq."""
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
                raise ValueError(f"Malformed SNP row at {path}:{line_no}")
            try:
                position = int(fields[4])
            except ValueError as exc:
                raise ValueError(f"Invalid SNP position at {path}:{line_no}: {fields[4]!r}") from exc
            alt = fields[5].upper()
            if len(alt) != 1 or alt not in "ACGTN":
                raise ValueError(f"Unexpected SNP new_seq at {path}:{line_no}: {alt!r}")
            calls[(fields[3], position)] = alt
    return calls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="C7X bundle directory")
    parser.add_argument("--manifest", type=Path, required=True, help="Observed clone manifest CSV")
    parser.add_argument("--gd-dir", type=Path, required=True, help="Curated clone .gd directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-population-column")
    parser.add_argument("--manifest-generation-column")
    parser.add_argument("--manifest-clone-column")
    args = parser.parse_args()

    input_dir = args.input_dir.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    gd_dir = args.gd_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    forecast_path = input_dir / "forecast_rows.csv"
    index_path = input_dir / "variant_index.csv"
    for path in (forecast_path, index_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not gd_dir.is_dir():
        raise NotADirectoryError(gd_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory must be absent or empty: {output_dir}")

    forecast = read_csv(forecast_path)
    index_rows = read_csv(index_path)
    manifest = read_csv(manifest_path)
    if not forecast or not index_rows or not manifest:
        raise ValueError("forecast_rows.csv, variant_index.csv, and manifest must be nonempty")

    mf = list(manifest[0])
    pop_col = resolve_column(mf, args.manifest_population_column,
                             ("population", "population_name", "pop"), "population")
    gen_col = resolve_column(mf, args.manifest_generation_column,
                             ("generation", "generations", "generation_number", "gen"), "generation")
    clone_col = resolve_column(mf, args.manifest_clone_column,
                               ("canonical_clone_id", "clone_id", "canonical_id", "clone", "sample_id"), "clone")

    needed_forecast = {"population", "previous_generation", "cutoff_generation", "target_generation", "evo2_variant_id"}
    if needed_forecast - set(forecast[0]):
        raise ValueError(f"forecast_rows.csv missing: {sorted(needed_forecast - set(forecast[0]))}")
    needed_index = {"variant_id", "population", "cutoff_generation", "target_generation", "clone_id",
                    "sequence_id", "position_1based", "alternate_allele"}
    if needed_index - set(index_rows[0]):
        raise ValueError(f"variant_index.csv missing: {sorted(needed_index - set(index_rows[0]))}")

    # Fold key is population + previous snapshot + cutoff snapshot + forecast target.
    fold_rows: dict[tuple[str, int, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in forecast:
        key = (row["population"].strip(), int(row["previous_generation"]),
               int(row["cutoff_generation"]), int(row["target_generation"]))
        fold_rows[key].append(row)

    variants_by_cutoff: dict[tuple[str, int, int], dict[str, dict[str, object]]] = defaultdict(dict)
    cutoff_clones: dict[tuple[str, int, int], set[str]] = defaultdict(set)
    for row in index_rows:
        key = (row["population"].strip(), int(row["cutoff_generation"]), int(row["target_generation"]))
        var = row["variant_id"].strip()
        meta = {
            "sequence_id": row["sequence_id"].strip(),
            "position_1based": int(row["position_1based"]),
            "reference_allele": row.get("reference_allele", "").strip().upper(),
            "alternate_allele": row["alternate_allele"].strip().upper(),
        }
        previous = variants_by_cutoff[key].get(var)
        if previous is not None and previous != meta:
            raise ValueError(f"Conflicting metadata for variant {var} in cutoff key {key}")
        variants_by_cutoff[key][var] = meta
        cutoff_clones[key].add(row["clone_id"].strip())

    # Manifest lists sampled clones at each population-generation snapshot.
    manifest_clones: dict[tuple[str, int], set[str]] = defaultdict(set)
    for row in manifest:
        pop = row[pop_col].strip()
        gen = parse_generation(row[gen_col])
        clone = row[clone_col].strip()
        if pop and clone:
            manifest_clones[(pop, gen)].add(clone)

    snapshot_requests: dict[tuple[str, int, int, int], dict[str, set[str]]] = {}
    variant_requests: dict[tuple[str, int, int, int], set[str]] = {}
    metadata_by_fold: dict[tuple[str, int, int, int], dict[str, dict[str, object]]] = {}
    for fold, rows in fold_rows.items():
        pop, previous_gen, cutoff_gen, target_gen = fold
        cutoff_key = (pop, cutoff_gen, target_gen)
        if cutoff_key not in variants_by_cutoff:
            raise ValueError(f"No variant-index contexts for fold {fold}")
        variant_ids = {r["evo2_variant_id"].strip() for r in rows}
        indexed = variants_by_cutoff[cutoff_key]
        missing_variants = variant_ids - set(indexed)
        if missing_variants:
            raise ValueError(f"Missing variant-index metadata for {fold}: {sorted(missing_variants)[:10]}")
        prev_clones = manifest_clones.get((pop, previous_gen), set())
        cut_clones = cutoff_clones[cutoff_key]
        if not prev_clones:
            raise ValueError(f"No manifest clones for previous snapshot {(pop, previous_gen)}")
        if not cut_clones:
            raise ValueError(f"No cutoff clones in variant index for {cutoff_key}")
        snapshot_requests[fold] = {"previous": set(prev_clones), "cutoff": set(cut_clones)}
        variant_requests[fold] = variant_ids
        metadata_by_fold[fold] = {var: indexed[var] for var in variant_ids}

    gd_lookup = find_gd_files(gd_dir)
    requested_clones = sorted({clone for roles in snapshot_requests.values() for clones in roles.values() for clone in clones})
    missing_gd = [clone for clone in requested_clones if normalize_clone(clone) not in gd_lookup]
    if missing_gd:
        raise FileNotFoundError(f"No .gd files for {len(missing_gd)} requested snapshot clones; examples: {missing_gd[:20]}")
    calls_by_clone: dict[str, dict[tuple[str, int], str]] = {}
    used_gd: set[Path] = set()
    for clone in requested_clones:
        gd_path = gd_lookup[normalize_clone(clone)]
        used_gd.add(gd_path)
        calls_by_clone[clone] = read_snp_calls(gd_path)

    output_rows: list[dict[str, object]] = []
    n_records_expected = 0
    for fold, roles in snapshot_requests.items():
        pop, previous_gen, cutoff_gen, target_gen = fold
        variants = sorted(variant_requests[fold])
        for role, generation in (("previous", previous_gen), ("cutoff", cutoff_gen)):
            clones = sorted(roles[role])
            n_records_expected += len(clones) * len(variants)
            for clone in clones:
                calls = calls_by_clone[clone]
                for var in variants:
                    meta = metadata_by_fold[fold][var]
                    alt = str(meta["alternate_allele"])
                    if len(alt) != 1 or alt not in "ACGT":
                        raise ValueError(f"Invalid alternate allele for {var}: {alt!r}")
                    present = int(calls.get((str(meta["sequence_id"]), int(meta["position_1based"]))) == alt)
                    output_rows.append({
                        "population": pop,
                        "previous_generation": previous_gen,
                        "cutoff_generation": cutoff_gen,
                        "target_generation": target_gen,
                        "snapshot_role": role,
                        "snapshot_generation": generation,
                        "clone_id": clone,
                        "variant_id": var,
                        "sequence_id": meta["sequence_id"],
                        "position_1based": meta["position_1based"],
                        "reference_allele": meta["reference_allele"],
                        "alternate_allele": alt,
                        "alt_present": present,
                        "n_clones_in_snapshot": len(clones),
                    })
    if len(output_rows) != n_records_expected:
        raise RuntimeError("Unexpected genotype row count")

    output_dir.mkdir(parents=True, exist_ok=True)
    genotype_path = output_dir / "temporal_clone_variant_genotypes.csv"
    write_csv(genotype_path, output_rows, [
        "population", "previous_generation", "cutoff_generation", "target_generation",
        "snapshot_role", "snapshot_generation", "clone_id", "variant_id", "sequence_id",
        "position_1based", "reference_allele", "alternate_allele", "alt_present",
        "n_clones_in_snapshot",
    ])
    report = {
        "status": "PREVIOUS_AND_CUTOFF_CLONE_SNP_GENOTYPES_EXPORTED",
        "n_forecast_rows": len(forecast),
        "n_folds": len(fold_rows),
        "n_unique_requested_clones": len(requested_clones),
        "n_previous_clone_snapshots": sum(len(v["previous"]) > 0 for v in snapshot_requests.values()),
        "n_cutoff_clone_snapshots": sum(len(v["cutoff"]) > 0 for v in snapshot_requests.values()),
        "n_genotype_rows": len(output_rows),
        "manifest_columns_used": {"population": pop_col, "generation": gen_col, "clone": clone_col},
        "inputs_sha256": {
            "forecast_rows": sha256_file(forecast_path),
            "variant_index": sha256_file(index_path),
            "manifest": sha256_file(manifest_path),
            "matched_gd_files": {p.name: sha256_file(p) for p in sorted(used_gd)},
        },
        "output_sha256": sha256_file(genotype_path),
        "notes": [
            "Only previous and cutoff snapshot clones are read; target clones are never opened.",
            "Only candidate SNPs from the cutoff-only forecast rows are included.",
            "The resulting states describe sampled clones at snapshots; clones are not treated as ancestor-descendant chains.",
            "Only SNPs are included; indels and structural variants are omitted.",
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
