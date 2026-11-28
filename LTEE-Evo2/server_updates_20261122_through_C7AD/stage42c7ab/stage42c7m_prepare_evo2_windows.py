#!/usr/bin/env python3
"""Prepare cutoff-observed SNP contexts for the frozen Evo2 LTEE LOPO pilot.

Run locally on the machine holding REL606 and the C7K history-feature table.
For each unique sequence-position-alternate-allele observed at a forecast
cutoff, write paired reference and alternate 2-kb circular windows. Labels and
fold metadata are copied separately; no target labels are used to build the
sequence windows.
"""

import argparse
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_reference(path):
    text = path.read_text(errors="replace")
    if text.lstrip().startswith(">"):  # FASTA
        chunks = []
        name = path.stem
        for line in text.splitlines():
            if line.startswith(">"):
                if chunks:
                    break
                name = line[1:].strip().split()[0]
            else:
                chunks.append(re.sub(r"\s+", "", line).upper())
        sequence = "".join(chunks)
    elif "ORIGIN" in text:  # GenBank
        origin = text.split("ORIGIN", 1)[1].split("//", 1)[0]
        sequence = "".join(re.findall(r"[ACGTNacgtn]", origin)).upper()
        match = re.search(r"^LOCUS\s+(\S+)", text, flags=re.MULTILINE)
        name = match.group(1) if match else path.stem
    else:
        sequence = "".join(text.split()).upper()
        name = path.stem
    if not sequence or set(sequence) - set("ACGTN"):
        raise ValueError(f"Could not read a valid DNA reference from {path}")
    return name, sequence


def circular_window(sequence, pos0, width):
    half = width // 2
    start = pos0 - half
    return "".join(sequence[(start + i) % len(sequence)] for i in range(width)), start % len(sequence)


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="C7K feature_rows_with_history.csv")
    parser.add_argument("--reference", type=Path, required=True,
                        help="REL606 GenBank or FASTA")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-bp", type=int, default=2048)
    args = parser.parse_args()
    source = args.input.expanduser().resolve()
    ref_path = args.reference.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_file() or not ref_path.is_file():
        raise FileNotFoundError(source if not source.is_file() else ref_path)
    if args.window_bp < 128 or args.window_bp % 2:
        raise ValueError("window-bp must be an even integer >=128")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be absent or empty: {output}")

    rows = read_csv(source)
    if not rows:
        raise ValueError(f"No feature rows in {source}")
    required = {"sequence_id", "position_1based", "cutoff_allele", "split",
                "population", "cutoff_generation", "target_generation"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"C7K table is missing columns: {sorted(missing)}")
    record_name, reference = read_reference(ref_path)

    variant_keys = sorted({
        (row["sequence_id"].strip(), int(row["position_1based"]), row["cutoff_allele"].strip().upper())
        for row in rows
    })
    variant_ids = {key: f"var{i:07d}" for i, key in enumerate(variant_keys)}
    index_rows = []
    fasta_path = output / "variant_windows.fasta"
    output.mkdir(parents=True, exist_ok=True)
    with fasta_path.open("w", encoding="ascii") as fasta:
        for seq_id, position, alt in variant_keys:
            if position < 1 or position > len(reference):
                raise ValueError(f"SNP coordinate outside reference: {seq_id}:{position}")
            if alt not in {"A", "C", "G", "T"}:
                raise ValueError(f"Unsupported alternate allele at {seq_id}:{position}: {alt}")
            ref_base = reference[position - 1]
            if ref_base not in "ACGT":
                raise ValueError(f"Reference base is ambiguous at {seq_id}:{position}: {ref_base}")
            if alt == ref_base:
                raise ValueError(f"Alternate allele equals reference at {seq_id}:{position}")
            if seq_id not in {record_name, "REL606", "REL606.6", "NC_012967.1"} and len({r["sequence_id"].strip() for r in rows}) > 1:
                raise ValueError(f"Unexpected sequence_id {seq_id!r} for single-record reference {record_name!r}")
            pos0 = position - 1
            ref_window, start0 = circular_window(reference, pos0, args.window_bp)
            alt_window = list(ref_window)
            center = args.window_bp // 2
            alt_window[center] = alt
            alt_window = "".join(alt_window)
            variant_id = variant_ids[(seq_id, position, alt)]
            fasta.write(f">{variant_id}_ref\n{ref_window}\n")
            fasta.write(f">{variant_id}_alt\n{alt_window}\n")
            index_rows.append({
                "variant_id": variant_id,
                "sequence_id": seq_id,
                "position_1based": position,
                "reference_allele": ref_base,
                "alternate_allele": alt,
                "window_start_0based_mod_genome": start0,
                "window_bp": args.window_bp,
                "reference_fasta_id": f"{variant_id}_ref",
                "alternate_fasta_id": f"{variant_id}_alt",
            })

    feature_fields = list(rows[0].keys()) + ["evo2_variant_id"]
    feature_rows = []
    for row in rows:
        key = (row["sequence_id"].strip(), int(row["position_1based"]), row["cutoff_allele"].strip().upper())
        feature_rows.append({**row, "evo2_variant_id": variant_ids[key]})
    write_csv(output / "variant_index.csv", index_rows, list(index_rows[0]))
    write_csv(output / "forecast_rows.csv", feature_rows, feature_fields)
    report = {
        "status": "EVO2_CUTOFF_SNP_WINDOW_BUNDLE_PREPARED",
        "source_feature_rows": str(source),
        "source_feature_rows_sha256": digest_file(source),
        "reference": str(ref_path),
        "reference_sha256": digest_file(ref_path),
        "reference_record_name": record_name,
        "reference_length": len(reference),
        "n_forecast_rows": len(feature_rows),
        "n_unique_cutoff_observed_snp_alleles": len(index_rows),
        "window_bp": args.window_bp,
        "files": ["variant_windows.fasta", "variant_index.csv", "forecast_rows.csv", "prepare_report.json"],
        "notes": [
            "Windows contain the REL606 reference context with the focal alternate allele substituted at its center.",
            "The embedding is an allele-context representation; it does not include other population-specific mutations.",
            "Candidate variants are drawn only from cutoff-observed alleles in the fixed fold feature table.",
            "Sequences wrap at chromosome ends, treating REL606 as circular.",
        ],
    }
    (output / "prepare_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    bundle = output.parent / f"{output.name}_transfer.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in report["files"]:
            archive.write(output / name, arcname=name)
    print(json.dumps({**report, "transfer_bundle": str(bundle)}, indent=2))


if __name__ == "__main__":
    main()
