#!/usr/bin/env python3
"""Build a first, descriptive LTEE fixed-horizon SNP-frequency baseline.

For each temporally guarded population fold, candidate (site, alternate-allele)
pairs are defined from cutoff clones only. The baseline predicts that each
cutoff allele frequency persists unchanged to the target generation. This
script does not fit a model, tune on calibration data, or use Evo2 embeddings.

GenomeDiff clone files are interpreted as cumulative differences from REL606:
an SNP allele absent from a clone's GD file is treated as reference at that
site. Only SNP records are included; indels and structural variants are not.
"""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames=None):
    if not rows:
        if fieldnames:
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
        else:
            path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def first_value(row, names):
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def split_ids(value):
    return [item.strip() for item in str(value or "").split(";") if item.strip()]


def load_manifest(path, gd_dir):
    """Map clone identifiers (including available canonical IDs) to GD files."""
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"Clone manifest is empty: {path}")
    lookup = {}
    for row in rows:
        clone = first_value(row, ("clone_id", "canonical_clone_id", "canonical_id", "clone"))
        canonical = first_value(row, ("canonical_clone_id", "canonical_id", "clone_id", "clone"))
        gd_raw = first_value(row, ("gd_path", "genome_diff_path", "path"))
        candidates = []
        if gd_raw:
            candidates.append(Path(gd_raw).expanduser())
        for identifier in dict.fromkeys((clone, canonical)):
            if identifier:
                candidates.append(gd_dir / f"{identifier}.gd")
        resolved = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
        if resolved is None:
            continue
        for identifier in (clone, canonical):
            if identifier:
                prior = lookup.get(identifier)
                if prior is not None and prior != resolved:
                    raise ValueError(f"Manifest maps {identifier!r} to multiple GD files")
                lookup[identifier] = resolved
    return lookup


def resolve_gd(clone_id, manifest_map, gd_dir):
    path = manifest_map.get(clone_id)
    if path is None:
        fallback = (gd_dir / f"{clone_id}.gd").resolve()
        if fallback.is_file():
            path = fallback
    if path is None or not path.is_file():
        raise FileNotFoundError(
            f"No GD file resolved for clone {clone_id!r}; check manifest paths and --gd-dir"
        )
    return path


def read_snp_calls(path):
    """Return {(seq_id, 1-based position): alternate_base} from a GD file."""
    calls = {}
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        for line_number, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 6 or fields[0].strip().upper() != "SNP":
                continue
            seq_id = fields[3].strip()
            try:
                position = int(fields[4])
            except ValueError:
                continue
            allele = fields[5].strip().upper()
            if not seq_id or position < 1 or allele not in {"A", "C", "G", "T"}:
                continue
            key = (seq_id, position)
            prior = calls.get(key)
            if prior is not None and prior != allele:
                raise ValueError(
                    f"Conflicting SNP alleles in {path}:{line_number} at {seq_id}:{position}"
                )
            calls[key] = allele
    return calls


def safe_mean(values):
    return sum(values) / len(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=Path, required=True,
                        help="Temporally guarded fold CSV from Stage 4.2C.7H")
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Observed clone manifest CSV")
    parser.add_argument("--gd-dir", type=Path, required=True,
                        help="Directory containing curated clone .gd files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    folds_path = args.folds.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    gd_dir = args.gd_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    for path in (folds_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not gd_dir.is_dir():
        raise NotADirectoryError(gd_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty or absent: {output}")

    fold_rows = read_csv(folds_path)
    if not fold_rows:
        raise ValueError(f"No fold rows in {folds_path}")
    manifest_map = load_manifest(manifest_path, gd_dir)

    call_cache = {}
    candidate_rows = []
    fold_metric_rows = []
    used_gd = set()
    excluded_fold_rows = []
    seen_fold_keys = set()

    for fold_index, row in enumerate(fold_rows, 1):
        population = first_value(row, ("population",))
        cutoff = int(first_value(row, ("cutoff_generation",)))
        target = int(first_value(row, ("target_generation",)))
        split = first_value(row, ("split", "provisional_split", "band"))
        input_ids = split_ids(first_value(row, ("cutoff_clone_ids", "input_clone_ids")))
        target_ids = split_ids(first_value(row, ("target_clone_ids",)))
        eligible_text = first_value(row, ("eligible_by_min_clone_counts", "eligible"))
        if eligible_text and eligible_text.lower() not in {"true", "1", "yes"}:
            excluded_fold_rows.append({
                "population": population,
                "cutoff_generation": cutoff,
                "target_generation": target,
                "split": split,
                "reason": "fold marked ineligible in source inventory",
            })
            continue
        if not population or not split or not input_ids or not target_ids:
            raise ValueError(
                "Fold CSV must provide population, split, cutoff_clone_ids, and target_clone_ids; "
                f"row {fold_index} has incomplete fields"
            )
        if target <= cutoff:
            raise ValueError(f"Non-forward forecast in fold row {fold_index}: {cutoff} -> {target}")
        fold_key = (population, cutoff, target)
        if fold_key in seen_fold_keys:
            raise ValueError(f"Duplicate fold: {fold_key}")
        seen_fold_keys.add(fold_key)
        if len(input_ids) < 2 or len(target_ids) < 2:
            raise ValueError(f"Fold {fold_key} has fewer than two clones at an endpoint")

        input_calls = {}
        target_calls = {}
        for clone_id in dict.fromkeys(input_ids + target_ids):
            path = resolve_gd(clone_id, manifest_map, gd_dir)
            used_gd.add(path)
            if path not in call_cache:
                call_cache[path] = read_snp_calls(path)
            calls = call_cache[path]
            if clone_id in input_ids:
                input_calls[clone_id] = calls
            if clone_id in target_ids:
                target_calls[clone_id] = calls

        # Candidate alleles come only from cutoff clones, never from target data.
        alleles_by_site = defaultdict(set)
        for calls in input_calls.values():
            for site, allele in calls.items():
                alleles_by_site[site].add(allele)

        fold_freq_errors = []
        fold_brier = []
        fold_log_loss = []
        for (seq_id, position), alleles in sorted(alleles_by_site.items()):
            for allele in sorted(alleles):
                p_cutoff = sum(calls.get((seq_id, position)) == allele
                               for calls in input_calls.values()) / len(input_calls)
                target_present = [
                    int(calls.get((seq_id, position)) == allele)
                    for calls in target_calls.values()
                ]
                p_target = sum(target_present) / len(target_present)
                fold_freq_errors.append(abs(p_cutoff - p_target))
                clipped_p = min(max(p_cutoff, 1e-6), 1 - 1e-6)
                for observed in target_present:
                    fold_brier.append((p_cutoff - observed) ** 2)
                    fold_log_loss.append(-math.log(clipped_p if observed else 1 - clipped_p))
                candidate_rows.append({
                    "population": population,
                    "split": split,
                    "cutoff_generation": cutoff,
                    "target_generation": target,
                    "horizon_generations": target - cutoff,
                    "sequence_id": seq_id,
                    "position_1based": position,
                    "cutoff_allele": allele,
                    "cutoff_frequency": p_cutoff,
                    "target_frequency": p_target,
                    "frequency_persistence_prediction": p_cutoff,
                    "absolute_frequency_error": abs(p_cutoff - p_target),
                    "n_cutoff_clones": len(input_calls),
                    "n_target_clones": len(target_calls),
                })

        fold_metric_rows.append({
            "population": population,
            "split": split,
            "cutoff_generation": cutoff,
            "target_generation": target,
            "horizon_generations": target - cutoff,
            "n_cutoff_clones": len(input_calls),
            "n_target_clones": len(target_calls),
            "n_cutoff_candidate_site_alleles": len(fold_freq_errors),
            "mean_absolute_frequency_error": safe_mean(fold_freq_errors),
            "target_clone_brier": safe_mean(fold_brier),
            "target_clone_log_loss": safe_mean(fold_log_loss),
        })

    by_split = defaultdict(list)
    for row in fold_metric_rows:
        by_split[row["split"]].append(row)
    summary_rows = []
    for split, rows in sorted(by_split.items()):
        per_population = defaultdict(list)
        for row in rows:
            per_population[row["population"]].append(row)
        population_mae = [safe_mean([r["mean_absolute_frequency_error"] for r in group if r["mean_absolute_frequency_error"] is not None])
                          for group in per_population.values()]
        population_brier = [safe_mean([r["target_clone_brier"] for r in group if r["target_clone_brier"] is not None])
                            for group in per_population.values()]
        population_log_loss = [safe_mean([r["target_clone_log_loss"] for r in group if r["target_clone_log_loss"] is not None])
                               for group in per_population.values()]
        summary_rows.append({
            "split": split,
            "n_population_clusters": len(per_population),
            "n_population_time_folds": len(rows),
            "n_candidate_site_allele_rows": sum(r["n_cutoff_candidate_site_alleles"] for r in rows),
            "population_macro_mean_frequency_mae": safe_mean([x for x in population_mae if x is not None]),
            "population_macro_mean_target_clone_brier": safe_mean([x for x in population_brier if x is not None]),
            "population_macro_mean_target_clone_log_loss": safe_mean([x for x in population_log_loss if x is not None]),
        })

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "snp_frequency_rows.csv", candidate_rows)
    write_csv(output / "fold_baseline_metrics.csv", fold_metric_rows)
    write_csv(output / "split_baseline_summary.csv", summary_rows)
    write_csv(output / "excluded_folds.csv", excluded_fold_rows)
    report = {
        "status": "EXPLORATORY_LTEE_FREQUENCY_PERSISTENCE_BASELINE",
        "method": "predict each cutoff-observed SNP alternate-allele frequency unchanged at the target",
        "candidate_definition": "(sequence_id, position, alternate allele) observed in cutoff clones only",
        "genotype_interpretation": "SNP absent from a clone GenomeDiff is treated as reference at that site",
        "variant_scope": "SNP only; indels, structural variants, and mutations first observed after cutoff are not scored",
        "n_fold_rows_scored": len(fold_metric_rows),
        "n_candidate_site_allele_rows": len(candidate_rows),
        "n_unique_population_clusters": len({r["population"] for r in fold_metric_rows}),
        "n_unique_gd_files_read": len(used_gd),
        "folds_sha256": sha256_file(folds_path),
        "manifest_sha256": sha256_file(manifest_path),
        "split_summary": summary_rows,
        "outputs": [
            "snp_frequency_rows.csv",
            "fold_baseline_metrics.csv",
            "split_baseline_summary.csv",
            "excluded_folds.csv",
            "report.json",
        ],
        "interpretation_notes": [
            "This is a fixed, non-fitted persistence baseline; confirmation rows are not used for parameter selection.",
            "Candidate alleles are selected from cutoff genotypes only, avoiding future-label-based locus selection.",
            "Metrics are descriptive: variants and clone observations within a population are correlated.",
            "The effective population-level cluster count is small; do not treat site-allele rows as independent replicates.",
            "This does not test Evo2 or establish biological predictive value beyond the sampled populations.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
