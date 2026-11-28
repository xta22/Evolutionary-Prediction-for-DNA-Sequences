#!/usr/bin/env python3
"""Compare persistence with a train-fitted historical-frequency trend model.

Uses Stage 4.2C.7I candidate allele rows (candidate alleles are cutoff-only),
Stage 4.2C.7H temporally guarded folds, population snapshots, and clone GDs.
The model is a weighted linear regression:

  target_frequency = intercept + b1*cutoff_frequency + b2*trend_per_10k

where trend_per_10k extrapolates the frequency change between the previous
snapshot and cutoff across 10,000 generations. Coefficients are fit on train
rows, one blend with persistence is selected on calibration rows, and frozen
confirmation results are compared with the persistence baseline.
"""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path


SPLITS = ("TRAIN_CANDIDATE", "CALIBRATION_CANDIDATE", "CONFIRMATION_CANDIDATE")
BLEND_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
METRICS = ("frequency_mae", "target_clone_brier", "target_clone_log_loss")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mean(values):
    return sum(values) / len(values) if values else None


def first_value(row, names):
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def parse_ids(value):
    return [x.strip() for x in str(value or "").split(";") if x.strip()]


def load_snapshot_map(path):
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"Snapshot CSV is empty: {path}")
    required = {"population", "generation", "clone_ids"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Snapshot CSV missing columns: {sorted(missing)}")
    result = {}
    for row in rows:
        key = (row["population"].strip(), int(row["generation"]))
        ids = parse_ids(row["clone_ids"])
        if key in result:
            raise ValueError(f"Duplicate population-generation snapshot: {key}")
        result[key] = ids
    return result


def load_manifest(path, gd_dir):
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
        resolved = next((p.resolve() for p in candidates if p.is_file()), None)
        if resolved is None:
            continue
        for identifier in (clone, canonical):
            if identifier:
                previous = lookup.get(identifier)
                if previous is not None and previous != resolved:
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
        raise FileNotFoundError(f"Cannot resolve GenomeDiff for clone {clone_id!r}")
    return path


def read_snp_calls(path):
    calls = {}
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        for line_no, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 6 or fields[0].upper() != "SNP":
                continue
            seq_id = fields[3].strip()
            try:
                position = int(fields[4])
            except ValueError:
                continue
            allele = fields[5].strip().upper()
            if not seq_id or position < 1 or allele not in {"A", "C", "G", "T"}:
                continue
            site = (seq_id, position)
            if site in calls and calls[site] != allele:
                raise ValueError(f"Conflicting SNP calls in {path}:{line_no} at {site}")
            calls[site] = allele
    return calls


def solve_linear(matrix, vector):
    """Small-system Gauss-Jordan solver with partial pivoting."""
    n = len(vector)
    augmented = [list(matrix[i]) + [vector[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(augmented[r][col]))
        if abs(augmented[pivot][col]) < 1e-14:
            raise ValueError("Training design is singular; trend model cannot be fit")
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        scale = augmented[col][col]
        augmented[col] = [x / scale for x in augmented[col]]
        for row in range(n):
            if row == col:
                continue
            scale = augmented[row][col]
            augmented[row] = [a - scale * b for a, b in zip(augmented[row], augmented[col])]
    return [augmented[i][-1] for i in range(n)]


def hierarchical_weights(rows):
    folds_by_population = defaultdict(set)
    rows_per_fold = defaultdict(int)
    for row in rows:
        folds_by_population[row["population"]].add(row["fold"])
        rows_per_fold[row["fold"]] += 1
    n_populations = len(folds_by_population)
    return [
        1.0 / n_populations / len(folds_by_population[row["population"]]) / rows_per_fold[row["fold"]]
        for row in rows
    ]


def fit_model(rows):
    # Features are [intercept, cutoff frequency, historical change per 10k].
    weights = hierarchical_weights(rows)
    design = [[1.0, row["p"], row["trend_10k"]] for row in rows]
    normal = [[0.0] * 3 for _ in range(3)]
    rhs = [0.0] * 3
    for w, x, row in zip(weights, design, rows):
        for i in range(3):
            rhs[i] += w * x[i] * row["q"]
            for j in range(3):
                normal[i][j] += w * x[i] * x[j]
    # Tiny slope-only ridge protects against near-collinearity without tuning.
    normal[1][1] += 1e-8
    normal[2][2] += 1e-8
    return solve_linear(normal, rhs)


def model_prediction(row, coefficients):
    intercept, current, trend = coefficients
    return min(max(intercept + current * row["p"] + trend * row["trend_10k"], 0.0), 1.0)


def score(row, prediction):
    probability = min(max(prediction, 1e-6), 1 - 1e-6)
    target_freq = row["q"]
    return {
        "frequency_mae": abs(prediction - target_freq),
        "target_clone_brier": target_freq * (1 - prediction) ** 2 + (1 - target_freq) * prediction ** 2,
        "target_clone_log_loss": -target_freq * math.log(probability)
        - (1 - target_freq) * math.log(1 - probability),
    }


def macro_scores(rows, predictions):
    # Average site alleles within fold, folds within population, populations equally.
    by_fold = defaultdict(lambda: defaultdict(list))
    fold_population = {}
    for row, prediction in zip(rows, predictions):
        fold = row["fold"]
        fold_population[fold] = row["population"]
        base = score(row, row["p"])
        model = score(row, prediction)
        for metric in METRICS:
            by_fold[fold][f"persistence::{metric}"].append(base[metric])
            by_fold[fold][f"trend::{metric}"].append(model[metric])
    by_population = defaultdict(lambda: defaultdict(list))
    for fold, metric_lists in by_fold.items():
        pop = fold_population[fold]
        for key, values in metric_lists.items():
            by_population[pop][key].append(mean(values))
    output = {}
    for model in ("persistence", "trend"):
        for metric in METRICS:
            key = f"{model}::{metric}"
            output[key] = mean([mean(d[key]) for d in by_population.values() if d.get(key)])
    return output


def paired_population_deltas(rows, predictions):
    by_fold = defaultdict(lambda: defaultdict(list))
    fold_population = {}
    for row, prediction in zip(rows, predictions):
        fold = row["fold"]
        fold_population[fold] = row["population"]
        baseline = score(row, row["p"])
        model = score(row, prediction)
        for metric in METRICS:
            by_fold[fold][metric].append(model[metric] - baseline[metric])
    by_population = defaultdict(lambda: defaultdict(list))
    for fold, values in by_fold.items():
        pop = fold_population[fold]
        for metric, diffs in values.items():
            by_population[pop][metric].append(mean(diffs))
    return {pop: {metric: mean(v) for metric, v in values.items()}
            for pop, values in by_population.items()}


def bootstrap_ci(values, seed, replicates):
    values = list(values)
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    draws = sorted(mean([values[rng.randrange(len(values))] for _ in values])
                   for _ in range(replicates))
    return [draws[int(0.025 * replicates)], draws[min(int(0.975 * replicates), replicates - 1)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="C7I snp_frequency_rows.csv")
    parser.add_argument("--folds", type=Path, required=True,
                        help="Temporally guarded fold CSV with previous_generation")
    parser.add_argument("--snapshots", type=Path, required=True,
                        help="C7F population_snapshots.csv")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gd-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=20000)
    args = parser.parse_args()
    source = args.input.expanduser().resolve()
    folds_path = args.folds.expanduser().resolve()
    snapshots_path = args.snapshots.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    gd_dir = args.gd_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    for path in (source, folds_path, snapshots_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not gd_dir.is_dir():
        raise NotADirectoryError(gd_dir)
    if args.bootstrap_replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be absent or empty: {output}")

    raw_features = read_csv(source)
    required_input = {"population", "split", "cutoff_generation", "target_generation",
                      "sequence_id", "position_1based", "cutoff_allele",
                      "cutoff_frequency", "target_frequency", "n_target_clones"}
    if not raw_features:
        raise ValueError(f"No candidate rows in {source}")
    missing = required_input - set(raw_features[0])
    if missing:
        raise ValueError(f"C7I input missing columns: {sorted(missing)}")

    raw_folds = read_csv(folds_path)
    if not raw_folds:
        raise ValueError(f"No fold records in {folds_path}")
    required_folds = {"population", "cutoff_generation", "target_generation", "previous_generation",
                      "cutoff_clone_ids", "target_clone_ids"}
    missing_folds = required_folds - set(raw_folds[0])
    if missing_folds:
        raise ValueError(f"Fold CSV missing columns: {sorted(missing_folds)}")
    split_col = "split" if "split" in raw_folds[0] else "provisional_split"
    fold_map = {}
    for row in raw_folds:
        key = (row["population"].strip(), int(row["cutoff_generation"]), int(row["target_generation"]))
        if not row["previous_generation"].strip():
            raise ValueError(f"Fold {key} has no previous snapshot; cannot compute trend")
        fold_map[key] = {
            "previous_generation": int(row["previous_generation"]),
            "split": row.get(split_col, "").strip(),
        }

    snapshots = load_snapshot_map(snapshots_path)
    manifest_map = load_manifest(manifest_path, gd_dir)
    gd_cache = {}
    previous_ids_by_fold = {}
    used_gd = set()
    for key, fold in fold_map.items():
        pop, cutoff, target = key
        prev_generation = fold["previous_generation"]
        if not (prev_generation < cutoff < target):
            raise ValueError(f"Invalid previous/cutoff/target chronology in {key}")
        snapshot_key = (pop, prev_generation)
        if snapshot_key not in snapshots:
            raise ValueError(f"Previous snapshot missing from snapshot CSV: {snapshot_key}")
        clone_ids = snapshots[snapshot_key]
        if not clone_ids:
            raise ValueError(f"Previous snapshot has no clone IDs: {snapshot_key}")
        previous_ids_by_fold[key] = clone_ids

    def calls_for(clone_id):
        path = resolve_gd(clone_id, manifest_map, gd_dir)
        used_gd.add(path)
        if path not in gd_cache:
            gd_cache[path] = read_snp_calls(path)
        return gd_cache[path]

    rows = []
    for index, raw in enumerate(raw_features, 2):
        pop = raw["population"].strip()
        cutoff = int(raw["cutoff_generation"])
        target = int(raw["target_generation"])
        key = (pop, cutoff, target)
        if key not in fold_map:
            raise ValueError(f"C7I feature row {index} is absent from fold inventory: {key}")
        source_split = raw["split"].strip()
        fold_split = fold_map[key]["split"]
        if source_split != fold_split:
            raise ValueError(f"Split mismatch for {key}: features={source_split}, folds={fold_split}")
        site = (raw["sequence_id"].strip(), int(raw["position_1based"]))
        allele = raw["cutoff_allele"].strip().upper()
        cutoff_p = float(raw["cutoff_frequency"])
        target_q = float(raw["target_frequency"])
        n_target = int(raw["n_target_clones"])
        previous_calls = [calls_for(clone_id) for clone_id in previous_ids_by_fold[key]]
        previous_p = sum(calls.get(site) == allele for calls in previous_calls) / len(previous_calls)
        prior_generation = fold_map[key]["previous_generation"]
        gap = cutoff - prior_generation
        trend_10k = (cutoff_p - previous_p) * 10000.0 / gap
        rows.append({
            "population": pop,
            "split": source_split,
            "cutoff_generation": cutoff,
            "target_generation": target,
            "previous_generation": prior_generation,
            "previous_to_cutoff_gap": gap,
            "sequence_id": site[0],
            "position_1based": site[1],
            "cutoff_allele": allele,
            "previous_frequency": previous_p,
            "cutoff_frequency": cutoff_p,
            "trend_per_10k": trend_10k,
            "target_frequency": target_q,
            "n_target_clones": n_target,
            "fold": key,
            "p": cutoff_p,
            "q": target_q,
            "trend_10k": trend_10k,
        })

    train = [r for r in rows if r["split"] == "TRAIN_CANDIDATE"]
    calibration = [r for r in rows if r["split"] == "CALIBRATION_CANDIDATE"]
    confirmation = [r for r in rows if r["split"] == "CONFIRMATION_CANDIDATE"]
    if not train or not calibration or not confirmation:
        raise ValueError("Feature rows must include all three splits")
    coefficients = fit_model(train)
    calibration_linear = [model_prediction(r, coefficients) for r in calibration]

    calibration_grid = []
    for blend in BLEND_GRID:
        predictions = [min(max((1 - blend) * r["p"] + blend * pred, 0.0), 1.0)
                       for r, pred in zip(calibration, calibration_linear)]
        scores = macro_scores(calibration, predictions)
        calibration_grid.append({
            "blend_weight": blend,
            "population_macro_target_clone_log_loss": scores["trend::target_clone_log_loss"],
            "population_macro_frequency_mae": scores["trend::frequency_mae"],
        })
    chosen = min(calibration_grid, key=lambda r: r["population_macro_target_clone_log_loss"])
    chosen_blend = chosen["blend_weight"]

    split_summaries = []
    fold_summaries = []
    fitted_predictions = {}
    for split, subset in (("TRAIN_CANDIDATE", train),
                          ("CALIBRATION_CANDIDATE", calibration),
                          ("CONFIRMATION_CANDIDATE", confirmation)):
        blend = 1.0 if split == "TRAIN_CANDIDATE" else chosen_blend
        linear = [model_prediction(r, coefficients) for r in subset]
        predictions = [min(max((1 - blend) * r["p"] + blend * pred, 0.0), 1.0)
                       for r, pred in zip(subset, linear)]
        fitted_predictions[split] = predictions
        scores = macro_scores(subset, predictions)
        split_summaries.append({
            "split": split,
            "n_population_clusters": len({r["population"] for r in subset}),
            "n_population_time_folds": len({r["fold"] for r in subset}),
            "n_site_allele_rows": len(subset),
            "blend_weight": blend,
            "persistence_frequency_mae": scores["persistence::frequency_mae"],
            "trend_frequency_mae": scores["trend::frequency_mae"],
            "persistence_target_clone_brier": scores["persistence::target_clone_brier"],
            "trend_target_clone_brier": scores["trend::target_clone_brier"],
            "persistence_target_clone_log_loss": scores["persistence::target_clone_log_loss"],
            "trend_target_clone_log_loss": scores["trend::target_clone_log_loss"],
        })
        by_fold = defaultdict(list)
        for row, prediction in zip(subset, predictions):
            by_fold[row["fold"]].append((row, prediction))
        for (population, cutoff, target), entries in sorted(by_fold.items()):
            metrics = {name: {"base": [], "trend": []} for name in METRICS}
            for row, prediction in entries:
                for metric, value in score(row, row["p"]).items():
                    metrics[metric]["base"].append(value)
                for metric, value in score(row, prediction).items():
                    metrics[metric]["trend"].append(value)
            record = {
                "split": split,
                "population": population,
                "cutoff_generation": cutoff,
                "target_generation": target,
                "blend_weight": blend,
                "n_site_allele_rows": len(entries),
            }
            for metric in METRICS:
                record[f"persistence_{metric}"] = mean(metrics[metric]["base"])
                record[f"trend_{metric}"] = mean(metrics[metric]["trend"])
                record[f"delta_{metric}"] = record[f"trend_{metric}"] - record[f"persistence_{metric}"]
            fold_summaries.append(record)

    population_deltas = paired_population_deltas(confirmation, fitted_predictions["CONFIRMATION_CANDIDATE"])
    delta_summary = []
    for index, metric in enumerate(METRICS):
        values = [row[metric] for row in population_deltas.values()]
        delta_summary.append({
            "metric": metric,
            "delta_definition": "trend model minus persistence; negative favors trend model",
            "mean_paired_population_delta": mean(values),
            "population_cluster_bootstrap_95pct_ci": json.dumps(
                bootstrap_ci(values, 73119 + index, args.bootstrap_replicates)
            ),
            "n_population_clusters": len(values),
        })

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "split_model_comparison.csv", split_summaries, list(split_summaries[0]))
    write_csv(output / "fold_model_comparison.csv", fold_summaries, list(fold_summaries[0]))
    write_csv(output / "confirmation_population_deltas.csv", delta_summary, list(delta_summary[0]))
    write_csv(output / "feature_rows_with_history.csv", rows, [
        "population", "split", "previous_generation", "cutoff_generation", "target_generation",
        "previous_to_cutoff_gap", "sequence_id", "position_1based", "cutoff_allele",
        "previous_frequency", "cutoff_frequency", "trend_per_10k", "target_frequency", "n_target_clones",
    ])
    report = {
        "status": "EXPLORATORY_LTEE_HISTORY_TREND_MODEL",
        "model": "weighted linear regression using cutoff frequency and previous-to-cutoff trend scaled per 10,000 generations",
        "coefficients": {"intercept": coefficients[0], "cutoff_frequency": coefficients[1], "trend_per_10k": coefficients[2]},
        "calibration_selection": {
            "criterion": "population-macro target-clone log loss",
            "blend_grid": list(BLEND_GRID),
            "chosen_blend_weight": chosen_blend,
            "grid_scores": calibration_grid,
        },
        "confirmation_delta_definition": "trend model minus persistence; negative favors trend model",
        "confirmation_deltas": delta_summary,
        "rows_by_split": {split: sum(row["split"] == split for row in rows) for split in SPLITS},
        "population_clusters": len({row["population"] for row in rows}),
        "unique_previous_gd_files_read": len(used_gd),
        "source_sha256": {
            "candidate_frequency_rows": sha256_file(source),
            "guarded_folds": sha256_file(folds_path),
            "population_snapshots": sha256_file(snapshots_path),
            "clone_manifest": sha256_file(manifest_path),
        },
        "outputs": ["split_model_comparison.csv", "fold_model_comparison.csv",
                    "confirmation_population_deltas.csv", "feature_rows_with_history.csv", "report.json"],
        "design_notes": [
            "Candidate SNP alleles come from cutoff-only C7I rows; previous history is only a predictor feature.",
            "The previous-to-cutoff trend uses actual generation gap and is extrapolated to the fixed 10k forecast horizon.",
            "Regression coefficients use train rows only with equal population/fold/site-allele weights.",
            "Only the blend weight is selected on calibration; confirmation rows are not used for selection.",
            "The train score is in-sample; confirmation uncertainty is bootstrapped by population cluster.",
            "SNP-only, sampled-clone frequency evidence; this is not an Evo2 evaluation or locked biological test.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
