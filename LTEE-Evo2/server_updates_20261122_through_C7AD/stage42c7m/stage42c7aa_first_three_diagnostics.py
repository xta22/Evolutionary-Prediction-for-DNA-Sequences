#!/usr/bin/env python3
"""Audit C7X/C7Z row alignment, target-clone frequency resolution, and Evo2 lift.

This is a CPU-only replay/audit. It does not run Evo2 or refit prediction heads.
Expected inputs: C7X forecast_rows.csv + context_map.csv, guarded folds CSV with
target_clone_ids, and C7Z heldout_predictions.csv from the same data version.
"""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

KEY = ("population", "cutoff_generation", "target_generation", "variant")
HEAD_PAIRS = [
    ("ridge_evo2", "ridge_history"),
    ("logistic_evo2", "logistic_history"),
    ("spline_evo2", "spline_history"),
    ("mlp_evo2", "mlp_history"),
]
METRICS = ("frequency_mae", "target_clone_brier", "target_clone_log_loss")
EPS = 1e-15


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def norm_key(row, variant_field):
    return (row["population"].strip(), int(row["cutoff_generation"]),
            int(row["target_generation"]), row[variant_field].strip())


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def score_rows(rows, prediction_field):
    """Per-row loss against fractional q; clone scores are expected Brier/logloss."""
    out = []
    for r in rows:
        q = float(r["q"])
        p = min(1.0 - EPS, max(EPS, float(r[prediction_field])))
        # Match C7Z: mean Bernoulli clone Brier score for a fold with observed
        # target fraction q, not the squared error of the fraction itself.
        brier = q * (1-p) ** 2 + (1-q) * p ** 2
        out.append((abs(p - q), brier, -(q * math.log(p) + (1-q) * math.log(1-p))))
    return out


def population_macro(rows, vals):
    fold = defaultdict(list)
    for r, v in zip(rows, vals):
        fold[(r["population"], r["cutoff_generation"], r["target_generation"])].append(v)
    pop = defaultdict(list)
    for (population, _, _), values in fold.items():
        pop[population].append(mean(values))
    return {p: mean(v) for p, v in pop.items()}


def bootstrap_ci(values, reps, seed):
    vals = list(values)
    rng = random.Random(seed)
    draws = sorted(mean([rng.choice(vals) for _ in vals]) for _ in range(reps))
    return [draws[int(0.025 * (reps - 1))], draws[int(0.975 * (reps - 1))]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True, help="C7X input_bundle")
    ap.add_argument("--folds", type=Path, required=True, help="temporally guarded folds CSV")
    ap.add_argument("--c7z", type=Path, required=True, help="C7Z output directory")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--bootstrap-replicates", type=int, default=10000)
    a = ap.parse_args()
    forecast_path = a.input_dir / "forecast_rows.csv"
    context_path = a.input_dir / "context_map.csv"
    pred_path = a.c7z / "heldout_predictions.csv"
    for p in (forecast_path, context_path, a.folds, pred_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    if a.output.exists() and any(a.output.iterdir()):
        raise ValueError(f"Output must be absent or empty: {a.output}")
    forecast, contexts, folds, predictions = (read_csv(forecast_path), read_csv(context_path),
                                               read_csv(a.folds), read_csv(pred_path))
    if not forecast or not predictions:
        raise ValueError("Forecast or heldout predictions is empty")

    # (1) Alignment and integrity: C7X row <-> C7Z prediction, plus fold/context keys.
    forecast_by_key = {}
    duplicate_forecasts = []
    for r in forecast:
        k = norm_key(r, "evo2_variant_id")
        if k in forecast_by_key:
            duplicate_forecasts.append(k)
        forecast_by_key[k] = r
    context_keys_list = [norm_key(r, "evo2_variant_id") for r in contexts]
    context_key_set = set(context_keys_list)
    fold_lookup = {}
    for r in folds:
        k = (r["population"].strip(), int(r["cutoff_generation"]), int(r["target_generation"]))
        if k in fold_lookup:
            raise ValueError(f"Duplicate fold inventory key: {k}")
        fold_lookup[k] = r
    pred_by_key = {}
    duplicate_predictions = []
    for r in predictions:
        k = norm_key(r, "variant_id")
        if k in pred_by_key:
            duplicate_predictions.append(k)
        pred_by_key[k] = r
    confirmation = {k: r for k, r in forecast_by_key.items() if r["split"].strip() == "CONFIRMATION_CANDIDATE"}
    missing_pred = sorted(set(confirmation) - set(pred_by_key))
    extra_pred = sorted(set(pred_by_key) - set(confirmation))
    q_mismatch, p_mismatch, bad_horizon, missing_context, missing_fold, split_mismatch = [], [], [], [], [], []
    for k, r in confirmation.items():
        pr = pred_by_key.get(k)
        if pr:
            if abs(float(r["target_frequency"]) - float(pr["q"])) > 1e-10:
                q_mismatch.append(k)
            if abs(float(r["cutoff_frequency"]) - float(pr["p"])) > 1e-10:
                p_mismatch.append(k)
        if int(r["target_generation"]) - int(r["cutoff_generation"]) != 10000:
            bad_horizon.append(k)
        fk = k[:3]
        if fk not in fold_lookup:
            missing_fold.append(fk)
        elif fold_lookup[fk].get("split") and fold_lookup[fk]["split"].strip() != r["split"].strip():
            split_mismatch.append(fk)
        if k not in context_key_set:
            missing_context.append(k)

    # (2) Label resolution: true denominator comes from target clone IDs, not inferred from q.
    fold_counts = {}
    for k, r in fold_lookup.items():
        ids = [x for x in r.get("target_clone_ids", "").split(";") if x.strip()]
        if not ids:
            raise ValueError(f"No target_clone_ids for fold {k}; cannot audit q resolution")
        fold_counts[k] = len(ids)
    q_reconstruction_errors = []
    q_levels_by_n = defaultdict(set)
    rows_by_n = Counter()
    sampling_rows = []
    fold_sampling = defaultdict(list)
    for k, r in forecast_by_key.items():
        fk = k[:3]
        if fk not in fold_counts:
            raise ValueError(f"Forecast row has no fold with target clone IDs: {fk}")
        n = fold_counts[fk]
        q = float(r["target_frequency"])
        k_alt = round(q * n)
        reconstructed = k_alt / n
        err = abs(reconstructed - q)
        if err > 1e-8:
            q_reconstruction_errors.append({"population": fk[0], "cutoff_generation": fk[1],
                "target_generation": fk[2], "variant_id": k[3], "q": q, "n_target_clones": n,
                "nearest_k": k_alt, "reconstructed_q": reconstructed, "abs_error": err})
        rows_by_n[n] += 1
        q_levels_by_n[n].add(round(q, 10))
        sampling_rows.append({"population": fk[0], "cutoff_generation": fk[1], "target_generation": fk[2],
            "split": r["split"], "variant_id": k[3], "target_frequency": q,
            "n_target_clones": n, "nearest_alt_clone_count": k_alt,
            "q_step_if_one_clone_changes": 1.0/n,
            "binomial_se_reference_only": math.sqrt(q*(1-q)/n)})
        fold_sampling[fk].append((r["split"], n, q))
    sampling_summary = [{"n_target_clones": n, "n_site_allele_rows": cnt,
        "possible_frequency_step": 1.0/n, "distinct_q_values_observed": len(q_levels_by_n[n]),
        "mean_binomial_se_reference_only": mean([math.sqrt(q*(1-q)/n) for _, nn, q in sum(fold_sampling.values(), []) if nn == n])}
        for n, cnt in sorted(rows_by_n.items())]
    fold_summary = []
    for (pop, cutoff, target), vals in sorted(fold_sampling.items()):
        fold_summary.append({"population": pop, "cutoff_generation": cutoff, "target_generation": target,
            "split": vals[0][0], "n_target_clones": vals[0][1], "n_site_allele_rows": len(vals),
            "distinct_target_frequencies": len({round(x[2], 10) for x in vals})})

    # (3) Incremental signal from C7Z held-out predictions; population is bootstrap unit.
    score_rows_out, delta_rows = [], []
    models = sorted({name[5:] for r in predictions for name in r if name.startswith("pred_")})
    needed_models = {m for pair in HEAD_PAIRS for m in pair}
    if not needed_models.issubset(set(models)):
        raise ValueError(f"C7Z prediction columns missing models: {sorted(needed_models-set(models))}")
    for model in models:
        vals = score_rows(predictions, f"pred_{model}")
        for mi, metric in enumerate(METRICS):
            pm = population_macro(predictions, [v[mi] for v in vals])
            score_rows_out.append({"model": model, "metric": metric,
                "population_macro_mean": mean(pm.values()),
                "population_cluster_bootstrap_95pct_ci": json.dumps(bootstrap_ci(pm.values(), a.bootstrap_replicates, 8100+len(score_rows_out))),
                "n_population_clusters": len(pm)})
    per_model_pop = {}
    for model in models:
        vals = score_rows(predictions, f"pred_{model}")
        per_model_pop[model] = {metric: population_macro(predictions, [v[i] for v in vals]) for i, metric in enumerate(METRICS)}
    for evo, hist in HEAD_PAIRS:
        for metric in METRICS:
            e, h = per_model_pop[evo][metric], per_model_pop[hist][metric]
            common = sorted(set(e) & set(h))
            ds = [e[p] - h[p] for p in common]
            delta_rows.append({"comparison": f"{evo}_minus_{hist}", "metric": metric,
                "mean_paired_population_delta": mean(ds),
                "population_cluster_bootstrap_95pct_ci": json.dumps(bootstrap_ci(ds, a.bootstrap_replicates, 9900+len(delta_rows))),
                "n_population_clusters": len(ds), "negative_favors_evo2_model": True})

    a.output.mkdir(parents=True, exist_ok=True)
    write_csv(a.output / "target_frequency_resolution_by_row.csv", sampling_rows)
    write_csv(a.output / "target_frequency_resolution_by_fold.csv", fold_summary)
    write_csv(a.output / "target_frequency_resolution_summary.csv", sampling_summary)
    write_csv(a.output / "q_not_reconstructible_from_clone_counts.csv", q_reconstruction_errors)
    write_csv(a.output / "c7z_population_macro_metrics.csv", score_rows_out)
    write_csv(a.output / "evo2_incremental_paired_deltas.csv", delta_rows)
    report = {
        "status": "EXPLORATORY_FIRST_THREE_DIAGNOSTICS",
        "diagnostics": ["C7X forecast/context/fold/C7Z row alignment", "target frequency denominator and resolution", "held-out incremental Evo2 value by prediction head"],
        "alignment": {"n_c7x_forecast_rows": len(forecast), "n_confirmation_forecast_rows": len(confirmation),
            "n_c7z_prediction_rows": len(predictions), "n_confirmation_keys_missing_predictions": len(missing_pred),
            "n_extra_c7z_prediction_keys": len(extra_pred), "n_duplicate_forecast_keys": len(duplicate_forecasts),
            "n_duplicate_prediction_keys": len(duplicate_predictions), "n_q_mismatches": len(q_mismatch),
            "n_cutoff_frequency_mismatches": len(p_mismatch), "n_non_10k_confirmation_horizons": len(bad_horizon),
            "n_duplicate_context_keys": len(context_keys_list) - len(context_key_set),
            "n_confirmation_keys_missing_context": len(missing_context), "n_confirmation_keys_missing_fold": len(missing_fold),
            "n_confirmation_fold_split_mismatches": len(split_mismatch),
            "n_forecast_rows_with_missing_or_bad_q_reconstruction": len(q_reconstruction_errors),
            "n_confirmation_folds": len({k[:3] for k in confirmation}),
            "n_confirmation_populations": len({k[0] for k in confirmation}),
            "expected_all_zero_for_clean_match": True},
        "target_frequency_resolution": {"fold_count_distribution_by_n_target_clones": {str(k): v for k, v in sorted(Counter(fold_counts.values()).items())},
            "rows_by_n_target_clones": {str(k): v for k,v in sorted(rows_by_n.items())},
            "interpretation": "q is observed alternate-allele fraction k/n. The 1/n step describes finite sampled-clone resolution; the binomial SE is only a reference calculation and assumes independent sampling."},
        "incremental_evo2": {"definition": "C7Z held-out prediction metric for Evo2+history head minus its matched history-only head; negative favors Evo2. Fold means are averaged within population; bootstrap resamples populations.",
            "paired_comparisons": len(delta_rows), "n_population_clusters": len({r["population"] for r in predictions})},
        "inputs_sha256": {"forecast_rows": sha(forecast_path), "context_map": sha(context_path),
            "folds": sha(a.folds), "c7z_heldout_predictions": sha(pred_path)},
        "outputs": ["target_frequency_resolution_by_row.csv", "target_frequency_resolution_by_fold.csv",
            "target_frequency_resolution_summary.csv", "q_not_reconstructible_from_clone_counts.csv",
            "c7z_population_macro_metrics.csv", "evo2_incremental_paired_deltas.csv"],
        "limitations": ["Exploratory development evidence; C7Z confirmation results were already inspected.",
            "Only 12 population clusters; confidence intervals are descriptive.",
            "Clone-count denominator does not prove clones are independent random draws.",
            "This audits stored predictions and does not refit heads or run Evo2."]}
    (a.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
