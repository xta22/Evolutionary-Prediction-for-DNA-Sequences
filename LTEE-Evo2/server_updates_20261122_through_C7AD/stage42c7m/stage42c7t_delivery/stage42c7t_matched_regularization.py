#!/usr/bin/env python3
"""Matched regularization audit for the C7M Evo2 frequency forecast.

CPU-only: reuses the already computed frozen Evo2 embeddings. Nested
leave-one-population-out evaluation is preserved. In each outer round, all
fitting and calibration use the other populations' TRAIN/CALIBRATION rows;
the held-out population's CONFIRMATION rows are scored once.

Compared models:
  persistence: cutoff frequency unchanged
  history_ols: existing nearly unregularized current-frequency + trend map
  history_ridge: standardized Ridge on history features; penalty/blend tuned
  joint_ridge: standardized Ridge on history + Evo2 features; penalty/blend tuned
  history_ridge_joint_alpha: history Ridge at the joint model's selected alpha;
      its persistence blend is still calibrated separately on the same rows.

The two Ridge models use identical train-only scaling, hierarchical weights,
penalty grid, calibration metric, and persistence-blend grid. The fixed-alpha
history control separates the effect of adding Evo2 features from choosing a
different Ridge penalty.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import stage42c7m_evo2_lopo_eval as base


MODELS = (
    "persistence",
    "history_ols",
    "history_ridge",
    "history_ridge_joint_alpha",
    "joint_ridge",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_unique_keys(rows):
    seen = set()
    for row in rows:
        if row["target"] <= row["cutoff"]:
            raise ValueError(f"Target must follow cutoff: {row}")
        key = (row["population"], row["cutoff"], row["target"],
               row["split"], row["variant_id"])
        if key in seen:
            raise ValueError(f"Duplicate population/fold/split/variant row: {key}")
        seen.add(key)


def feature_history(row):
    return np.asarray([row["p"], row["trend"]], dtype=np.float64)


def feature_joint(row):
    return np.concatenate((feature_history(row), row["z"])).astype(np.float64)


def fit_ridge_grid(train, calibration, test, feature_fn):
    """Fit each alpha, applying weighted train-only standardization."""
    tx = np.vstack([feature_fn(row) for row in train])
    cx = np.vstack([feature_fn(row) for row in calibration])
    vx = np.vstack([feature_fn(row) for row in test])
    txs, cxs, mu, scale = base.standardize_features(tx, cx, train)
    _, vxs, _, _ = base.standardize_features(tx, vx, train)
    y = np.asarray([row["q"] for row in train], dtype=np.float64)
    weights = base.hierarchical_weights(train)

    fitted = {}
    for alpha in base.RIDGE_GRID:
        coef = base.fit_ridge(txs, y, weights, alpha)
        cal_raw = base.ridge_predict(cxs, coef)
        test_raw = base.ridge_predict(vxs, coef)
        fitted[alpha] = {
            "cal_raw": cal_raw,
            "test_raw": test_raw,
            "coef": coef,
        }
    return fitted, {"mu": mu, "scale": scale}


def calibrate_one(rows, raw_predictions, alpha, fixed_alpha=False):
    grid = []
    for blend in base.BLENDS:
        pred = np.clip((1.0 - blend) * np.asarray([r["p"] for r in rows])
                       + blend * raw_predictions, 0.0, 1.0)
        grid.append({"ridge_penalty": alpha, "blend_weight": blend,
                     **base.macro_metrics(rows, pred)})
    best = min(grid, key=lambda item: item["target_clone_log_loss"])
    best["fixed_alpha"] = fixed_alpha
    return best, grid


def choose_ridge(calibration, fitted, fixed_alpha=None):
    candidates = []
    for alpha, model in fitted.items():
        if fixed_alpha is not None and alpha != fixed_alpha:
            continue
        chosen, grid = calibrate_one(calibration, model["cal_raw"], alpha,
                                     fixed_alpha=(fixed_alpha is not None))
        candidates.append((chosen, grid))
    if not candidates:
        raise ValueError(f"Fixed alpha {fixed_alpha} is not in fitted ridge grid")
    best, best_grid = min(candidates,
                          key=lambda item: item[0]["target_clone_log_loss"])
    alpha = best["ridge_penalty"]
    raw_test = fitted[alpha]["test_raw"]
    return best, best_grid, raw_test


def blend_test(test, raw_test, selection):
    return np.clip((1.0 - selection["blend_weight"])
                   * np.asarray([row["p"] for row in test])
                   + selection["blend_weight"] * raw_test, 0.0, 1.0)


def metrics_by_fold(rows, predictions):
    grouped = {}
    for row, prediction in zip(rows, predictions):
        grouped.setdefault(row["fold"], {metric: [] for metric in base.METRICS})
        for metric, value in base.score(row, prediction).items():
            grouped[row["fold"]][metric].append(value)
    return {fold: {metric: base.mean(values) for metric, values in metrics.items()}
            for fold, metrics in grouped.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--embeddings-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projection-dim", type=int, default=base.PROJECTION_DIM)
    parser.add_argument("--projection-seed", type=int, default=20261118)
    parser.add_argument("--bootstrap-replicates", type=int, default=20000)
    args = parser.parse_args()
    if args.projection_dim < 1 or args.bootstrap_replicates < 100:
        raise ValueError("projection-dim must be positive; bootstrap-replicates >=100")

    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be absent or empty: {output}")
    rows, embedding, variant_ids, rows_path, index_path, emb_path = base.parse_inputs(
        args.input_dir.expanduser().resolve(), args.embeddings_dir.expanduser().resolve())
    if not np.isfinite(embedding).all():
        raise ValueError("Non-finite embeddings")
    if args.projection_dim > embedding.shape[1]:
        raise ValueError("projection-dim exceeds embedding dimension")
    rng = np.random.default_rng(args.projection_seed)
    projection = rng.normal(0, 1 / math.sqrt(args.projection_dim),
                           size=(embedding.shape[1], args.projection_dim)).astype(np.float32)
    projected = np.asarray(embedding @ projection, dtype=np.float64)
    for row in rows:
        row["z"] = projected[row["variant_index"]]
    ensure_unique_keys(rows)

    pop_metrics, fold_metrics, selections, prediction_rows = [], [], [], []
    for heldout in sorted({row["population"] for row in rows}):
        train = [r for r in rows if r["population"] != heldout and r["split"] == "TRAIN_CANDIDATE"]
        calibration = [r for r in rows if r["population"] != heldout and r["split"] == "CALIBRATION_CANDIDATE"]
        test = [r for r in rows if r["population"] == heldout and r["split"] == "CONFIRMATION_CANDIDATE"]
        if not train or not calibration or not test:
            raise ValueError(f"Missing train/calibration/test rows for {heldout}")

        # Existing nearly unregularized history comparator.
        hcoef = base.fit_history(train)
        hcal_raw = base.pred_history(calibration, hcoef)
        hblend, hgrid = base.calibrate_blend(calibration, hcal_raw)
        htest = np.clip((1.0 - hblend) * np.asarray([r["p"] for r in test])
                        + hblend * base.pred_history(test, hcoef), 0.0, 1.0)

        history_fits, _ = fit_ridge_grid(train, calibration, test, feature_history)
        joint_fits, _ = fit_ridge_grid(train, calibration, test, feature_joint)
        hist_sel, hist_grid, hist_raw_test = choose_ridge(calibration, history_fits)
        joint_sel, joint_grid, joint_raw_test = choose_ridge(calibration, joint_fits)
        matched_sel, matched_grid, matched_raw_test = choose_ridge(
            calibration, history_fits, fixed_alpha=joint_sel["ridge_penalty"])

        pred_map = {
            "persistence": np.asarray([r["p"] for r in test], dtype=np.float64),
            "history_ols": htest,
            "history_ridge": blend_test(test, hist_raw_test, hist_sel),
            "history_ridge_joint_alpha": blend_test(test, matched_raw_test, matched_sel),
            "joint_ridge": blend_test(test, joint_raw_test, joint_sel),
        }
        fold_map = {model: metrics_by_fold(test, pred)
                    for model, pred in pred_map.items()}
        summary = {"heldout_population": heldout,
                   "n_test_folds": len(fold_map["persistence"])}
        for model in MODELS:
            for metric in base.METRICS:
                summary[f"{model}_{metric}"] = base.mean(
                    [value[metric] for value in fold_map[model].values()])
            for fold, metric_values in fold_map[model].items():
                fold_metrics.append({"heldout_population": heldout,
                                     "population": fold[0],
                                     "cutoff_generation": fold[1],
                                     "target_generation": fold[2],
                                     "model": model,
                                     "n_site_allele_rows": sum(1 for r in test if r["fold"] == fold),
                                     **metric_values})
        pop_metrics.append(summary)

        for model, predictions in pred_map.items():
            for row, pred in zip(test, predictions):
                prediction_rows.append({
                    "heldout_population": heldout,
                    "population": row["population"],
                    "cutoff_generation": row["cutoff"],
                    "target_generation": row["target"],
                    "variant_id": row["variant_id"],
                    "cutoff_frequency": row["p"],
                    "target_frequency": row["q"],
                    "model": model,
                    "predicted_frequency": float(pred),
                })

        selections.append({
            "heldout_population": heldout,
            "n_train_rows": len(train), "n_calibration_rows": len(calibration),
            "n_test_rows": len(test),
            "history_ols_blend": hblend,
            "history_ols_coefficients": json.dumps(np.asarray(hcoef).tolist()),
            "history_ridge_alpha": hist_sel["ridge_penalty"],
            "history_ridge_blend": hist_sel["blend_weight"],
            "joint_ridge_alpha": joint_sel["ridge_penalty"],
            "joint_ridge_blend": joint_sel["blend_weight"],
            "matched_history_ridge_alpha": matched_sel["ridge_penalty"],
            "matched_history_ridge_blend": matched_sel["blend_weight"],
            "history_ols_calibration_grid": json.dumps(hgrid),
            "history_ridge_calibration_grid": json.dumps(hist_grid),
            "joint_ridge_calibration_grid": json.dumps(joint_grid),
            "matched_history_ridge_calibration_grid": json.dumps(matched_grid),
        })

    comparisons = [
        ("joint_ridge", "history_ols"),
        ("joint_ridge", "history_ridge"),
        ("joint_ridge", "history_ridge_joint_alpha"),
        ("history_ridge", "history_ols"),
        ("history_ridge_joint_alpha", "history_ridge"),
        ("joint_ridge", "persistence"),
        ("history_ols", "persistence"),
    ]
    deltas = []
    for metric_i, metric in enumerate(base.METRICS):
        for comp_i, (left, right) in enumerate(comparisons):
            values = [row[f"{left}_{metric}"] - row[f"{right}_{metric}"]
                      for row in pop_metrics]
            deltas.append({
                "comparison": f"{left}_minus_{right}", "metric": metric,
                "mean_paired_population_delta": base.mean(values),
                "population_cluster_bootstrap_95pct_ci": json.dumps(base.bootstrap_ci(
                    values, 72600 + metric_i * 100 + comp_i, args.bootstrap_replicates)),
                "n_heldout_population_clusters": len(values),
                "negative_favors_left": True,
            })

    overall = []
    for model_i, model in enumerate(MODELS):
        for metric_i, metric in enumerate(base.METRICS):
            values = [row[f"{model}_{metric}"] for row in pop_metrics]
            overall.append({
                "model": model, "metric": metric,
                "mean_over_heldout_populations": base.mean(values),
                "population_cluster_bootstrap_95pct_ci": json.dumps(base.bootstrap_ci(
                    values, 72700 + model_i * 10 + metric_i, args.bootstrap_replicates)),
                "n_heldout_population_clusters": len(values),
            })

    output.mkdir(parents=True, exist_ok=True)
    base.write_csv(output / "outer_population_metrics.csv", pop_metrics, list(pop_metrics[0]))
    base.write_csv(output / "outer_fold_metrics.csv", fold_metrics, list(fold_metrics[0]))
    base.write_csv(output / "outer_model_selections.csv", selections, list(selections[0]))
    base.write_csv(output / "paired_deltas.csv", deltas, list(deltas[0]))
    base.write_csv(output / "overall_model_metrics.csv", overall, list(overall[0]))
    base.write_csv(output / "heldout_predictions.csv", prediction_rows, list(prediction_rows[0]))

    report = {
        "status": "EXPLORATORY_MATCHED_REGULARIZATION_NESTED_LOPO",
        "question": "Does adding Evo2 features improve on history when both use the same calibrated regularization procedure?",
        "outer_validation": "Nested leave-one-population-out; train/calibration rows from other populations; score held-out confirmation rows only.",
        "models": {
            "persistence": "predict cutoff SNP frequency unchanged",
            "history_ols": "existing weighted history map with near-zero slope stabilization",
            "history_ridge": "train-standardized weighted Ridge on cutoff frequency and historical trend; alpha and persistence blend selected on calibration",
            "history_ridge_joint_alpha": "same history Ridge with alpha fixed to the joint model's selected alpha; blend selected on calibration",
            "joint_ridge": "train-standardized weighted Ridge on history plus frozen Evo2 projected features; alpha and persistence blend selected on calibration",
        },
        "regularization": {
            "ridge_alpha_grid": list(base.RIDGE_GRID),
            "blend_grid": list(base.BLENDS),
            "feature_scaling": "weighted mean and standard deviation estimated from training rows only, separately per outer fold",
            "intercept_penalized": False,
            "training_weights": "equal total weight per population, then equal weight per fold within population, then equal weight per candidate site-allele within fold",
            "fit_objective": "weighted squared error for target frequency q",
            "calibration_objective": "population-macro target-clone log loss",
        },
        "evo2": {"model": "evo2_7b", "layer": "blocks.28.mlp.l3",
                  "embedding": "frozen alternate-minus-reference local-window embedding delta",
                  "projection_dimension": args.projection_dim,
                  "projection_seed": args.projection_seed,
                  "inference_rerun": False},
        "n_population_clusters": len(pop_metrics),
        "n_forecast_rows": len(rows),
        "n_unique_variants": len(variant_ids),
        "n_confirmation_folds": len({r["fold"] for r in rows if r["split"] == "CONFIRMATION_CANDIDATE"}),
        "input_sha256": {"forecast_rows": sha256_file(rows_path),
                         "variant_index": sha256_file(index_path),
                         "embedding_matrix": sha256_file(emb_path)},
        "overall_metrics": overall,
        "paired_deltas": deltas,
        "metric_definitions": {
            "frequency_mae": "Within each held-out fold, mean |prediction-q| across candidate site-alleles; then equal-weight folds within population and populations overall.",
            "target_clone_brier": "q*(1-prediction)^2+(1-q)*prediction^2, the expected binary Brier score over target clones.",
            "target_clone_log_loss": "-q*ln(clip(prediction,1e-6,1-1e-6))-(1-q)*ln(1-clip(prediction,1e-6,1-1e-6)); expected binary cross-entropy over target clones.",
            "paired_delta": "left-model metric minus right-model metric; negative favors the left model.",
        },
        "limitations": [
            "Only cutoff-observed SNP alternate alleles are scored; this is not whole-sequence likelihood or sequence generation.",
            "Only 12 population clusters are available; bootstrap resamples populations.",
            "This is a development diagnostic because prior confirmation results were inspected.",
            "Matching regularization controls address one implementation/model-comparison concern, not every possible cause of performance differences.",
        ],
        "outputs": ["outer_population_metrics.csv", "outer_fold_metrics.csv",
                    "outer_model_selections.csv", "paired_deltas.csv",
                    "overall_model_metrics.csv", "heldout_predictions.csv", "report.json"],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
