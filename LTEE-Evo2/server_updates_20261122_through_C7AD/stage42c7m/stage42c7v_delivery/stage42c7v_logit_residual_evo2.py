#!/usr/bin/env python3
"""C7V: log-odds-scale Evo2 residual correction under nested population LOPO.

This is a follow-up to C7U's probability-scale residual correction. The same
history OLS baseline and frozen Evo2 embeddings are used, but Evo2 adds a
correction to the history prediction's log-odds. A sigmoid converts the sum
back to a probability, avoiding hard 0/1 outputs from additive probability
corrections.

CPU-only. No Evo2 inference is rerun. Since the forecast bundle does not store
target clone counts, baseline probabilities are clipped to a fixed 0.01..0.99
before conversion to logits. This bound is predeclared, and both the bounded
history control and corrected model are reported.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import stage42c7m_evo2_lopo_eval as base


EPSILON = 0.01
SHRINKAGE_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
MODELS = ("persistence", "history_ols", "history_ols_bounded",
          "history_ols_plus_evo2_logit_residual")


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPSILON, 1.0 - EPSILON)
    return np.log(p) - np.log1p(-p)


def fit_offset_logistic_ridge(x, offset, y, weights, alpha,
                              max_iter=500, tol=1e-8):
    """Fit BCE Ridge correction with a fixed history-logit offset."""
    xa = np.column_stack((np.ones(x.shape[0]), x))
    offset = np.asarray(offset, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    beta = np.zeros(xa.shape[1], dtype=np.float64)
    penalty = np.full(xa.shape[1], alpha, dtype=np.float64)
    penalty[0] = 0.0

    def objective(b):
        eta = offset + xa @ b
        return float(np.sum(weights * (np.logaddexp(0.0, eta) - y * eta))
                     + 0.5 * np.sum(penalty * b * b))

    converged = False
    for iteration in range(1, max_iter + 1):
        eta = offset + xa @ beta
        probability = sigmoid(eta)
        grad = xa.T @ (weights * (probability - y)) + penalty * beta
        curvature = weights * probability * (1.0 - probability)
        hess = xa.T @ (curvature[:, None] * xa)
        hess[np.diag_indices_from(hess)] += penalty + 1e-10
        step = np.linalg.solve(hess, grad)
        old_obj = objective(beta)
        fraction = 1.0
        while fraction > 1e-8:
            candidate = beta - fraction * step
            if objective(candidate) <= old_obj + 1e-12:
                break
            fraction *= 0.5
        if fraction <= 1e-8:
            converged = np.max(np.abs(grad)) < 1e-6
            break
        beta = candidate
        if np.max(np.abs(fraction * step)) < tol:
            converged = True
            break
    return beta, {"iterations": iteration, "converged": converged,
                  "gradient_inf_norm": float(np.max(np.abs(grad)))}


def crossfit_history(train_rows):
    """Each training population gets history predictions from other populations."""
    predictions = {}
    for held_population in sorted({r["population"] for r in train_rows}):
        fit_rows = [r for r in train_rows if r["population"] != held_population]
        held_rows = [r for r in train_rows if r["population"] == held_population]
        if not fit_rows or not held_rows:
            raise ValueError("Cannot cross-fit history baseline")
        coef = base.fit_history(fit_rows)
        for row, pred in zip(held_rows, base.pred_history(held_rows, coef)):
            predictions[id(row)] = float(pred)
    return np.asarray([predictions[id(r)] for r in train_rows], dtype=np.float64)


def fit_logit_residual(train, calibration, test, history_cal, history_test):
    train_history = crossfit_history(train)
    train_offset = logit(train_history)
    cal_offset = logit(history_cal)
    test_offset = logit(history_test)
    tx = np.vstack([r["z"] for r in train])
    cx = np.vstack([r["z"] for r in calibration])
    vx = np.vstack([r["z"] for r in test])
    txs, cxs, _, _ = base.standardize_features(tx, cx, train)
    _, vxs, _, _ = base.standardize_features(tx, vx, train)
    weights = base.hierarchical_weights(train)
    y = np.asarray([r["q"] for r in train], dtype=np.float64)

    candidates, fitted, fit_info = [], {}, {}
    for alpha in base.RIDGE_GRID:
        coef, info = fit_offset_logistic_ridge(txs, train_offset, y, weights, alpha)
        if not info["converged"]:
            raise RuntimeError(f"Logit-residual BCE did not converge at alpha={alpha}: {info}")
        cal_delta = np.column_stack((np.ones(len(cxs)), cxs)) @ coef
        test_delta = np.column_stack((np.ones(len(vxs)), vxs)) @ coef
        fitted[alpha] = (cal_delta, test_delta)
        fit_info[str(alpha)] = info
        for shrinkage in SHRINKAGE_GRID:
            pred = sigmoid(cal_offset + shrinkage * cal_delta)
            candidates.append({"ridge_alpha": alpha,
                               "logit_residual_shrinkage": shrinkage,
                               **base.macro_metrics(calibration, pred)})

    selected = min(candidates, key=lambda r: r["target_clone_log_loss"])
    _, test_delta = fitted[selected["ridge_alpha"]]
    test_pred = sigmoid(test_offset + selected["logit_residual_shrinkage"] * test_delta)
    return test_pred, selected, candidates, fit_info


def fold_metrics(rows, predictions):
    grouped = defaultdict(lambda: defaultdict(list))
    for row, pred in zip(rows, predictions):
        for metric, value in base.score(row, pred).items():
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

    rows, embedding, variant_ids, rows_path, index_path, embedding_path = base.parse_inputs(
        args.input_dir.expanduser().resolve(), args.embeddings_dir.expanduser().resolve())
    if not np.isfinite(embedding).all():
        raise ValueError("Embedding matrix has non-finite values")
    if args.projection_dim > embedding.shape[1]:
        raise ValueError("projection-dim exceeds embedding dimension")
    rng = np.random.default_rng(args.projection_seed)
    projection = rng.normal(0, 1 / math.sqrt(args.projection_dim),
                           size=(embedding.shape[1], args.projection_dim)).astype(np.float32)
    projected = np.asarray(embedding @ projection, dtype=np.float64)
    for row in rows:
        row["z"] = projected[row["variant_index"]]

    population_results, fold_results, selections, predictions_out = [], [], [], []
    for heldout in sorted({r["population"] for r in rows}):
        train = [r for r in rows if r["population"] != heldout and r["split"] == "TRAIN_CANDIDATE"]
        calibration = [r for r in rows if r["population"] != heldout and r["split"] == "CALIBRATION_CANDIDATE"]
        test = [r for r in rows if r["population"] == heldout and r["split"] == "CONFIRMATION_CANDIDATE"]
        if not train or not calibration or not test:
            raise ValueError(f"Missing train/calibration/test rows for {heldout}")

        history_coef = base.fit_history(train)
        history_cal_raw = base.pred_history(calibration, history_coef)
        history_test_raw = base.pred_history(test, history_coef)
        history_cal_bounded = np.clip(history_cal_raw, EPSILON, 1.0 - EPSILON)
        history_test_bounded = np.clip(history_test_raw, EPSILON, 1.0 - EPSILON)

        residual_pred, residual_selected, residual_grid, fit_info = fit_logit_residual(
            train, calibration, test, history_cal_raw, history_test_raw)
        pred_map = {
            "persistence": np.asarray([r["p"] for r in test], dtype=np.float64),
            "history_ols": history_test_raw,
            "history_ols_bounded": history_test_bounded,
            "history_ols_plus_evo2_logit_residual": residual_pred,
        }
        fold_map = {model: fold_metrics(test, pred) for model, pred in pred_map.items()}
        summary = {"heldout_population": heldout,
                   "n_test_folds": len(fold_map["persistence"])}
        for model in MODELS:
            for metric in base.METRICS:
                summary[f"{model}_{metric}"] = base.mean(
                    [v[metric] for v in fold_map[model].values()])
            for fold, metrics in fold_map[model].items():
                fold_results.append({"heldout_population": heldout,
                                     "population": fold[0], "cutoff_generation": fold[1],
                                     "target_generation": fold[2], "model": model,
                                     "n_site_allele_rows": sum(1 for r in test if r["fold"] == fold),
                                     **metrics})
        population_results.append(summary)

        selections.append({
            "heldout_population": heldout,
            "n_train_rows": len(train), "n_calibration_rows": len(calibration),
            "n_test_rows": len(test), "baseline_probability_bound": EPSILON,
            "selected_ridge_alpha": residual_selected["ridge_alpha"],
            "selected_logit_residual_shrinkage": residual_selected["logit_residual_shrinkage"],
            "selected_calibration_log_loss": residual_selected["target_clone_log_loss"],
            "calibration_grid": json.dumps(residual_grid),
            "fit_info_by_alpha": json.dumps(fit_info),
        })
        for model, pred_values in pred_map.items():
            for row, pred in zip(test, pred_values):
                predictions_out.append({"heldout_population": heldout,
                                        "population": row["population"],
                                        "cutoff_generation": row["cutoff"],
                                        "target_generation": row["target"],
                                        "variant_id": row["variant_id"],
                                        "cutoff_frequency": row["p"],
                                        "target_frequency": row["q"],
                                        "model": model,
                                        "predicted_frequency": float(pred)})

    comparisons = [
        ("history_ols_bounded", "history_ols"),
        ("history_ols_plus_evo2_logit_residual", "history_ols_bounded"),
        ("history_ols_plus_evo2_logit_residual", "history_ols"),
        ("history_ols", "persistence"),
    ]
    deltas = []
    for metric_i, metric in enumerate(base.METRICS):
        for comp_i, (left, right) in enumerate(comparisons):
            values = [r[f"{left}_{metric}"] - r[f"{right}_{metric}"]
                      for r in population_results]
            deltas.append({"comparison": f"{left}_minus_{right}", "metric": metric,
                           "mean_paired_population_delta": base.mean(values),
                           "population_cluster_bootstrap_95pct_ci": json.dumps(base.bootstrap_ci(
                               values, 76000 + metric_i * 100 + comp_i,
                               args.bootstrap_replicates)),
                           "n_population_clusters": len(values),
                           "negative_favors_left": True})

    overall = []
    for model_i, model in enumerate(MODELS):
        for metric_i, metric in enumerate(base.METRICS):
            values = [r[f"{model}_{metric}"] for r in population_results]
            overall.append({"model": model, "metric": metric,
                            "mean_over_heldout_populations": base.mean(values),
                            "population_cluster_bootstrap_95pct_ci": json.dumps(base.bootstrap_ci(
                                values, 77000 + model_i * 10 + metric_i,
                                args.bootstrap_replicates)),
                            "n_population_clusters": len(values)})

    output.mkdir(parents=True, exist_ok=True)
    base.write_csv(output / "outer_population_metrics.csv", population_results,
                   list(population_results[0]))
    base.write_csv(output / "outer_fold_metrics.csv", fold_results, list(fold_results[0]))
    base.write_csv(output / "outer_model_selections.csv", selections, list(selections[0]))
    base.write_csv(output / "paired_deltas.csv", deltas, list(deltas[0]))
    base.write_csv(output / "overall_model_metrics.csv", overall, list(overall[0]))
    base.write_csv(output / "heldout_predictions.csv", predictions_out,
                   list(predictions_out[0]))

    report = {
        "status": "EXPLORATORY_LOGIT_SCALE_EVO2_RESIDUAL_NESTED_LOPO",
        "question": "Does an Evo2 correction on log-odds improve on the bounded history OLS forecast?",
        "outer_validation": "Leave one population out; train on other-population TRAIN rows, select alpha and shrinkage on other-population CALIBRATION rows, score held-out CONFIRMATION rows.",
        "model": "sigmoid(logit(clipped_history_probability) + gamma * Evo2_Ridge_correction)",
        "training_objective": "weighted soft-label binary cross-entropy with history logit as an offset",
        "residual_training": "training history offsets are cross-fitted by population; each population's offset comes from a history model fitted without that population",
        "calibration": {"ridge_alpha_grid": list(base.RIDGE_GRID),
                        "logit_residual_shrinkage_grid": list(SHRINKAGE_GRID),
                        "criterion": "population-macro target-clone log loss"},
        "baseline_probability_bound": {"epsilon": EPSILON,
                                        "reason": "forecast bundle does not retain target clone counts; fixed predeclared cap avoids exact 0/1 baseline logits",
                                        "bounded_history_control_reported": True},
        "evo2": {"model": "evo2_7b", "layer": "blocks.28.mlp.l3",
                  "embedding": "frozen alternate-minus-reference local-window delta",
                  "projection_dimension": args.projection_dim,
                  "projection_seed": args.projection_seed,
                  "inference_rerun": False},
        "n_population_clusters": len(population_results),
        "n_forecast_rows": len(rows), "n_unique_variants": len(variant_ids),
        "n_confirmation_folds": len({r["fold"] for r in rows if r["split"] == "CONFIRMATION_CANDIDATE"}),
        "input_sha256": {"forecast_rows": sha256_file(rows_path),
                         "variant_index": sha256_file(index_path),
                         "embedding_matrix": sha256_file(embedding_path)},
        "overall_metrics": overall, "paired_deltas": deltas,
        "metric_definitions": {
            "frequency_mae": "within-fold mean absolute error on target frequency q; equal-weight folds within population and populations overall",
            "target_clone_brier": "q*(1-pred)^2+(1-q)*pred^2",
            "target_clone_log_loss": "-q*ln(clip(pred,1e-6,1-1e-6))-(1-q)*ln(1-clip(pred,1e-6,1-1e-6))",
            "paired_delta": "left model minus right model; negative favors left",
        },
        "limitations": [
            "Only cutoff-observed SNP alternate alleles are scored.",
            "Only 12 population clusters are available; bootstrap intervals are exploratory.",
            "Confirmation outcomes have already been viewed in prior development.",
            "The fixed 0.01 probability bound is a modeling choice; compare corrected predictions both with bounded and original history controls.",
        ],
        "outputs": ["outer_population_metrics.csv", "outer_fold_metrics.csv",
                    "outer_model_selections.csv", "paired_deltas.csv",
                    "overall_model_metrics.csv", "heldout_predictions.csv", "report.json"],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
