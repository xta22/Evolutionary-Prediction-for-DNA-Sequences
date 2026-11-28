#!/usr/bin/env python3
"""C7U: test probability loss and an Evo2 residual correction under nested LOPO.

CPU-only; reuses C7M's frozen Evo2 embeddings. This script combines two
focused experiments while keeping the original population-level train /
calibration / confirmation split.

Experiment 1 compares frequency-regression (weighted squared error) and direct
soft-label probability fitting (weighted binary cross-entropy) using identical
history-only and history+Evo2 features, Ridge alpha grid, train-only scaling,
and calibration procedure.

Experiment 2 fits the existing history OLS model, then trains Evo2 features to
predict cross-fitted history residuals. The calibration populations select the
Ridge alpha and a shrinkage factor for the Evo2 correction. A shrinkage of zero
is included and means the model falls back to history alone.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import stage42c7m_evo2_lopo_eval as base


MODELS = (
    "persistence",
    "history_ols",
    "history_ridge_mse",
    "joint_ridge_mse",
    "history_ridge_bce",
    "joint_ridge_bce",
    "history_ols_plus_evo2_residual",
)
RESIDUAL_SHRINKAGE = (0.0, 0.25, 0.5, 0.75, 1.0)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_unique_keys(rows):
    seen = set()
    for r in rows:
        if r["target"] <= r["cutoff"]:
            raise ValueError(f"Target generation must follow cutoff: {r}")
        key = (r["population"], r["cutoff"], r["target"], r["split"], r["variant_id"])
        if key in seen:
            raise ValueError(f"Duplicate population/fold/split/variant row: {key}")
        seen.add(key)


def feat_history(r):
    return np.asarray([r["p"], r["trend"]], dtype=np.float64)


def feat_joint(r):
    return np.concatenate((feat_history(r), r["z"])).astype(np.float64)


def sigmoid(x):
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def fit_logistic_ridge(x, y, weights, alpha, max_iter=500, tol=1e-8):
    """Newton fit for a weighted soft-label logistic Ridge model."""
    xa = np.column_stack((np.ones(x.shape[0]), x))
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    beta = np.zeros(xa.shape[1], dtype=np.float64)
    penalty = np.ones(xa.shape[1], dtype=np.float64) * alpha
    penalty[0] = 0.0  # do not penalize intercept

    def objective(b):
        logits = xa @ b
        return float(np.sum(weights * (np.logaddexp(0.0, logits) - y * logits))
                     + 0.5 * np.sum(penalty * b * b))

    converged = False
    for iteration in range(1, max_iter + 1):
        logits = xa @ beta
        probs = sigmoid(logits)
        grad = xa.T @ (weights * (probs - y)) + penalty * beta
        curvature = weights * probs * (1.0 - probs)
        hess = xa.T @ (curvature[:, None] * xa)
        hess[np.diag_indices_from(hess)] += penalty + 1e-10
        step = np.linalg.solve(hess, grad)
        old_obj = objective(beta)
        scale = 1.0
        while scale > 1e-8:
            candidate = beta - scale * step
            if objective(candidate) <= old_obj + 1e-12:
                break
            scale *= 0.5
        if scale <= 1e-8:
            converged = np.max(np.abs(grad)) < 1e-6
            break
        beta = candidate
        if np.max(np.abs(scale * step)) < tol:
            converged = True
            break
    return beta, {"iterations": iteration, "converged": converged,
                  "gradient_inf_norm": float(np.max(np.abs(grad)))}


def model_scores(raw_predictions, calibration_rows, objective):
    if objective == "mse":
        return np.clip(raw_predictions, 0.0, 1.0)
    return np.clip(raw_predictions, 1e-6, 1.0 - 1e-6)


def fit_calibrated_head(train, calibration, test, feature_fn, objective):
    """Fit per-alpha Ridge/logistic heads, tune alpha and persistence blend."""
    tx = np.vstack([feature_fn(r) for r in train])
    cx = np.vstack([feature_fn(r) for r in calibration])
    vx = np.vstack([feature_fn(r) for r in test])
    txs, cxs, _, _ = base.standardize_features(tx, cx, train)
    _, vxs, _, _ = base.standardize_features(tx, vx, train)
    weights = base.hierarchical_weights(train)
    y = np.asarray([r["q"] for r in train], dtype=np.float64)
    candidate_grid, fitted, fit_info = [], {}, {}
    for alpha in base.RIDGE_GRID:
        if objective == "mse":
            coef = base.fit_ridge(txs, y, weights, alpha)
            cal_raw = base.ridge_predict(cxs, coef)
            test_raw = base.ridge_predict(vxs, coef)
            info = {"iterations": None, "converged": True}
        elif objective == "bce":
            coef, info = fit_logistic_ridge(txs, y, weights, alpha)
            if not info["converged"]:
                raise RuntimeError(f"BCE Ridge failed to converge for alpha={alpha}: {info}")
            cal_raw = sigmoid(np.column_stack((np.ones(len(cxs)), cxs)) @ coef)
            test_raw = sigmoid(np.column_stack((np.ones(len(vxs)), vxs)) @ coef)
        else:
            raise ValueError(f"Unknown objective: {objective}")
        fitted[alpha] = (cal_raw, test_raw)
        fit_info[str(alpha)] = info
        for blend in base.BLENDS:
            pred = np.clip((1.0 - blend) * np.asarray([r["p"] for r in calibration])
                           + blend * cal_raw, 0.0, 1.0)
            candidate_grid.append({"alpha": alpha, "persistence_blend": blend,
                                   **base.macro_metrics(calibration, pred)})
    chosen = min(candidate_grid, key=lambda r: r["target_clone_log_loss"])
    raw_test = fitted[chosen["alpha"]][1]
    pred_test = np.clip((1.0 - chosen["persistence_blend"])
                        * np.asarray([r["p"] for r in test])
                        + chosen["persistence_blend"] * raw_test, 0.0, 1.0)
    return pred_test, chosen, candidate_grid, fit_info


def crossfit_history_residuals(train_rows):
    """Make train residual targets without predicting a population from itself."""
    residuals = {}
    populations = sorted({r["population"] for r in train_rows})
    for held in populations:
        inner_train = [r for r in train_rows if r["population"] != held]
        inner_test = [r for r in train_rows if r["population"] == held]
        if not inner_train or not inner_test:
            raise ValueError("Cannot cross-fit history residuals")
        coef = base.fit_history(inner_train)
        pred = base.pred_history(inner_test, coef)
        for row, value in zip(inner_test, pred):
            residuals[id(row)] = row["q"] - float(value)
    return np.asarray([residuals[id(r)] for r in train_rows], dtype=np.float64)


def fit_residual_head(train, calibration, test, history_cal, history_test,
                      projection_dim):
    train_resid = crossfit_history_residuals(train)
    tx = np.vstack([r["z"] for r in train])
    cx = np.vstack([r["z"] for r in calibration])
    vx = np.vstack([r["z"] for r in test])
    txs, cxs, _, _ = base.standardize_features(tx, cx, train)
    _, vxs, _, _ = base.standardize_features(tx, vx, train)
    weights = base.hierarchical_weights(train)
    candidates, fitted, fit_info = [], {}, {}
    for alpha in base.RIDGE_GRID:
        coef = base.fit_ridge(txs, train_resid, weights, alpha)
        cal_correction = np.column_stack((np.ones(len(cxs)), cxs)) @ coef
        test_correction = np.column_stack((np.ones(len(vxs)), vxs)) @ coef
        fitted[alpha] = (cal_correction, test_correction)
        fit_info[str(alpha)] = {"iterations": None, "converged": True}
        for shrinkage in RESIDUAL_SHRINKAGE:
            pred = np.clip(history_cal + shrinkage * cal_correction, 0.0, 1.0)
            candidates.append({"alpha": alpha, "residual_shrinkage": shrinkage,
                               **base.macro_metrics(calibration, pred)})
    chosen = min(candidates, key=lambda r: r["target_clone_log_loss"])
    cal_corr, test_corr = fitted[chosen["alpha"]]
    pred_test = np.clip(history_test + chosen["residual_shrinkage"] * test_corr,
                        0.0, 1.0)
    return pred_test, chosen, candidates, fit_info, train_resid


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
    ensure_unique_keys(rows)

    population_results, fold_results, selections, predictions_out = [], [], [], []
    for heldout in sorted({r["population"] for r in rows}):
        train = [r for r in rows if r["population"] != heldout and r["split"] == "TRAIN_CANDIDATE"]
        calibration = [r for r in rows if r["population"] != heldout and r["split"] == "CALIBRATION_CANDIDATE"]
        test = [r for r in rows if r["population"] == heldout and r["split"] == "CONFIRMATION_CANDIDATE"]
        if not train or not calibration or not test:
            raise ValueError(f"Missing train/calibration/test rows for {heldout}")

        history_coef = base.fit_history(train)
        history_cal = base.pred_history(calibration, history_coef)
        history_blend, history_grid = base.calibrate_blend(calibration, history_cal)
        history_test = np.clip((1 - history_blend) * np.asarray([r["p"] for r in test])
                               + history_blend * base.pred_history(test, history_coef), 0, 1)

        fitted = {}
        for name, objective, feature_fn in (
            ("history_ridge_mse", "mse", feat_history),
            ("joint_ridge_mse", "mse", feat_joint),
            ("history_ridge_bce", "bce", feat_history),
            ("joint_ridge_bce", "bce", feat_joint),
        ):
            pred, selected, grid, info = fit_calibrated_head(
                train, calibration, test, feature_fn, objective)
            fitted[name] = (pred, selected, grid, info)

        residual_pred, residual_selected, residual_grid, residual_info, residual_targets = fit_residual_head(
            train, calibration, test, history_cal, base.pred_history(test, history_coef),
            args.projection_dim)
        pred_map = {
            "persistence": np.asarray([r["p"] for r in test], dtype=np.float64),
            "history_ols": history_test,
            **{name: values[0] for name, values in fitted.items()},
            "history_ols_plus_evo2_residual": residual_pred,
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

        selection = {"heldout_population": heldout,
                     "n_train_rows": len(train), "n_calibration_rows": len(calibration),
                     "n_test_rows": len(test), "history_ols_blend": history_blend,
                     "history_ols_coefficients": json.dumps(history_coef.tolist()),
                     "history_ols_calibration_grid": json.dumps(history_grid),
                     "residual_ridge_alpha": residual_selected["alpha"],
                     "residual_shrinkage": residual_selected["residual_shrinkage"],
                     "residual_calibration_grid": json.dumps(residual_grid),
                     "residual_fit_info": json.dumps(residual_info),
                     "crossfit_residual_mean": float(np.mean(residual_targets)),
                     "crossfit_residual_sd": float(np.std(residual_targets))}
        for name, (_, selected, grid, info) in fitted.items():
            selection[f"{name}_alpha"] = selected["alpha"]
            selection[f"{name}_blend"] = selected["persistence_blend"]
            selection[f"{name}_calibration_grid"] = json.dumps(grid)
            selection[f"{name}_fit_info"] = json.dumps(info)
        selections.append(selection)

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
        ("history_ridge_bce", "history_ridge_mse"),
        ("joint_ridge_bce", "joint_ridge_mse"),
        ("joint_ridge_mse", "history_ridge_mse"),
        ("joint_ridge_bce", "history_ridge_bce"),
        ("history_ols_plus_evo2_residual", "history_ols"),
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
                               values, 74000 + metric_i * 100 + comp_i,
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
                                values, 75000 + model_i * 10 + metric_i,
                                args.bootstrap_replicates)),
                            "n_population_clusters": len(values)})

    # Error breakdown for the previously observed shrinkage toward mid-range
    # predictions. Aggregation follows fold-within-population, then population.
    strata_values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    strata_means = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in predictions_out:
        q = float(row["target_frequency"])
        stratum = "q=0" if q <= 0 else ("q=1" if q >= 1 else "0<q<1")
        group = (row["model"], stratum)
        fold = (row["population"], int(row["cutoff_generation"]),
                int(row["target_generation"]))
        pred = float(row["predicted_frequency"])
        score = base.score({"q": q}, pred)
        for metric, value in score.items():
            strata_values[group][fold][metric].append(value)
        strata_means[group][fold]["target_frequency"].append(q)
        strata_means[group][fold]["predicted_frequency"].append(pred)
    strata_by_population = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    strata_counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for (model, stratum), folds in strata_values.items():
        for fold, metrics in folds.items():
            pop = fold[0]
            for metric, values in metrics.items():
                strata_by_population[(model, stratum)][pop][metric].append(base.mean(values))
            means = strata_means[(model, stratum)][fold]
            for metric, values in means.items():
                strata_by_population[(model, stratum)][pop][metric].append(base.mean(values))
            strata_counts[(model, stratum)][pop]["folds"] += 1
            strata_counts[(model, stratum)][pop]["rows"] += len(
                strata_means[(model, stratum)][fold]["target_frequency"])
    stratified_metrics = []
    for (model, stratum), populations in sorted(strata_by_population.items()):
        metric_names = list(next(iter(populations.values())).keys())
        record = {"model": model, "target_frequency_stratum": stratum,
                  "n_population_clusters": len(populations),
                  "n_folds": sum(strata_counts[(model, stratum)][p]["folds"]
                                 for p in populations),
                  "n_site_allele_rows": sum(strata_counts[(model, stratum)][p]["rows"]
                                             for p in populations)}
        for metric in metric_names:
            record[f"macro_{metric}"] = base.mean([
                base.mean(populations[p][metric]) for p in populations])
        stratified_metrics.append(record)

    output.mkdir(parents=True, exist_ok=True)
    base.write_csv(output / "outer_population_metrics.csv", population_results,
                   list(population_results[0]))
    base.write_csv(output / "outer_fold_metrics.csv", fold_results, list(fold_results[0]))
    base.write_csv(output / "outer_model_selections.csv", selections, list(selections[0]))
    base.write_csv(output / "paired_deltas.csv", deltas, list(deltas[0]))
    base.write_csv(output / "overall_model_metrics.csv", overall, list(overall[0]))
    base.write_csv(output / "heldout_predictions.csv", predictions_out,
                   list(predictions_out[0]))
    base.write_csv(output / "frequency_stratified_metrics.csv", stratified_metrics,
                   list(stratified_metrics[0]))

    report = {
        "status": "EXPLORATORY_OBJECTIVE_AND_EVO2_RESIDUAL_NESTED_LOPO",
        "outer_validation": "Leave one population out; train on other-population TRAIN rows, calibrate on other-population CALIBRATION rows, and score held-out CONFIRMATION rows.",
        "experiment_1": {
            "question": "Does direct probability fitting improve on target-frequency squared-error fitting?",
            "models": ["history_ridge_mse", "history_ridge_bce", "joint_ridge_mse", "joint_ridge_bce"],
            "mse_objective": "weighted squared error between predicted and target allele frequency q",
            "bce_objective": "weighted binary cross-entropy with soft target q; equivalent to average target-clone log loss for each candidate site-allele",
            "same_for_both": "same train-only weighted standardization, Ridge alpha grid, hierarchical weights, persistence-blend grid, and calibration metric",
        },
        "experiment_2": {
            "question": "Can Evo2 explain residuals left by the history OLS forecast?",
            "residual_target": "target q minus cross-fitted history prediction; each training population's history prediction is made by a history model fitted on the other training populations",
            "correction": "clip(history prediction + gamma * Evo2 residual prediction, 0, 1)",
            "gamma_grid": list(RESIDUAL_SHRINKAGE),
            "calibration": "choose alpha and gamma on calibration populations by population-macro target-clone log loss; gamma=0 is the history-only fallback",
        },
        "n_population_clusters": len(population_results),
        "n_forecast_rows": len(rows),
        "n_unique_variants": len(variant_ids),
        "n_confirmation_folds": len({r["fold"] for r in rows if r["split"] == "CONFIRMATION_CANDIDATE"}),
        "evo2": {"model": "evo2_7b", "layer": "blocks.28.mlp.l3",
                  "embedding": "frozen alternate-minus-reference local-window delta",
                  "projection_dimension": args.projection_dim,
                  "projection_seed": args.projection_seed,
                  "inference_rerun": False},
        "input_sha256": {"forecast_rows": sha256_file(rows_path),
                         "variant_index": sha256_file(index_path),
                         "embedding_matrix": sha256_file(embedding_path)},
        "overall_metrics": overall,
        "paired_deltas": deltas,
        "frequency_stratification": "Held-out errors are also summarized separately for observed target frequency q=0, 0<q<1, and q=1, averaging folds within each population and then populations equally.",
        "metric_definitions": {
            "frequency_mae": "within-fold mean absolute error on target frequency q; equal-weight folds within population and populations overall",
            "target_clone_brier": "q*(1-pred)^2+(1-q)*pred^2",
            "target_clone_log_loss": "-q*ln(clip(pred,1e-6,1-1e-6))-(1-q)*ln(1-clip(pred,1e-6,1-1e-6))",
            "paired_delta": "left model minus right model; negative favors left",
        },
        "limitations": [
            "Only cutoff-observed SNP alternate alleles are scored; novel variants and indels are excluded.",
            "There are 12 population clusters; uncertainty intervals resample populations.",
            "Confirmation outcomes were already inspected during prior development, so this remains exploratory rather than a blind test.",
            "Direct soft-label BCE targets observed target-clone frequencies; it does not by itself recover latent population frequencies beyond the sampled clones.",
        ],
        "outputs": ["outer_population_metrics.csv", "outer_fold_metrics.csv",
                    "outer_model_selections.csv", "paired_deltas.csv",
                    "overall_model_metrics.csv", "heldout_predictions.csv",
                    "frequency_stratified_metrics.csv", "report.json"],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
