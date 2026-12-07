#!/usr/bin/env python3
"""Nested-LOPO test of explicit temporal SNP-pair features, with/without Evo2.

For a focal SNP i and partner SNP j, the pair features are the observed joint
carrier frequency at cutoff and its previous-to-cutoff change per 10,000
generations. Candidate directed pairs are selected by recurrence in training
populations only. The same head and nested validation are used for history,
Evo2, pair-history, and shuffled-pair controls.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np


ALPHAS = (0.1, 1.0, 10.0, 100.0)
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
PAIR_KS = (8, 16, 32, 64)
PROJECTION_DIM = 16
METRICS = ("frequency_mae", "target_clone_brier", "target_clone_log_loss")
MODELS = (
    "history_only",
    "history_plus_evo2",
    "history_plus_temporal_pair",
    "history_plus_evo2_temporal_pair",
    "history_plus_shuffled_temporal_pair",
    "history_plus_evo2_shuffled_temporal_pair",
)
SPLIT_TRAIN = "TRAIN_CANDIDATE"
SPLIT_CAL = "CALIBRATION_CANDIDATE"
SPLIT_TEST = "CONFIRMATION_CANDIDATE"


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


def fold_key(row: dict[str, object]) -> tuple[str, int, int, int]:
    return (str(row["population"]), int(row["previous"]), int(row["cutoff"]), int(row["target"]))


def score_row(q: float, pred: float) -> dict[str, float]:
    p = min(max(float(pred), 1e-6), 1 - 1e-6)
    q = float(q)
    return {
        "frequency_mae": abs(float(pred) - q),
        "target_clone_brier": q * (1 - pred) ** 2 + (1 - q) * pred ** 2,
        "target_clone_log_loss": -q * math.log(p) - (1 - q) * math.log(1 - p),
    }


def population_metric_map(rows: list[dict[str, object]], pred: np.ndarray) -> dict[str, dict[str, float]]:
    by_fold: dict[tuple[str, int, int, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row, value in zip(rows, pred):
        for metric, score in score_row(float(row["q"]), float(value)).items():
            by_fold[fold_key(row)][metric].append(score)
    by_pop: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for key, metrics in by_fold.items():
        for metric, values in metrics.items():
            by_pop[key[0]][metric].append(float(np.mean(values)))
    return {pop: {metric: float(np.mean(vals[metric])) for metric in METRICS}
            for pop, vals in by_pop.items()}


def macro_metric(rows: list[dict[str, object]], pred: np.ndarray) -> dict[str, float]:
    by_pop = population_metric_map(rows, pred)
    return {metric: float(np.mean([v[metric] for v in by_pop.values()])) for metric in METRICS}


def weights_for(rows: list[dict[str, object]]) -> np.ndarray:
    folds_by_pop: dict[str, set[tuple[str, int, int, int]]] = defaultdict(set)
    n_by_fold: dict[tuple[str, int, int, int], int] = defaultdict(int)
    for row in rows:
        key = fold_key(row)
        folds_by_pop[key[0]].add(key)
        n_by_fold[key] += 1
    if not rows:
        raise ValueError("Cannot fit on empty rows")
    n_pop = len(folds_by_pop)
    return np.asarray([
        1.0 / n_pop / len(folds_by_pop[fold_key(r)[0]]) / n_by_fold[fold_key(r)]
        for r in rows
    ], dtype=np.float64)


def standardize(train_x: np.ndarray, other_x: np.ndarray,
                train_rows: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray]:
    weights = weights_for(train_rows)
    mu = np.sum(train_x * weights[:, None], axis=0)
    var = np.sum(((train_x - mu) ** 2) * weights[:, None], axis=0)
    scale = np.sqrt(np.maximum(var, 1e-12))
    return (train_x - mu) / scale, (other_x - mu) / scale


def fit_ridge(x: np.ndarray, y: np.ndarray, weights: np.ndarray, alpha: float) -> np.ndarray:
    design = np.column_stack((np.ones(len(x)), x))
    gram = design.T @ (weights[:, None] * design)
    rhs = design.T @ (weights * y)
    gram[1:, 1:] += alpha * np.eye(gram.shape[1] - 1)
    return np.linalg.solve(gram, rhs)


def ridge_predict(x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    return np.clip(np.column_stack((np.ones(len(x)), x)) @ coef, 0.0, 1.0)


def make_pair_stats(genotype_rows: list[dict[str, str]], rows: list[dict[str, object]], seed: int):
    rows_by_fold: dict[tuple[str, int, int, int], list[dict[str, str]]] = defaultdict(list)
    for item in genotype_rows:
        key = (item["population"].strip(), int(item["previous_generation"]),
               int(item["cutoff_generation"]), int(item["target_generation"]))
        rows_by_fold[key].append(item)
    variants_by_fold: dict[tuple[str, int, int, int], set[str]] = defaultdict(set)
    for row in rows:
        variants_by_fold[fold_key(row)].add(str(row["variant"]))

    stats = {"real": {}, "shuffled": {}}
    counts = {}
    rng = np.random.default_rng(seed)
    for fold, var_set in variants_by_fold.items():
        entries = rows_by_fold.get(fold, [])
        vars_sorted = sorted(var_set)
        if not entries:
            raise ValueError(f"No temporal genotypes for fold {fold}")
        matrices = {}
        n_clones = {}
        for role in ("previous", "cutoff"):
            role_rows = [r for r in entries if r["snapshot_role"].strip() == role]
            clones = sorted({r["clone_id"].strip() for r in role_rows})
            if not clones:
                raise ValueError(f"No {role} clones for fold {fold}")
            ci = {clone: j for j, clone in enumerate(clones)}
            vi = {var: j for j, var in enumerate(vars_sorted)}
            matrix = np.full((len(clones), len(vars_sorted)), -1, dtype=np.int8)
            for item in role_rows:
                var = item["variant_id"].strip()
                if var not in vi:
                    continue
                i, j = ci[item["clone_id"].strip()], vi[var]
                value = int(item["alt_present"])
                if value not in (0, 1):
                    raise ValueError(f"Invalid alt_present value: {value}")
                if matrix[i, j] not in (-1, value):
                    raise ValueError(f"Conflicting genotype for {fold}/{role}/{clones[i]}/{var}")
                matrix[i, j] = value
            if np.any(matrix < 0):
                raise ValueError(f"Incomplete {role} clone-by-variant matrix for {fold}: {int(np.count_nonzero(matrix < 0))} cells")
            matrices[role] = matrix.astype(np.float64)
            n_clones[role] = len(clones)
        previous, cutoff = matrices["previous"], matrices["cutoff"]
        if int(fold[2]) <= int(fold[1]):
            raise ValueError(f"Cutoff must follow previous snapshot for fold {fold}")
        gap = int(fold[2]) - int(fold[1])
        prev_joint = previous.T @ previous / n_clones["previous"]
        cut_joint = cutoff.T @ cutoff / n_clones["cutoff"]
        prev_marginal = previous.mean(axis=0)
        cut_marginal = cutoff.mean(axis=0)
        # Excess co-carriage D_ij = P(i,j) - P(i)P(j) removes the pair signal
        # expected from the two marginal allele frequencies alone.
        prev_excess = prev_joint - np.outer(prev_marginal, prev_marginal)
        cut_excess = cut_joint - np.outer(cut_marginal, cut_marginal)
        excess_trend = (cut_excess - prev_excess) * 10000.0 / gap
        np.fill_diagonal(prev_excess, 0.0)
        np.fill_diagonal(cut_excess, 0.0)
        np.fill_diagonal(excess_trend, 0.0)
        target = stats["real"]
        for i, focal in enumerate(vars_sorted):
            partner_values = {}
            for j, partner in enumerate(vars_sorted):
                if i == j:
                    continue
                if abs(prev_excess[i, j]) > 1e-12 or abs(cut_excess[i, j]) > 1e-12:
                    partner_values[partner] = (float(cut_excess[i, j]), float(excess_trend[i, j]))
            target[(fold, focal)] = partner_values

        # Null control: independently permute clone labels for each SNP within each
        # snapshot. This keeps each SNP's sample frequency but breaks pair matching.
        shuffled_matrices = {}
        for role, matrix in matrices.items():
            shuffled = matrix.copy()
            for j in range(shuffled.shape[1]):
                shuffled[:, j] = shuffled[rng.permutation(shuffled.shape[0]), j]
            shuffled_matrices[role] = shuffled
        sp_joint = shuffled_matrices["previous"].T @ shuffled_matrices["previous"] / n_clones["previous"]
        sc_joint = shuffled_matrices["cutoff"].T @ shuffled_matrices["cutoff"] / n_clones["cutoff"]
        sp_marginal = shuffled_matrices["previous"].mean(axis=0)
        sc_marginal = shuffled_matrices["cutoff"].mean(axis=0)
        sp = sp_joint - np.outer(sp_marginal, sp_marginal)
        sc = sc_joint - np.outer(sc_marginal, sc_marginal)
        st = (sc - sp) * 10000.0 / gap
        np.fill_diagonal(sp, 0.0)
        np.fill_diagonal(sc, 0.0)
        np.fill_diagonal(st, 0.0)
        target = stats["shuffled"]
        for i, focal in enumerate(vars_sorted):
            partner_values = {}
            for j, partner in enumerate(vars_sorted):
                if i == j:
                    continue
                if abs(sp[i, j]) > 1e-12 or abs(sc[i, j]) > 1e-12:
                    partner_values[partner] = (float(sc[i, j]), float(st[i, j]))
            target[(fold, focal)] = partner_values
        counts[fold] = {"previous_clones": n_clones["previous"], "cutoff_clones": n_clones["cutoff"],
                        "n_candidate_variants": len(vars_sorted)}
    return stats, counts


def select_pairs(train_rows: list[dict[str, object]], pair_stats: dict,
                 min_pop_support: int = 2) -> list[tuple[str, str]]:
    train_folds = {fold_key(r) for r in train_rows}
    pops_by_pair: dict[tuple[str, str], set[str]] = defaultdict(set)
    mass_by_pair: dict[tuple[str, str], float] = defaultdict(float)
    for (fold, focal), partners in pair_stats.items():
        if fold not in train_folds:
            continue
        for partner, (cut_joint, trend) in partners.items():
            pair = (focal, partner)
            pops_by_pair[pair].add(fold[0])
            mass_by_pair[pair] += abs(cut_joint) + abs(trend)
    eligible = [pair for pair, pops in pops_by_pair.items() if len(pops) >= min_pop_support]
    if not eligible:
        eligible = list(pops_by_pair)
    return sorted(eligible, key=lambda pair: (
        -len(pops_by_pair[pair]), -mass_by_pair[pair], pair[0], pair[1]
    ))


def feature_matrix(rows: list[dict[str, object]], model: str, pair_vocab: list[tuple[str, str]],
                   pair_stats: dict[str, dict]) -> np.ndarray:
    arrays = [np.asarray([[float(r["p"]), float(r["trend"])] for r in rows], dtype=np.float64)]
    if "evo2" in model:
        arrays.append(np.vstack([r["evo"] for r in rows]))
    if "temporal_pair" in model:
        pair_x = np.zeros((len(rows), 2 * len(pair_vocab)), dtype=np.float64)
        for i, row in enumerate(rows):
            key = (fold_key(row), str(row["variant"]))
            values = pair_stats.get(key, {})
            for pair_j, (focal, partner) in enumerate(pair_vocab):
                if focal != row["variant"]:
                    continue
                if partner in values:
                    pair_x[i, 2 * pair_j] = values[partner][0]       # cutoff joint frequency
                    pair_x[i, 2 * pair_j + 1] = values[partner][1]   # change per 10k generations
        arrays.append(pair_x)
    return np.column_stack(arrays)


def bootstrap_ci(values: list[float], rng: random.Random, n_boot: int) -> tuple[float, float]:
    draws = sorted(float(np.mean([values[rng.randrange(len(values))] for _ in values]))
                   for _ in range(n_boot))
    return draws[int(0.025 * n_boot)], draws[min(int(0.975 * n_boot), n_boot - 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--embeddings-dir", type=Path, required=True)
    parser.add_argument("--genotypes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projection-dim", type=int, default=PROJECTION_DIM)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--bootstrap-replicates", type=int, default=20000)
    parser.add_argument("--min-pair-pop-support", type=int, default=2)
    args = parser.parse_args()
    if args.projection_dim < 1 or args.bootstrap_replicates < 100 or args.min_pair_pop_support < 1:
        raise ValueError("Invalid projection, bootstrap, or pair-support setting")
    input_dir = args.input_dir.expanduser().resolve()
    embeddings_dir = args.embeddings_dir.expanduser().resolve()
    genotypes_path = args.genotypes.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be absent or empty: {output}")

    forecast_path = input_dir / "forecast_rows.csv"
    context_map_path = input_dir / "context_map.csv"
    embedding_path = embeddings_dir / "variant_embedding_delta.npy"
    embedding_index_path = embeddings_dir / "embedded_variant_index.csv"
    for path in (forecast_path, context_map_path, embedding_path, embedding_index_path, genotypes_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    raw_forecast, context_map, embedded_index, genotype_rows = (
        read_csv(forecast_path), read_csv(context_map_path),
        read_csv(embedding_index_path), read_csv(genotypes_path)
    )
    if not raw_forecast or not context_map or not embedded_index or not genotype_rows:
        raise ValueError("A required input CSV is empty")
    required = {"population", "split", "previous_generation", "cutoff_generation", "target_generation",
                "cutoff_frequency", "trend_per_10k", "target_frequency", "evo2_variant_id"}
    if required - set(raw_forecast[0]):
        raise ValueError(f"forecast_rows.csv missing columns: {sorted(required - set(raw_forecast[0]))}")

    rows: list[dict[str, object]] = []
    for line_no, raw in enumerate(raw_forecast, 2):
        split = raw["split"].strip()
        if split not in (SPLIT_TRAIN, SPLIT_CAL, SPLIT_TEST):
            raise ValueError(f"Unexpected split {split!r} at forecast row {line_no}")
        pop = raw["population"].strip()
        previous = int(raw["previous_generation"])
        cutoff = int(raw["cutoff_generation"])
        target = int(raw["target_generation"])
        if not previous < cutoff < target:
            raise ValueError(f"Invalid generation order at forecast row {line_no}")
        rows.append({
            "population": pop, "split": split, "previous": previous,
            "cutoff": cutoff, "target": target,
            "fold": (pop, previous, cutoff, target),
            "variant": raw["evo2_variant_id"].strip(),
            "p": float(raw["cutoff_frequency"]),
            "trend": float(raw["trend_per_10k"]),
            "q": float(raw["target_frequency"]),
        })

    # Load and validate context embeddings; projection is fixed and label-independent.
    context_ids = [r["context_id"] for r in embedded_index]
    if len(set(context_ids)) != len(context_ids):
        raise ValueError("Duplicate context_id in embedded_variant_index.csv")
    context_to_i = {cid: i for i, cid in enumerate(context_ids)}
    embeddings = np.load(embedding_path, mmap_mode="r")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(context_ids):
        raise ValueError("Embedding matrix shape does not match embedded_variant_index.csv")
    if args.projection_dim > embeddings.shape[1]:
        raise ValueError("projection-dim exceeds embedding dimension")
    rng_e = np.random.default_rng(args.seed)
    proj = rng_e.normal(0.0, 1.0 / math.sqrt(args.projection_dim),
                        size=(embeddings.shape[1], args.projection_dim)).astype(np.float32)
    projected = np.asarray(embeddings @ proj, dtype=np.float64)
    map_lookup = {}
    for item in context_map:
        key = (item["population"].strip(), int(item["cutoff_generation"]),
               int(item["target_generation"]), item["evo2_variant_id"].strip())
        if key in map_lookup:
            raise ValueError(f"Duplicate context map key: {key}")
        cids = [v for v in item["context_ids"].split(";") if v]
        if not cids or any(v not in context_to_i for v in cids):
            raise ValueError(f"Missing embedding context for {key}")
        map_lookup[key] = cids
    for row in rows:
        key = (row["population"], row["cutoff"], row["target"], row["variant"])
        if key not in map_lookup:
            raise ValueError(f"No embedding context for forecast row {key}")
        row["evo"] = projected[[context_to_i[cid] for cid in map_lookup[key]]].mean(axis=0)

    pair_stats, fold_counts = make_pair_stats(genotype_rows, rows, args.seed + 1)
    populations = sorted({str(r["population"]) for r in rows})
    heldout_predictions: list[dict[str, object]] = []
    selections: list[dict[str, object]] = []
    selected_pairs_out: list[dict[str, object]] = []
    per_pop_model: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    confirmation_folds = set()

    for heldout in populations:
        train = [r for r in rows if r["population"] != heldout and r["split"] == SPLIT_TRAIN]
        calibration = [r for r in rows if r["population"] != heldout and r["split"] == SPLIT_CAL]
        test = [r for r in rows if r["population"] == heldout and r["split"] == SPLIT_TEST]
        if not train or not calibration or not test:
            raise ValueError(f"Held-out population {heldout} lacks train/calibration/test rows")
        confirmation_folds.update(fold_key(r) for r in test)
        # Select pair identities once from real training snapshots, then use the
        # exact same vocabulary for the matched shuffled control.
        train_pairs = select_pairs(train, pair_stats["real"], args.min_pair_pop_support)

        preds_by_model = {"persistence": np.asarray([r["p"] for r in test], dtype=float)}
        for model in MODELS:
            is_pair = "temporal_pair" in model
            condition = "shuffled" if "shuffled" in model else "real"
            candidate_pairs = train_pairs if is_pair else []
            if is_pair:
                pair_ks = sorted(set([0] + [min(k, len(candidate_pairs)) for k in PAIR_KS]))
            else:
                pair_ks = [0]
            best = None
            best_pred = None
            best_pair_vocab = []
            best_details = None
            for k in pair_ks:
                pair_vocab = candidate_pairs[:k]
                x_train = feature_matrix(train, model, pair_vocab, pair_stats[condition])
                x_cal = feature_matrix(calibration, model, pair_vocab, pair_stats[condition])
                x_train_s, x_cal_s = standardize(x_train, x_cal, train)
                y = np.asarray([r["q"] for r in train], dtype=np.float64)
                train_w = weights_for(train)
                for alpha in ALPHAS:
                    coef = fit_ridge(x_train_s, y, train_w, alpha)
                    cal_raw = ridge_predict(x_cal_s, coef)
                    for blend in BLENDS:
                        cal_pred = np.clip(
                            (1.0 - blend) * np.asarray([r["p"] for r in calibration]) + blend * cal_raw,
                            0.0, 1.0,
                        )
                        cal_logloss = macro_metric(calibration, cal_pred)["target_clone_log_loss"]
                        candidate = (cal_logloss, k, alpha, blend)
                        if best is None or candidate < best:
                            best = candidate
                            best_pair_vocab = list(pair_vocab)
                            best_details = (x_train, x_cal, coef, alpha, blend, k)
            if best is None or best_details is None:
                raise RuntimeError(f"No calibrated model candidate for {heldout}/{model}")
            cal_logloss, chosen_k, alpha, blend = best
            # Refit the selected model on train rows (same as calibration selection fit),
            # then score held-out confirmation rows.
            x_train, _x_cal, _coef, _a, _b, _k = best_details
            x_test = feature_matrix(test, model, best_pair_vocab, pair_stats[condition])
            x_train_s, x_test_s = standardize(x_train, x_test, train)
            coef = fit_ridge(x_train_s, np.asarray([r["q"] for r in train], dtype=float),
                             weights_for(train), alpha)
            test_raw = ridge_predict(x_test_s, coef)
            test_pred = np.clip((1.0 - blend) * np.asarray([r["p"] for r in test]) + blend * test_raw,
                                0.0, 1.0)
            preds_by_model[model] = test_pred
            selections.append({
                "heldout_population": heldout, "model": model,
                "pair_condition": condition if is_pair else "none",
                "selected_pair_count": len(best_pair_vocab),
                "selected_alpha": alpha, "selected_persistence_blend": blend,
                "calibration_macro_target_clone_log_loss": cal_logloss,
                "n_train_rows": len(train), "n_calibration_rows": len(calibration), "n_test_rows": len(test),
            })
            for rank, (focal, partner) in enumerate(best_pair_vocab, 1):
                selected_pairs_out.append({
                    "heldout_population": heldout, "model": model, "rank": rank,
                    "focal_variant_id": focal, "partner_variant_id": partner,
                    "pair_condition": condition,
                })

        for model, predictions in preds_by_model.items():
            metrics = population_metric_map(test, predictions).get(heldout)
            if metrics is None:
                raise ValueError(f"No held-out metrics for {heldout}/{model}")
            per_pop_model[model][heldout] = metrics
            for row, value in zip(test, predictions):
                heldout_predictions.append({
                    "population": heldout, "previous_generation": row["previous"],
                    "cutoff_generation": row["cutoff"], "target_generation": row["target"],
                    "variant_id": row["variant"], "target_frequency": row["q"],
                    "prediction": float(value), "model": model,
                })

    comparisons = [
        ("history_plus_temporal_pair_minus_history_only", "history_plus_temporal_pair", "history_only"),
        ("history_plus_evo2_temporal_pair_minus_history_plus_evo2", "history_plus_evo2_temporal_pair", "history_plus_evo2"),
        ("history_plus_evo2_minus_history_only", "history_plus_evo2", "history_only"),
        ("real_pair_minus_shuffled_pair", "history_plus_temporal_pair", "history_plus_shuffled_temporal_pair"),
        ("real_pair_evo2_minus_shuffled_pair_evo2", "history_plus_evo2_temporal_pair", "history_plus_evo2_shuffled_temporal_pair"),
        ("history_plus_shuffled_pair_minus_history_only", "history_plus_shuffled_temporal_pair", "history_only"),
    ]
    rng_boot = random.Random(args.seed + 4)
    delta_rows = []
    for name, left, right in comparisons:
        for metric in METRICS:
            deltas = [per_pop_model[left][pop][metric] - per_pop_model[right][pop][metric]
                      for pop in populations]
            lo, hi = bootstrap_ci(deltas, rng_boot, args.bootstrap_replicates)
            delta_rows.append({
                "comparison": name, "metric": metric,
                "mean_paired_population_delta": float(np.mean(deltas)),
                "population_cluster_bootstrap_95pct_ci": json.dumps([lo, hi]),
                "n_population_clusters": len(populations), "negative_favors_left": True,
            })

    overall_rows = []
    population_rows = []
    for model in ("persistence",) + MODELS:
        for pop in populations:
            for metric in METRICS:
                population_rows.append({"model": model, "population": pop, "metric": metric,
                                        "value": per_pop_model[model][pop][metric]})
        for metric in METRICS:
            vals = [per_pop_model[model][pop][metric] for pop in populations]
            overall_rows.append({"model": model, "metric": metric,
                                 "mean_over_heldout_populations": float(np.mean(vals)),
                                 "n_population_clusters": len(populations)})

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "heldout_predictions.csv", heldout_predictions,
              ["population", "previous_generation", "cutoff_generation", "target_generation",
               "variant_id", "target_frequency", "prediction", "model"])
    write_csv(output / "outer_model_selections.csv", selections,
              ["heldout_population", "model", "pair_condition", "selected_pair_count", "selected_alpha",
               "selected_persistence_blend", "calibration_macro_target_clone_log_loss",
               "n_train_rows", "n_calibration_rows", "n_test_rows"])
    write_csv(output / "outer_selected_pairs.csv", selected_pairs_out,
              ["heldout_population", "model", "rank", "focal_variant_id", "partner_variant_id", "pair_condition"])
    write_csv(output / "paired_population_deltas.csv", delta_rows,
              ["comparison", "metric", "mean_paired_population_delta",
               "population_cluster_bootstrap_95pct_ci", "n_population_clusters", "negative_favors_left"])
    write_csv(output / "overall_model_metrics.csv", overall_rows,
              ["model", "metric", "mean_over_heldout_populations", "n_population_clusters"])
    write_csv(output / "population_model_metrics.csv", population_rows,
              ["model", "population", "metric", "value"])

    inputs = {
        "forecast_rows": forecast_path,
        "context_map": context_map_path,
        "embedding_index": embedding_index_path,
        "embeddings": embedding_path,
        "temporal_genotypes": genotypes_path,
    }
    report = {
        "status": "EXPLORATORY_LTEE_EXPLICIT_TEMPORAL_PAIR_LOPO",
        "question": "Do recurrent, explicitly identified SNP-pair co-occurrence trajectories improve held-out population frequency forecasts?",
        "pair_features": ["excess co-carriage at cutoff: P(i,j)-P(i)P(j)", "previous-to-cutoff change in excess co-carriage per 10,000 generations"],
        "pair_selection": f"Top recurrent directed pairs selected using real training snapshots only; pair must show nonzero excess co-carriage in at least {args.min_pair_pop_support} training populations when available; K selected on calibration rows. The same pair identities are used in the shuffled control.",
        "null_control": "Independently permute clone labels for each SNP within each snapshot; preserves marginal frequencies and disrupts co-carriage. One fixed shuffle realization per fold, using the same selected pair identities as the real-pair models.",
        "head": "Weighted ridge regression on fractional target frequency; pair count K, alpha, and persistence blend selected by calibration population-macro target-clone log loss.",
        "validation": "Nested leave-one-population-out; train and calibrate on other populations; score held-out confirmation rows only.",
        "n_rows": len(rows), "n_confirmation_folds": len(confirmation_folds),
        "n_populations": len(populations), "n_unique_variants": len({r["variant"] for r in rows}),
        "projection_dim": args.projection_dim, "seed": args.seed,
        "snapshot_clone_counts_by_fold": {"|".join(map(str, k)): v for k, v in fold_counts.items()},
        "limitations": [
            "Observed co-carriage is not proof of biological epistasis or a causal interaction.",
            "The previous and cutoff samples are independent clone snapshots; clones are not treated as ancestor-descendant trajectories.",
            "Many snapshots have few sampled clones, so pair frequencies are coarse.",
            "Only SNPs are included; indels and structural variants are omitted.",
            "The shuffled control is one diagnostic realization, not a permutation p-value.",
            "Only 12 population clusters; results are exploratory and confirmation outcomes were previously inspected.",
            "Evo2 embeddings are frozen and reused; no new Evo2 inference or fine-tuning occurs.",
        ],
        "sha256": {name: sha256_file(path) for name, path in inputs.items()},
        "outputs": ["heldout_predictions.csv", "outer_model_selections.csv", "outer_selected_pairs.csv",
                    "paired_population_deltas.csv", "overall_model_metrics.csv", "population_model_metrics.csv"],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
