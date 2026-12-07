#!/usr/bin/env python3
"""Nested-LOPO LTEE test of clone co-occurrence features, with/without Evo2.

Inputs are the C7X bundle, C7X frozen Evo2 clone-context embeddings, and the
cutoff_clone_variant_genotypes.csv exported by stage42c7ae_prepare_clone_genotypes.py.
The fitted head is weighted ridge regression on fractional target frequency,
with alpha and a persistence blend selected on calibration rows only.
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


SPLITS = ("TRAIN_CANDIDATE", "CALIBRATION_CANDIDATE", "CONFIRMATION_CANDIDATE")
ALPHAS = (0.1, 1.0, 10.0, 100.0)
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
METRICS = ("frequency_mae", "target_clone_brier", "target_clone_log_loss")
MODEL_ORDER = (
    "history_only",
    "history_plus_dependency",
    "history_plus_evo2",
    "history_plus_evo2_dependency",
    "history_plus_shuffled_dependency",
    "history_plus_evo2_shuffled_dependency",
)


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


def fold_key(row: dict[str, object]) -> tuple[str, int, int]:
    return (str(row["population"]), int(row["cutoff"]), int(row["target"]))


def row_score(q: float, pred: float) -> dict[str, float]:
    p = min(max(float(pred), 1e-6), 1 - 1e-6)
    q = float(q)
    return {
        "frequency_mae": abs(float(pred) - q),
        "target_clone_brier": q * (1 - pred) ** 2 + (1 - q) * pred ** 2,
        "target_clone_log_loss": -q * math.log(p) - (1 - q) * math.log(1 - p),
    }


def macro_by_population(rows: list[dict[str, object]], predictions: np.ndarray) -> dict[str, float]:
    fold_scores: dict[tuple[str, int, int], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row, pred in zip(rows, predictions):
        key = fold_key(row)
        for metric, value in row_score(float(row["q"]), float(pred)).items():
            fold_scores[key][metric].append(value)
    pop_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (population, _cutoff, _target), metrics in fold_scores.items():
        for metric, values in metrics.items():
            pop_scores[population][metric].append(float(np.mean(values)))
    return {
        metric: float(np.mean([np.mean(scores[metric]) for scores in pop_scores.values()]))
        for metric in METRICS
    }


def population_metrics(rows: list[dict[str, object]], predictions: np.ndarray) -> dict[str, dict[str, float]]:
    by_fold: dict[tuple[str, int, int], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row, pred in zip(rows, predictions):
        key = fold_key(row)
        for metric, value in row_score(float(row["q"]), float(pred)).items():
            by_fold[key][metric].append(value)
    by_pop: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (population, _cutoff, _target), metrics in by_fold.items():
        for metric, values in metrics.items():
            by_pop[population][metric].append(float(np.mean(values)))
    return {
        pop: {metric: float(np.mean(values[metric])) for metric in METRICS}
        for pop, values in by_pop.items()
    }


def hierarchical_weights(rows: list[dict[str, object]]) -> np.ndarray:
    folds_by_pop: dict[str, set[tuple[str, int, int]]] = defaultdict(set)
    count_by_fold: dict[tuple[str, int, int], int] = defaultdict(int)
    for row in rows:
        key = fold_key(row)
        folds_by_pop[str(row["population"])].add(key)
        count_by_fold[key] += 1
    if not rows:
        raise ValueError("Cannot weight empty rows")
    n_pops = len(folds_by_pop)
    weights = []
    for row in rows:
        pop = str(row["population"])
        key = fold_key(row)
        weights.append(1.0 / n_pops / len(folds_by_pop[pop]) / count_by_fold[key])
    return np.asarray(weights, dtype=np.float64)


def standardize(train_x: np.ndarray, other_x: np.ndarray, train_rows: list[dict[str, object]]):
    weights = hierarchical_weights(train_rows)
    mu = np.sum(train_x * weights[:, None], axis=0)
    var = np.sum(((train_x - mu) ** 2) * weights[:, None], axis=0)
    scale = np.sqrt(np.maximum(var, 1e-12))
    return (train_x - mu) / scale, (other_x - mu) / scale


def fit_ridge(train_x: np.ndarray, y: np.ndarray, weights: np.ndarray, alpha: float) -> np.ndarray:
    x = np.column_stack((np.ones(len(train_x)), train_x))
    gram = x.T @ (weights[:, None] * x)
    rhs = x.T @ (weights * y)
    gram[1:, 1:] += alpha * np.eye(gram.shape[1] - 1)
    return np.linalg.solve(gram, rhs)


def predict_ridge(x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    return np.clip(np.column_stack((np.ones(len(x)), x)) @ coef, 0.0, 1.0)


def make_features(input_dir: Path, embeddings_dir: Path, genotypes_path: Path,
                  projection_dim: int, seed: int):
    forecast_path = input_dir / "forecast_rows.csv"
    context_map_path = input_dir / "context_map.csv"
    variant_index_path = input_dir / "variant_index.csv"
    embedding_path = embeddings_dir / "variant_embedding_delta.npy"
    embedded_index_path = embeddings_dir / "embedded_variant_index.csv"
    for path in (forecast_path, context_map_path, variant_index_path, embedding_path,
                 embedded_index_path, genotypes_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    raw_rows = read_csv(forecast_path)
    raw_maps = read_csv(context_map_path)
    embedded_index = read_csv(embedded_index_path)
    variant_index = read_csv(variant_index_path)
    genotype_rows = read_csv(genotypes_path)
    if not raw_rows or not raw_maps or not embedded_index or not genotype_rows:
        raise ValueError("One or more required input tables are empty")

    req_rows = {"population", "split", "cutoff_generation", "target_generation",
                "cutoff_frequency", "trend_per_10k", "target_frequency", "evo2_variant_id"}
    if req_rows - set(raw_rows[0]):
        raise ValueError(f"forecast_rows.csv missing: {sorted(req_rows - set(raw_rows[0]))}")
    req_map = {"population", "cutoff_generation", "target_generation", "evo2_variant_id", "context_ids"}
    if req_map - set(raw_maps[0]):
        raise ValueError(f"context_map.csv missing: {sorted(req_map - set(raw_maps[0]))}")
    req_idx = {"context_id", "variant_id", "population", "cutoff_generation",
               "target_generation", "clone_id", "sequence_id", "position_1based", "alternate_allele"}
    if req_idx - set(variant_index[0]):
        raise ValueError(f"variant_index.csv missing: {sorted(req_idx - set(variant_index[0]))}")
    req_gen = {"context_id", "population", "cutoff_generation", "target_generation",
               "clone_id", "variant_id", "alt_present"}
    if req_gen - set(genotype_rows[0]):
        raise ValueError(f"genotype table missing: {sorted(req_gen - set(genotype_rows[0]))}")

    emb_ids = [r["context_id"] for r in embedded_index]
    if len(set(emb_ids)) != len(emb_ids):
        raise ValueError("Duplicate context_id in embedded_variant_index.csv")
    context_to_index = {cid: i for i, cid in enumerate(emb_ids)}
    embeddings = np.load(embedding_path, mmap_mode="r")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(emb_ids):
        raise ValueError("Embedding matrix rows do not match embedded_variant_index.csv")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding matrix contains non-finite values")
    if projection_dim > embeddings.shape[1]:
        raise ValueError("Projection dimension exceeds embedding dimension")
    rng_e = np.random.default_rng(seed)
    proj_e = rng_e.normal(0.0, 1.0 / math.sqrt(projection_dim),
                          size=(embeddings.shape[1], projection_dim)).astype(np.float32)
    projected_e = np.asarray(embeddings @ proj_e, dtype=np.float64)

    map_lookup = {}
    for row in raw_maps:
        key = (row["population"].strip(), int(row["cutoff_generation"]),
               int(row["target_generation"]), row["evo2_variant_id"].strip())
        if key in map_lookup:
            raise ValueError(f"Duplicate context-map key {key}")
        cids = [cid for cid in row["context_ids"].split(";") if cid]
        if not cids or any(cid not in context_to_index for cid in cids):
            raise ValueError(f"Missing embedding context(s) for key {key}")
        map_lookup[key] = cids

    rows: list[dict[str, object]] = []
    for line_no, raw in enumerate(raw_rows, 2):
        split = raw["split"].strip()
        if split not in SPLITS:
            raise ValueError(f"Unexpected split {split!r} at forecast row {line_no}")
        pop = raw["population"].strip()
        cutoff = int(raw["cutoff_generation"])
        target = int(raw["target_generation"])
        var = raw["evo2_variant_id"].strip()
        key = (pop, cutoff, target, var)
        if key not in map_lookup:
            raise ValueError(f"No context-map row for forecast key {key}")
        cids = map_lookup[key]
        z = np.mean(projected_e[[context_to_index[cid] for cid in cids]], axis=0)
        p = float(raw["cutoff_frequency"])
        q = float(raw["target_frequency"])
        if not (0 <= p <= 1 and 0 <= q <= 1):
            raise ValueError(f"Frequency outside [0,1] at row {line_no}")
        rows.append({
            "population": pop, "split": split, "cutoff": cutoff, "target": target,
            "fold": (pop, cutoff, target), "variant": var,
            "p": p, "trend": float(raw["trend_per_10k"]), "q": q,
            "evo": z,
        })

    # Validate that the genotype export corresponds exactly to the clone-context index.
    idx_by_context = {r["context_id"]: r for r in variant_index}
    gen_by_context = {r["context_id"]: r for r in genotype_rows}
    if len(idx_by_context) != len(variant_index) or len(gen_by_context) != len(genotype_rows):
        raise ValueError("Duplicate context_id in variant index or genotype table")
    if set(idx_by_context) != set(gen_by_context):
        raise ValueError("Genotype context IDs do not exactly match variant_index.csv")
    for cid, idx in idx_by_context.items():
        gen = gen_by_context[cid]
        for name in ("population", "cutoff_generation", "target_generation", "clone_id", "variant_id"):
            if idx[name].strip() != gen[name].strip():
                raise ValueError(f"Genotype/index mismatch at {cid}, field {name}")

    all_variants = sorted({r["variant"] for r in rows})
    variant_to_col = {v: i for i, v in enumerate(all_variants)}
    rng_d = np.random.default_rng(seed + 1)
    proj_d = rng_d.choice(np.asarray([-1.0, 1.0]), size=(len(all_variants), projection_dim))
    proj_d = proj_d / math.sqrt(projection_dim)

    geno_by_fold: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for gen in genotype_rows:
        fold = (gen["population"].strip(), int(gen["cutoff_generation"]), int(gen["target_generation"]))
        geno_by_fold[fold].append(gen)
    variants_by_fold: dict[tuple[str, int, int], set[str]] = defaultdict(set)
    for row in rows:
        variants_by_fold[fold_key(row)].add(str(row["variant"]))

    dep_lookup: dict[tuple[str, int, int, str], np.ndarray] = {}
    shuffled_lookup: dict[tuple[str, int, int, str], np.ndarray] = {}
    rng_shuffle = np.random.default_rng(seed + 2)
    for fold, fold_vars in variants_by_fold.items():
        entries = geno_by_fold.get(fold, [])
        clones = sorted({r["clone_id"].strip() for r in entries})
        var_list = sorted(fold_vars)
        if not clones:
            raise ValueError(f"No cutoff clone genotypes for fold {fold}")
        clone_col = {clone: i for i, clone in enumerate(clones)}
        var_col = {var: i for i, var in enumerate(var_list)}
        g = np.full((len(clones), len(var_list)), -1, dtype=np.int8)
        for gen in entries:
            var = gen["variant_id"].strip()
            if var not in var_col:
                continue
            ci = clone_col[gen["clone_id"].strip()]
            vi = var_col[var]
            value = int(gen["alt_present"])
            if value not in (0, 1):
                raise ValueError(f"Invalid alt_present value {value}")
            if g[ci, vi] not in (-1, value):
                raise ValueError(f"Conflicting genotype rows for {fold}, {gen['clone_id']}, {var}")
            g[ci, vi] = value
        if np.any(g < 0):
            missing = int(np.count_nonzero(g < 0))
            raise ValueError(f"Incomplete clone-by-variant matrix for {fold}: {missing} missing cells")
        g = g.astype(np.float64)
        r = proj_d[[variant_to_col[v] for v in var_list]].copy()
        # The focal allele's own feature is excluded: dependency means co-carriage
        # with other variants, not a second encoding of its marginal frequency.
        hap_proj = g @ r
        g_shuf = g.copy()
        for j in range(g_shuf.shape[1]):
            g_shuf[:, j] = g_shuf[rng_shuffle.permutation(len(clones)), j]
        hap_proj_shuf = g_shuf @ r
        for j, var in enumerate(var_list):
            r_self = r[j]
            focal = g[:, j]
            focal_shuf = g_shuf[:, j]
            d = (focal[:, None] * hap_proj).mean(axis=0) - focal.mean() * r_self
            ds = (focal_shuf[:, None] * hap_proj_shuf).mean(axis=0) - focal_shuf.mean() * r_self
            key = (*fold, var)
            dep_lookup[key] = d
            shuffled_lookup[key] = ds

    for row in rows:
        key = (*fold_key(row), str(row["variant"]))
        row["dependency"] = dep_lookup[key]
        row["shuffled_dependency"] = shuffled_lookup[key]
    return rows, {
        "forecast_rows": forecast_path,
        "context_map": context_map_path,
        "variant_index": variant_index_path,
        "genotypes": genotypes_path,
        "embedding_index": embedded_index_path,
        "embeddings": embedding_path,
    }, len(all_variants)


def feature_matrix(rows: list[dict[str, object]], model: str) -> np.ndarray:
    cols = [np.asarray([[float(r["p"]), float(r["trend"])] for r in rows])]
    if "evo2" in model:
        cols.append(np.vstack([r["evo"] for r in rows]))
    if "dependency" in model:
        key = "shuffled_dependency" if "shuffled" in model else "dependency"
        cols.append(np.vstack([r[key] for r in rows]))
    return np.column_stack(cols)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--embeddings-dir", type=Path, required=True)
    parser.add_argument("--genotypes", type=Path, required=True,
                        help="cutoff_clone_variant_genotypes.csv from the preparation step")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projection-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--bootstrap-replicates", type=int, default=20000)
    args = parser.parse_args()
    if args.projection_dim < 1 or args.bootstrap_replicates < 100:
        raise ValueError("projection-dim must be positive and bootstrap-replicates >=100")
    input_dir = args.input_dir.expanduser().resolve()
    embeddings_dir = args.embeddings_dir.expanduser().resolve()
    genotype_path = args.genotypes.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be absent or empty: {output}")

    rows, input_paths, n_variants = make_features(
        input_dir, embeddings_dir, genotype_path, args.projection_dim, args.seed
    )
    populations = sorted({str(r["population"]) for r in rows})
    if len(populations) < 2:
        raise ValueError("Need at least two populations for leave-one-population-out")

    heldout_predictions: list[dict[str, object]] = []
    selections: list[dict[str, object]] = []
    pop_model_metrics: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    n_confirmation_folds = set()

    for heldout in populations:
        train = [r for r in rows if r["population"] != heldout and r["split"] == "TRAIN_CANDIDATE"]
        calibration = [r for r in rows if r["population"] != heldout and r["split"] == "CALIBRATION_CANDIDATE"]
        test = [r for r in rows if r["population"] == heldout and r["split"] == "CONFIRMATION_CANDIDATE"]
        if not train or not calibration or not test:
            raise ValueError(f"Held-out population {heldout} lacks train/calibration/confirmation rows")
        n_confirmation_folds.update(fold_key(r) for r in test)
        test_predictions = {"persistence": np.asarray([r["p"] for r in test], dtype=float)}
        for model in MODEL_ORDER:
            x_train = feature_matrix(train, model)
            x_cal = feature_matrix(calibration, model)
            x_test = feature_matrix(test, model)
            x_train_s, x_cal_s = standardize(x_train, x_cal, train)
            _, x_test_s = standardize(x_train, x_test, train)
            y = np.asarray([r["q"] for r in train], dtype=np.float64)
            w = hierarchical_weights(train)
            best = None
            best_coef = None
            for alpha in ALPHAS:
                coef = fit_ridge(x_train_s, y, w, alpha)
                cal_raw = predict_ridge(x_cal_s, coef)
                for blend in BLENDS:
                    cal_pred = np.clip(
                        (1.0 - blend) * np.asarray([r["p"] for r in calibration]) + blend * cal_raw,
                        0.0, 1.0,
                    )
                    score = macro_by_population(calibration, cal_pred)["target_clone_log_loss"]
                    candidate = (score, alpha, blend)
                    if best is None or candidate < best:
                        best, best_coef = candidate, coef
            assert best is not None and best_coef is not None
            cal_score, chosen_alpha, chosen_blend = best
            test_raw = predict_ridge(x_test_s, best_coef)
            test_pred = np.clip(
                (1.0 - chosen_blend) * np.asarray([r["p"] for r in test]) + chosen_blend * test_raw,
                0.0, 1.0,
            )
            test_predictions[model] = test_pred
            selections.append({
                "heldout_population": heldout,
                "model": model,
                "selected_alpha": chosen_alpha,
                "selected_persistence_blend": chosen_blend,
                "calibration_macro_target_clone_log_loss": cal_score,
                "n_train_rows": len(train), "n_calibration_rows": len(calibration),
                "n_test_rows": len(test),
            })

        for model, pred in test_predictions.items():
            metrics = population_metrics(test, pred).get(heldout)
            if metrics is None:
                raise ValueError(f"No held-out population metrics for {heldout}/{model}")
            pop_model_metrics[model][heldout] = metrics
            for row, value in zip(test, pred):
                heldout_predictions.append({
                    "population": heldout,
                    "cutoff_generation": row["cutoff"],
                    "target_generation": row["target"],
                    "variant_id": row["variant"],
                    "target_frequency": row["q"],
                    "prediction": float(value),
                    "model": model,
                })

    # Paired population-level differences. Negative values favor the left model.
    comparisons = [
        ("history_plus_dependency_minus_history_only", "history_plus_dependency", "history_only"),
        ("history_plus_evo2_dependency_minus_history_plus_evo2", "history_plus_evo2_dependency", "history_plus_evo2"),
        ("history_plus_evo2_minus_history_only", "history_plus_evo2", "history_only"),
        ("history_plus_dependency_minus_shuffled_dependency", "history_plus_dependency", "history_plus_shuffled_dependency"),
        ("history_plus_evo2_dependency_minus_shuffled_dependency", "history_plus_evo2_dependency", "history_plus_evo2_shuffled_dependency"),
        ("history_plus_evo2_shuffled_dependency_minus_history_plus_evo2", "history_plus_evo2_shuffled_dependency", "history_plus_evo2"),
    ]
    delta_rows: list[dict[str, object]] = []
    rng_boot = random.Random(args.seed + 3)
    for name, left, right in comparisons:
        for metric in METRICS:
            diffs = [pop_model_metrics[left][pop][metric] - pop_model_metrics[right][pop][metric]
                     for pop in populations]
            draws = sorted(float(np.mean([diffs[rng_boot.randrange(len(diffs))]
                                          for _ in diffs]))
                           for _ in range(args.bootstrap_replicates))
            lo = draws[int(0.025 * args.bootstrap_replicates)]
            hi = draws[min(int(0.975 * args.bootstrap_replicates), len(draws) - 1)]
            delta_rows.append({
                "comparison": name, "metric": metric,
                "mean_paired_population_delta": float(np.mean(diffs)),
                "population_cluster_bootstrap_95pct_ci": json.dumps([lo, hi]),
                "n_population_clusters": len(populations),
                "negative_favors_left": True,
            })

    overall_rows = []
    for model in ("persistence",) + MODEL_ORDER:
        for metric in METRICS:
            values = [pop_model_metrics[model][pop][metric] for pop in populations]
            overall_rows.append({
                "model": model, "metric": metric,
                "mean_over_heldout_populations": float(np.mean(values)),
                "n_population_clusters": len(populations),
            })

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "heldout_predictions.csv", heldout_predictions,
              ["population", "cutoff_generation", "target_generation", "variant_id",
               "target_frequency", "prediction", "model"])
    write_csv(output / "outer_model_selections.csv", selections,
              ["heldout_population", "model", "selected_alpha", "selected_persistence_blend",
               "calibration_macro_target_clone_log_loss", "n_train_rows", "n_calibration_rows", "n_test_rows"])
    write_csv(output / "paired_population_deltas.csv", delta_rows,
              ["comparison", "metric", "mean_paired_population_delta",
               "population_cluster_bootstrap_95pct_ci", "n_population_clusters", "negative_favors_left"])
    write_csv(output / "overall_model_metrics.csv", overall_rows,
              ["model", "metric", "mean_over_heldout_populations", "n_population_clusters"])

    report = {
        "status": "EXPLORATORY_LTEE_CLONE_DEPENDENCY_LOPO",
        "question": "Do cutoff-clone SNP co-occurrence features improve held-out population frequency forecasts, with and without Evo2?",
        "dependency_definition": "For focal SNP i, a fixed random projection of pairwise clone co-carriage g_i*g_j across other cutoff-observed SNPs; focal self-term excluded.",
        "shuffled_control": "One fixed control independently permutes each SNP's carrier labels among cutoff clones within each population/fold, preserving its marginal clone count while disrupting pairwise co-occurrence.",
        "models": list(MODEL_ORDER),
        "head": "Weighted ridge regression on fractional target frequency; alpha and persistence blend selected by calibration population-macro clone log loss.",
        "validation": "Nested leave-one-population-out; train and calibrate on other populations; score held-out confirmation rows only.",
        "n_rows": len(rows), "n_confirmation_folds": len(n_confirmation_folds),
        "n_populations": len(populations), "n_unique_variants": n_variants,
        "projection_dim": args.projection_dim, "seed": args.seed,
        "limitations": [
            "Co-carriage is an observed clone-level association, not proof of biological epistasis or causal interaction.",
            "Many timepoints contain only two sampled clones, so pairwise carrier patterns have coarse resolution.",
            "Only SNPs are included; indels and structural variants are omitted.",
            "The shuffled control uses one fixed permutation realization; it is a diagnostic control, not a permutation p-value.",
            "Prior confirmation results have been inspected; this is development evidence, not a blind test.",
            "Only 12 population clusters are available for uncertainty estimation.",
            "Evo2 embeddings are frozen and reused; no Evo2 inference or fine-tuning occurs.",
        ],
        "sha256": {name: sha256_file(path) for name, path in input_paths.items()},
        "outputs": ["heldout_predictions.csv", "outer_model_selections.csv",
                    "paired_population_deltas.csv", "overall_model_metrics.csv"],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
