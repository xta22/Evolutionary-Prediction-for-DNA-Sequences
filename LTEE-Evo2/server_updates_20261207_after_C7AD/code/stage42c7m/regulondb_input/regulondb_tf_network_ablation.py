#!/usr/bin/env python3
"""Cutoff-safe RegulonDB TF-gene feature ablation for LTEE forecast rows."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def ids(value):
    return [x.strip() for x in (value or "").split(";") if x.strip()]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def fit_logistic(X, y, weights, alpha, steps=1800, lr=0.04):
    """Weighted fractional BCE logistic ridge, fitted with NumPy Adam."""
    mean = np.average(X, axis=0, weights=weights)
    var = np.average((X - mean) ** 2, axis=0, weights=weights)
    scale = np.sqrt(np.maximum(var, 1e-8))
    Z = np.column_stack((np.ones(len(X)), (X - mean) / scale))
    beta = np.zeros(Z.shape[1])
    m = np.zeros_like(beta)
    v = np.zeros_like(beta)
    w = weights / max(weights.sum(), 1.0)
    penalty = np.ones_like(beta)
    penalty[0] = 0.0

    for t in range(1, steps + 1):
        p = sigmoid(Z @ beta)
        grad = Z.T @ (w * (p - y)) + alpha * penalty * beta
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        mhat = m / (1.0 - 0.9**t)
        vhat = v / (1.0 - 0.999**t)
        beta -= lr * mhat / (np.sqrt(vhat) + 1e-8)

    return beta, mean, scale


def predict(model, X):
    beta, mean, scale = model
    Z = np.column_stack((np.ones(len(X)), (X - mean) / scale))
    return sigmoid(Z @ beta)


def score(rows, prediction):
    y = np.asarray([float(r["target_frequency"]) for r in rows])
    n = np.asarray([
        max(1.0, float(r.get("n_target_clones", 1) or 1))
        for r in rows
    ])
    p = np.clip(prediction, 1e-6, 1.0 - 1e-6)
    return {
        "frequency_mae": float(np.average(np.abs(p - y), weights=n)),
        "target_clone_brier": float(np.average(
            y * (1 - p)**2 + (1 - y) * p**2, weights=n
        )),
        "target_clone_log_loss": float(np.average(
            -y * np.log(p) - (1 - y) * np.log(1 - p), weights=n
        )),
    }


def cluster_ci(values, rng, n_boot=5000):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return [None, None]
    boot = rng.choice(
        values, size=(n_boot, len(values)), replace=True
    ).mean(axis=1)
    return [
        float(np.quantile(boot, 0.025)),
        float(np.quantile(boot, 0.975)),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path.home() / "stage42c7m"))
    parser.add_argument("--run-id", default="9110885")
    parser.add_argument("--edges", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=74193)
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()

    root = Path(args.root)
    run = root / "runs" / args.run_id
    forecast_path = run / "input_bundle" / "forecast_rows.csv"
    edge_path = (
        Path(args.edges)
        if args.edges
        else run / "regulondb_tf_gene_coverage" / "tf_gene_edges_rel606.csv"
    )
    out = (
        Path(args.output)
        if args.output
        else run / "regulondb_tf_network_ablation"
    )

    for path in (forecast_path, edge_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    rows = read_csv(forecast_path)
    edges = read_csv(edge_path)
    if not rows:
        raise ValueError("forecast_rows.csv is empty")

    required = {
        "population", "split", "cutoff_generation", "target_generation",
        "evo2_variant_id", "cutoff_frequency", "target_frequency",
        "n_target_clones",
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(
            f"forecast_rows.csv missing columns: {sorted(missing)}"
        )

    # Use only same-population, same-cutoff regulator frequencies.
    q_cutoff = {}
    for r in rows:
        key = (
            r["population"],
            str(r["cutoff_generation"]),
            r["evo2_variant_id"],
        )
        q_cutoff[key] = float(r["cutoff_frequency"])

    def build_links(shuffle=False):
        target_lists = [ids(e.get("target_variant_ids")) for e in edges]
        if shuffle:
            rng = np.random.default_rng(args.seed)
            permutation = rng.permutation(len(target_lists))
            target_lists = [target_lists[i] for i in permutation]

        links = defaultdict(list)
        for edge, target_variants in zip(edges, target_lists):
            regulators = ids(edge.get("regulator_variant_ids"))
            loci = ids(edge.get("rel606_regulator_loci"))
            function = (edge.get("function") or "").strip().lower()
            if "activator" in function:
                sign = "activator"
            elif "repressor" in function:
                sign = "repressor"
            else:
                sign = "other"

            for target in target_variants:
                links[target].append((regulators, loci, sign))
        return links

    real_links = build_links(shuffle=False)
    shuffled_links = build_links(shuffle=True)

    def network_matrix(link_map):
        result = []
        for row in rows:
            target_links = link_map.get(row["evo2_variant_id"], [])
            linked_loci = {
                locus
                for _, loci, _ in target_links
                for locus in loci
            }
            observed = []
            activator_q = []
            repressor_q = []

            for regulator_variants, _, sign in target_links:
                for variant in regulator_variants:
                    key = (
                        row["population"],
                        str(row["cutoff_generation"]),
                        variant,
                    )
                    if key not in q_cutoff:
                        continue

                    q = q_cutoff[key]
                    observed.append(q)
                    if sign == "activator":
                        activator_q.append(q)
                    elif sign == "repressor":
                        repressor_q.append(q)

            result.append([
                float(len(target_links)),
                float(len(linked_loci)),
                float(len(observed)),
                max(observed, default=0.0),
                max(activator_q, default=0.0),
                max(repressor_q, default=0.0),
            ])

        return np.asarray(result, dtype=float)

    history = []
    for r in rows:
        horizon = (
            float(r["target_generation"])
            - float(r["cutoff_generation"])
        )
        trend = float(r.get("trend_per_10k", 0) or 0)
        gap = float(r.get("previous_to_cutoff_gap", 0) or 0)
        history.append([
            float(r["cutoff_frequency"]),
            trend,
            gap / 10000.0,
            horizon / 10000.0,
        ])
    history = np.asarray(history, dtype=float)

    real_network = network_matrix(real_links)
    shuffled_network = network_matrix(shuffled_links)

    X_by_model = {
        "history_only": history,
        "history_plus_network": np.column_stack(
            (history, real_network)
        ),
        "history_plus_shuffled_network": np.column_stack(
            (history, shuffled_network)
        ),
    }

    split_labels = {
        r["split"].strip().upper()
        for r in rows
    }
    train_label = "TRAIN_CANDIDATE"

    # Bundles may label held-out rows CONFIRMATION or CONFIRMATION_CANDIDATE.
    if "CONFIRMATION" in split_labels:
        test_label = "CONFIRMATION"
    else:
        test_label = "CONFIRMATION_CANDIDATE"

    if train_label not in split_labels or test_label not in split_labels:
        raise ValueError(
            f"Required split labels absent; found: {sorted(split_labels)}"
        )

    populations = sorted({r["population"] for r in rows})
    population_metrics = []

    for heldout in populations:
        train_idx = [
            i for i, r in enumerate(rows)
            if r["population"] != heldout
            and r["split"].strip().upper() == train_label
        ]
        test_idx = [
            i for i, r in enumerate(rows)
            if r["population"] == heldout
            and r["split"].strip().upper() == test_label
        ]

        if not train_idx or not test_idx:
            continue

        train_rows = [rows[i] for i in train_idx]
        test_rows = [rows[i] for i in test_idx]
        y = np.asarray([
            float(r["target_frequency"]) for r in train_rows
        ])
        weights = np.asarray([
            max(1.0, float(r.get("n_target_clones", 1) or 1))
            for r in train_rows
        ])

        for name, X in X_by_model.items():
            fitted = fit_logistic(X[train_idx], y, weights, args.alpha)
            metrics = score(test_rows, predict(fitted, X[test_idx]))
            for metric, value in metrics.items():
                population_metrics.append({
                    "heldout_population": heldout,
                    "model": name,
                    "metric": metric,
                    "value": value,
                    "n_test_rows": len(test_rows),
                    "n_train_rows": len(train_rows),
                })

    lookup = {
        (r["heldout_population"], r["model"], r["metric"]):
            float(r["value"])
        for r in population_metrics
    }

    rng = np.random.default_rng(args.seed + 1)
    deltas = []
    for model in (
        "history_plus_network",
        "history_plus_shuffled_network",
    ):
        for metric in (
            "frequency_mae",
            "target_clone_brier",
            "target_clone_log_loss",
        ):
            paired = [
                lookup[(pop, model, metric)]
                - lookup[(pop, "history_only", metric)]
                for pop in populations
                if (pop, model, metric) in lookup
                and (pop, "history_only", metric) in lookup
            ]
            deltas.append({
                "comparison": f"{model}_minus_history_only",
                "metric": metric,
                "mean_paired_population_delta": (
                    float(np.mean(paired)) if paired else None
                ),
                "population_cluster_bootstrap_95pct_ci": json.dumps(
                    cluster_ci(paired, rng)
                ),
                "n_population_clusters": len(paired),
                "negative_favors_network_model": True,
            })

    out.mkdir(parents=True, exist_ok=True)

    for filename, data in (
        ("population_metrics.csv", population_metrics),
        ("paired_deltas.csv", deltas),
    ):
        if data:
            with open(
                out / filename, "w", newline="", encoding="utf-8"
            ) as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)

    split_counts = defaultdict(int)
    for r in rows:
        split_counts[r["split"].strip().upper()] += 1

    report = {
        "status": "EXPLORATORY_CUTOFF_SAFE_REGULONDB_NETWORK_ABLATION",
        "models": list(X_by_model),
        "validation": (
            "Outer leave-one-population-out; fit on TRAIN_CANDIDATE "
            "rows from other populations and score the selected "
            "confirmation split in the held-out population."
        ),
        "selected_test_split": test_label,
        "head": (
            "Weighted fractional-BCE logistic ridge; "
            f"fixed alpha={args.alpha}."
        ),
        "network_features": [
            "mapped TF-gene edge count for target variant",
            "mapped regulator locus count",
            "linked regulator variant cutoff records available",
            "maximum linked regulator cutoff frequency",
            "maximum activator-linked regulator cutoff frequency",
            "maximum repressor-linked regulator cutoff frequency",
        ],
        "n_forecast_rows": len(rows),
        "n_populations": len(populations),
        "n_edge_rows": len(edges),
        "split_row_counts": dict(split_counts),
        "shuffle_seed": args.seed,
        "limitations": [
            "A missing regulator-variant cutoff record is unavailable, not an observed zero.",
            "RegulonDB edges are K-12-derived and transferred by candidate RBH mapping.",
            "A regulator-gene mutation is not necessarily functional; consequences are not filtered in this screen.",
            "The shuffled-edge result uses one seeded permutation and is exploratory.",
            "Predictive association does not establish causal regulation in REL606.",
        ],
        "outputs": [
            "population_metrics.csv",
            "paired_deltas.csv",
            "report.json",
        ],
    }

    (out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
