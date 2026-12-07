#!/usr/bin/env python3
"""Evaluate TF-network ablation overall and among cutoff-covered test rows."""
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


def fit_logistic(X, y, weights, alpha=0.1, steps=1800, lr=0.04):
    mu = np.average(X, axis=0, weights=weights)
    var = np.average((X - mu) ** 2, axis=0, weights=weights)
    scale = np.sqrt(np.maximum(var, 1e-8))
    Z = np.column_stack((np.ones(len(X)), (X - mu) / scale))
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
        beta -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return beta, mu, scale


def predict(model, X):
    beta, mu, scale = model
    Z = np.column_stack((np.ones(len(X)), (X - mu) / scale))
    return sigmoid(Z @ beta)


def metrics(rows, p):
    y = np.asarray([float(r["target_frequency"]) for r in rows])
    n = np.asarray([max(1.0, float(r.get("n_target_clones", 1) or 1)) for r in rows])
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "frequency_mae": float(np.average(np.abs(p - y), weights=n)),
        "target_clone_brier": float(np.average(y * (1 - p)**2 + (1 - y) * p**2, weights=n)),
        "target_clone_log_loss": float(np.average(-y * np.log(p) - (1-y) * np.log(1-p), weights=n)),
    }


def ci(values, rng, n_boot=5000):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return [None, None]
    b = rng.choice(values, (n_boot, len(values)), replace=True).mean(axis=1)
    return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "stage42c7m"))
    ap.add_argument("--run-id", default="9110885")
    ap.add_argument("--output", default=None)
    ap.add_argument("--seed", type=int, default=74193)
    ap.add_argument("--alpha", type=float, default=0.1)
    args = ap.parse_args()

    run = Path(args.root) / "runs" / args.run_id
    rows = read_csv(run / "input_bundle" / "forecast_rows.csv")
    edges = read_csv(run / "regulondb_tf_gene_coverage" / "tf_gene_edges_rel606.csv")
    out = Path(args.output) if args.output else run / "regulondb_network_covered_subset_eval"
    if not rows:
        raise ValueError("forecast_rows.csv is empty")

    q_cut = {}
    for r in rows:
        q_cut[(r["population"], str(r["cutoff_generation"]), r["evo2_variant_id"])] = float(r["cutoff_frequency"])

    # For each target variant, retain linked regulator variants and edge sign.
    links = defaultdict(list)
    target_lists = [ids(e.get("target_variant_ids")) for e in edges]
    rng_shuffle = np.random.default_rng(args.seed)
    perm = rng_shuffle.permutation(len(target_lists))
    shuffled_targets = [target_lists[i] for i in perm]

    def add_edges(target_assignments, shuffled=False):
        for edge, targets in zip(edges, target_assignments):
            regs = ids(edge.get("regulator_variant_ids"))
            loci = ids(edge.get("rel606_regulator_loci"))
            fn = (edge.get("function") or "").lower()
            sign = "activator" if "activator" in fn else "repressor" if "repressor" in fn else "other"
            for target in targets:
                links[("shuf" if shuffled else "real", target)].append((regs, loci, sign))

    add_edges(target_lists, False)
    add_edges(shuffled_targets, True)

    def features(r, mode):
        target_links = links.get((mode, r["evo2_variant_id"]), [])
        loci = {l for _, ll, _ in target_links for l in ll}
        obs, act, rep = [], [], []
        for regvars, _, sign in target_links:
            for v in regvars:
                key = (r["population"], str(r["cutoff_generation"]), v)
                if key not in q_cut:
                    continue
                q = q_cut[key]
                obs.append(q)
                if sign == "activator": act.append(q)
                if sign == "repressor": rep.append(q)
        return [len(target_links), len(loci), len(obs), max(obs, default=0.0),
                max(act, default=0.0), max(rep, default=0.0)], bool(obs)

    hist = []
    net_real, net_shuf, covered = [], [], []
    for r in rows:
        h = float(r["target_generation"]) - float(r["cutoff_generation"])
        hist.append([float(r["cutoff_frequency"]), float(r.get("trend_per_10k", 0) or 0),
                     float(r.get("previous_to_cutoff_gap", 0) or 0) / 10000.0, h / 10000.0])
        nr, is_covered = features(r, "real")
        ns, _ = features(r, "shuf")
        net_real.append(nr)
        net_shuf.append(ns)
        covered.append(is_covered)
    hist = np.asarray(hist, dtype=float)
    net_real = np.asarray(net_real, dtype=float)
    net_shuf = np.asarray(net_shuf, dtype=float)
    Xs = {
        "history_only": hist,
        "history_plus_network": np.column_stack((hist, net_real)),
        "history_plus_shuffled_network": np.column_stack((hist, net_shuf)),
    }

    labels = {r["split"].strip().upper() for r in rows}
    train_label = "TRAIN_CANDIDATE"
    test_label = "CONFIRMATION" if "CONFIRMATION" in labels else "CONFIRMATION_CANDIDATE"
    if train_label not in labels or test_label not in labels:
        raise ValueError(f"Required split absent; found {sorted(labels)}")

    populations = sorted({r["population"] for r in rows})
    out_metrics = []
    coverage_rows = []
    for pop in populations:
        train = [i for i, r in enumerate(rows) if r["population"] != pop and r["split"].strip().upper() == train_label]
        test = [i for i, r in enumerate(rows) if r["population"] == pop and r["split"].strip().upper() == test_label]
        if not train or not test:
            continue
        test_covered = [i for i in test if covered[i]]
        coverage_rows.append({"heldout_population": pop, "n_confirmation_rows": len(test),
                              "n_rows_with_cutoff_regulator_record": len(test_covered)})
        y = np.asarray([float(rows[i]["target_frequency"]) for i in train])
        w = np.asarray([max(1.0, float(rows[i].get("n_target_clones", 1) or 1)) for i in train])
        for model, X in Xs.items():
            fitted = fit_logistic(X[train], y, w, args.alpha)
            p = predict(fitted, X[test])
            for scope, selected, pred in (
                ("all_confirmation_rows", test, p),
                ("cutoff_regulator_record_subset", test_covered, p[[test.index(i) for i in test_covered]] if test_covered else np.asarray([])),
            ):
                if not selected:
                    continue
                for metric, value in metrics([rows[i] for i in selected], pred).items():
                    out_metrics.append({"heldout_population": pop, "scope": scope, "model": model,
                                        "metric": metric, "value": value, "n_rows": len(selected)})

    lookup = {(r["heldout_population"], r["scope"], r["model"], r["metric"]): float(r["value"])
              for r in out_metrics}
    delta_rows = []
    rng = np.random.default_rng(args.seed + 1)
    for scope in ("all_confirmation_rows", "cutoff_regulator_record_subset"):
        for model in ("history_plus_network", "history_plus_shuffled_network"):
            for metric in ("frequency_mae", "target_clone_brier", "target_clone_log_loss"):
                ds = [lookup[(pop, scope, model, metric)] - lookup[(pop, scope, "history_only", metric)]
                      for pop in populations if (pop, scope, model, metric) in lookup
                      and (pop, scope, "history_only", metric) in lookup]
                delta_rows.append({"scope": scope, "comparison": f"{model}_minus_history_only",
                                   "metric": metric, "mean_paired_population_delta": float(np.mean(ds)) if ds else None,
                                   "population_cluster_bootstrap_95pct_ci": json.dumps(ci(ds, rng)),
                                   "n_population_clusters": len(ds), "negative_favors_left_model": True})

    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("population_metrics_by_scope.csv", out_metrics),
                       ("coverage_counts_by_population.csv", coverage_rows),
                       ("paired_deltas_by_scope.csv", delta_rows)):
        if data:
            with open(out / name, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    report = {
        "status": "EXPLORATORY_NETWORK_COVERED_SUBSET_EVALUATION",
        "selected_test_split": test_label,
        "definition_of_subset": "Held-out forecast rows with at least one linked regulator-variant frequency record at the same population and cutoff.",
        "n_test_rows_total": sum(len([1 for r in rows if r["population"] == p and r["split"].strip().upper() == test_label]) for p in populations),
        "n_test_rows_covered": sum(r["n_rows_with_cutoff_regulator_record"] for r in coverage_rows),
        "n_populations_with_covered_rows": sum(r["n_rows_with_cutoff_regulator_record"] > 0 for r in coverage_rows),
        "alpha_fixed": args.alpha,
        "outputs": ["coverage_counts_by_population.csv", "population_metrics_by_scope.csv", "paired_deltas_by_scope.csv"],
        "limitations": ["The subset is descriptive and may represent a small, non-random subset of forecasts.",
                        "Regulator variants and edges are transferred from K-12/REL606 annotations; predictive signal is not causality.",
                        "Fixed alpha is retained from the previous screen; this does not retune on the subset."],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
