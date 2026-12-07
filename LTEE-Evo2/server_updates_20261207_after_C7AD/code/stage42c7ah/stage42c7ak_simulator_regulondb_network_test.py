#!/usr/bin/env python3
"""Test REL606-mapped RegulonDB features on the C7AH simulator seed split.

This is an exploratory negative-control/generalization test: the current C7AH
simulator has tag-based, not RegulonDB-edge-based, fitness mechanisms.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)  # persistence fraction
METRICS = ("frequency_mae", "target_clone_brier", "target_clone_log_loss")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def split_ids(x):
    return [v.strip() for v in (x or "").split(";") if v.strip()]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def fit_logistic(X, y, weights, alpha=0.1, steps=1600, lr=0.04):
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
    return sigmoid(np.column_stack((np.ones(len(X)), (X - mu) / scale)) @ beta)


def row_metrics(records, probabilities):
    y = np.asarray([r["y"] for r in records], dtype=float)
    n = np.asarray([r["n"] for r in records], dtype=float)
    p = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return {
        "frequency_mae": float(np.average(np.abs(p - y), weights=n)),
        "target_clone_brier": float(np.average(y * (1 - p)**2 + (1 - y) * p**2, weights=n)),
        "target_clone_log_loss": float(np.average(-y * np.log(p) - (1 - y) * np.log(1 - p), weights=n)),
    }


def macro_by_seed(rows, metric):
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[int(r["seed"])].append(float(r[metric]))
    return {s: float(np.mean(v)) for s, v in by_seed.items()}


def bootstrap_ci(values, rng, n_boot=5000):
    vals = np.asarray(values, dtype=float)
    if not len(vals):
        return [None, None]
    draw = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    return [float(np.quantile(draw, .025)), float(np.quantile(draw, .975))]


def build_network_edges(edge_rows, shuffle_seed=None):
    targets = [split_ids(e.get("rel606_target_loci")) for e in edge_rows]
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        perm = rng.permutation(len(targets))
        targets = [targets[i] for i in perm]
    by_target = defaultdict(list)
    for edge, target_loci in zip(edge_rows, targets):
        regs = split_ids(edge.get("rel606_regulator_loci"))
        fn = (edge.get("function") or "").lower()
        sign = "activator" if "activator" in fn else "repressor" if "repressor" in fn else "other"
        for locus in target_loci:
            by_target[locus].append((regs, sign))
    return by_target


def load_run_rows(public_root, scenario, seeds, edges_real, edges_shuffled):
    records = []
    for seed in seeds:
        seed_dir = public_root / scenario / f"seed_{seed}"
        if not seed_dir.is_dir():
            raise FileNotFoundError(seed_dir)
        for pop_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir() and p.name.startswith("P")):
            rows = read_csv(pop_dir / "forecast_rows.csv")
            by_fold = defaultdict(list)
            for row in rows:
                by_fold[row["fold_id"]].append(row)
            for fold, fold_rows in by_fold.items():
                q_by_gene = defaultdict(list)
                for r in fold_rows:
                    gene = r.get("gene_tag", "")
                    if gene:
                        q_by_gene[gene].append((r["variant_id"], float(r["q_cutoff"])))
                for r in fold_rows:
                    history_q = [float(x) for x in r["history_q"].split(";") if x != ""]
                    history_g = [int(x) for x in r["history_generations"].split(";") if x != ""]
                    if not history_q or len(history_q) != len(history_g):
                        raise ValueError(f"Bad history in {pop_dir}, fold {fold}")
                    elapsed = max(1, history_g[-1] - history_g[0])
                    trend = (history_q[-1] - history_q[0]) * 10000.0 / elapsed
                    horizon = float(r["horizon"])
                    xhist = [float(r["q_cutoff"]), float(r.get("q_previous", 0) or 0), trend, horizon / 10000.0]

                    def net_features(net):
                        target_gene = r.get("gene_tag", "")
                        relations = net.get(target_gene, [])
                        reg_loci = {locus for regs, _ in relations for locus in regs}
                        reg_vars = {}
                        for locus in reg_loci:
                            for variant_id, q in q_by_gene.get(locus, []):
                                reg_vars[variant_id] = q
                        act_loci = {l for regs, sign in relations if sign == "activator" for l in regs}
                        rep_loci = {l for regs, sign in relations if sign == "repressor" for l in regs}
                        act_q = [q for locus in act_loci for _, q in q_by_gene.get(locus, [])]
                        rep_q = [q for locus in rep_loci for _, q in q_by_gene.get(locus, [])]
                        qvals = list(reg_vars.values())
                        return [len(relations), len(reg_loci), len(qvals), max(qvals, default=0.0),
                                max(act_q, default=0.0), max(rep_q, default=0.0)]

                    records.append({
                        "scenario": scenario, "seed": int(seed), "population": pop_dir.name,
                        "fold_id": fold, "x_history": xhist,
                        "x_real": net_features(edges_real),
                        "x_shuffled": net_features(edges_shuffled),
                        "y": float(r["target_q"]), "n": max(1.0, float(r["target_sample_size"])),
                        "persistence": float(r["q_cutoff"]),
                        "target_count": int(r["target_count"]),
                    })
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="C7AH expanded public/ directory")
    ap.add_argument("--edges", required=True, help="tf_gene_edges_rel606.csv from LTEE mapping")
    ap.add_argument("--output", required=True)
    ap.add_argument("--train-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--calibration-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--test-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--scenarios", nargs="+", default=["neutral", "context_mutation", "tag_selection", "epistasis"])
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--shuffle-seed", type=int, default=94271)
    args = ap.parse_args()

    public = Path(args.input_dir)
    out = Path(args.output)
    edges = read_csv(args.edges)
    real_links = build_network_edges(edges)
    shuffled_links = build_network_edges(edges, args.shuffle_seed)
    models = ("history_only", "history_plus_network", "history_plus_shuffled_network")
    all_test_metrics, selections, data_counts = [], [], {}

    for scenario in args.scenarios:
        train = load_run_rows(public, scenario, args.train_seeds, real_links, shuffled_links)
        cal = load_run_rows(public, scenario, args.calibration_seeds, real_links, shuffled_links)
        test = load_run_rows(public, scenario, args.test_seeds, real_links, shuffled_links)
        data_counts[scenario] = {
            "train_rows": len(train), "calibration_rows": len(cal), "test_rows": len(test),
            "test_rows_with_any_cutoff_regulator_q": sum(bool(r["x_real"][2] > 0) for r in test),
            "test_seeds": sorted(set(r["seed"] for r in test)),
        }

        def matrix(records, model):
            if model == "history_only":
                return np.asarray([r["x_history"] for r in records], dtype=float)
            netkey = "x_real" if model == "history_plus_network" else "x_shuffled"
            return np.asarray([r["x_history"] + r[netkey] for r in records], dtype=float)

        fitted, blend_for = {}, {}
        for model in models:
            Xtr = matrix(train, model)
            ytr = np.asarray([r["y"] for r in train], dtype=float)
            wtr = np.asarray([r["n"] for r in train], dtype=float)
            fitted[model] = fit_logistic(Xtr, ytr, wtr, args.alpha)
            pcal = predict(fitted[model], matrix(cal, model))
            candidates = []
            for blend in BLENDS:
                mixed = blend * np.asarray([r["persistence"] for r in cal]) + (1.0 - blend) * pcal
                per_seed = []
                for seed in sorted(set(r["seed"] for r in cal)):
                    idx = [i for i, r in enumerate(cal) if r["seed"] == seed]
                    m = row_metrics([cal[i] for i in idx], mixed[idx])
                    per_seed.append(m["target_clone_log_loss"])
                candidates.append((float(np.mean(per_seed)), blend))
            best_loss, best_blend = min(candidates)
            blend_for[model] = best_blend
            selections.append({"scenario": scenario, "model": model,
                               "selected_persistence_blend": best_blend,
                               "calibration_seed_macro_log_loss": best_loss,
                               "n_train_rows": len(train), "n_calibration_rows": len(cal)})

            ptest = predict(fitted[model], matrix(test, model))
            mixed_test = best_blend * np.asarray([r["persistence"] for r in test]) + (1.0 - best_blend) * ptest
            for seed in sorted(set(r["seed"] for r in test)):
                idx = [i for i, r in enumerate(test) if r["seed"] == seed]
                m = row_metrics([test[i] for i in idx], mixed_test[idx])
                all_test_metrics.append({"scenario": scenario, "seed": seed, "model": model,
                                         "persistence_blend": best_blend, "n_rows": len(idx), **m})

    deltas = []
    rng = np.random.default_rng(args.shuffle_seed + 1)
    for scenario in args.scenarios:
        for model in ("history_plus_network", "history_plus_shuffled_network"):
            for metric in METRICS:
                base = {int(r["seed"]): float(r[metric]) for r in all_test_metrics
                        if r["scenario"] == scenario and r["model"] == "history_only"}
                comp = {int(r["seed"]): float(r[metric]) for r in all_test_metrics
                        if r["scenario"] == scenario and r["model"] == model}
                paired = [comp[s] - base[s] for s in sorted(set(base) & set(comp))]
                deltas.append({"scenario": scenario, "comparison": f"{model}_minus_history_only",
                               "metric": metric, "mean_paired_test_seed_delta": float(np.mean(paired)) if paired else None,
                               "test_seed_bootstrap_95pct_ci": json.dumps(bootstrap_ci(paired, rng)),
                               "n_test_seeds": len(paired), "negative_favors_left": True})

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "heldout_seed_metrics.csv", all_test_metrics)
    write_csv(out / "model_selections.csv", selections)
    write_csv(out / "paired_deltas_by_scenario.csv", deltas)
    report = {
        "status": "EXPLORATORY_C7AH_REGULONDB_NETWORK_FEATURE_TEST",
        "network_source": str(args.edges),
        "network_mapping": "REL606 candidate loci from K-12 RegulonDB TF-gene edges via RBH; simulator gene_tag is REL606 locus tag.",
        "models": list(models),
        "head": f"Weighted fractional-BCE logistic ridge, alpha={args.alpha}; persistence blend selected on calibration seeds.",
        "seed_split": {"train": args.train_seeds, "calibration": args.calibration_seeds, "test": args.test_seeds},
        "scenarios": args.scenarios,
        "data_counts": data_counts,
        "key_interpretation_limit": "Existing simulator fitness is tag-based, not RegulonDB-edge-based. This tests whether real mapped network features generalize in these scenarios; it is not a positive-control test of a network-causal mechanism.",
        "limitations": ["Only six test seeds in the expanded split; bootstrap is exploratory.",
                        "RegulonDB edges are transferred from K-12 to REL606 by candidate RBH mapping.",
                        "Existing tag_selection and epistasis mechanisms do not use RegulonDB edges.",
                        "Only point mutations and the existing simulator scenarios are included."],
        "outputs": ["heldout_seed_metrics.csv", "model_selections.csv", "paired_deltas_by_scenario.csv"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
