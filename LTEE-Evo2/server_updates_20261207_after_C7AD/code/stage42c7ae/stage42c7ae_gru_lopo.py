#!/usr/bin/env python3
"""Nested leave-one-population-out GRU forecast using LTEE variant histories.

Compare persistence, a history-only GRU, and a matched history+frozen-NT GRU.
Each row is a forecast of one previously indexed SNP allele at an observed
target snapshot. Histories contain same-population snapshots through cutoff.
No clone-pair/dependency features are used.
"""
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

EPS = 1e-6
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
METRICS = ("frequency_mae", "target_clone_brier", "target_clone_log_loss")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def row_weights(rows):
    folds = defaultdict(list)
    populations = defaultdict(set)
    for i, r in enumerate(rows):
        key = (r["population"], int(r["cutoff_generation"]), int(r["target_generation"]))
        folds[key].append(i)
        populations[r["population"]].add(key)
    weights = np.zeros(len(rows), dtype=np.float32)
    n_pop = len(populations)
    for key, indices in folds.items():
        pop = key[0]
        value = 1.0 / n_pop / len(populations[pop]) / len(indices)
        weights[indices] = value
    return weights


def metric_values(rows, predictions):
    values = []
    for r, prediction in zip(rows, predictions):
        q = float(r["target_frequency"])
        p = float(np.clip(prediction, EPS, 1.0 - EPS))
        values.append((
            abs(p - q),
            q * (1.0 - p) ** 2 + (1.0 - q) * p ** 2,
            -q * math.log(p) - (1.0 - q) * math.log(1.0 - p),
        ))
    return np.asarray(values, dtype=float)


def population_metrics(rows, predictions):
    values = metric_values(rows, predictions)
    by_fold = defaultdict(list)
    for r, v in zip(rows, values):
        key = (r["population"], int(r["cutoff_generation"]), int(r["target_generation"]))
        by_fold[key].append(v)
    by_population = defaultdict(list)
    for (pop, _, _), vals in by_fold.items():
        by_population[pop].append(np.mean(vals, axis=0))
    return {pop: np.mean(vals, axis=0) for pop, vals in by_population.items()}


def macro_logloss(rows, predictions):
    return float(np.mean(list(population_metrics(rows, predictions).values()), axis=0)[2])


def bootstrap_ci(values, seed, replicates=5000):
    vals = np.asarray(values, dtype=float)
    if len(vals) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    draws = np.mean(rng.choice(vals, size=(replicates, len(vals)), replace=True), axis=1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


class TemporalHead(nn.Module):
    def __init__(self, nt_dim, use_nt, hidden=32):
        super().__init__()
        self.use_nt = use_nt
        self.gru = nn.GRU(input_size=4, hidden_size=hidden, batch_first=True)
        if use_nt:
            self.nt_projection = nn.Sequential(nn.Linear(nt_dim, 16), nn.Tanh())
        head_dim = hidden + 1 + (16 if use_nt else 0)
        self.head = nn.Sequential(
            nn.Linear(head_dim, 32), nn.ReLU(), nn.Dropout(0.15), nn.Linear(32, 1)
        )

    def forward(self, sequence, lengths, horizon, nt=None):
        packed = pack_padded_sequence(
            sequence, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.gru(packed)
        parts = [hidden[-1], horizon[:, None]]
        if self.use_nt:
            parts.append(self.nt_projection(nt))
        return self.head(torch.cat(parts, dim=1)).squeeze(1)


def to_tensors(rows, embeddings, device):
    if not rows:
        raise ValueError("Cannot tensorize an empty row set")
    lengths = torch.tensor([len(r["history"]) for r in rows], dtype=torch.long)
    tmax = int(lengths.max())
    nt_dim = next(iter(embeddings.values())).shape[0]
    seq = np.zeros((len(rows), tmax, 4), dtype=np.float32)
    y = np.empty(len(rows), dtype=np.float32)
    p = np.empty(len(rows), dtype=np.float32)
    horizon = np.empty(len(rows), dtype=np.float32)
    nt = np.empty((len(rows), nt_dim), dtype=np.float32)
    for i, r in enumerate(rows):
        hist = r["history"]
        if not hist:
            raise ValueError(f"Empty history at row {i}")
        prev_gen = int(hist[0][0])
        for j, (gen0, k0, n0) in enumerate(hist):
            gen, k, n = int(gen0), int(k0), int(n0)
            if n < 1 or k < 0 or k > n:
                raise ValueError(f"Invalid clone count history at row {i}: {(gen,k,n)}")
            delta = 0 if j == 0 else gen - prev_gen
            if delta < 0:
                raise ValueError(f"History is not generation-sorted at row {i}")
            seq[i, j] = [k / n, math.log1p(n) / math.log(6.0), gen / 10000.0, delta / 10000.0]
            prev_gen = gen
        y[i] = float(r["target_frequency"])
        p[i] = float(r["cutoff_frequency"])
        horizon[i] = (int(r["target_generation"]) - int(r["cutoff_generation"])) / 10000.0
        nt[i] = embeddings[r["evo2_variant_id"]]
    if np.any((y < 0) | (y > 1)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Frequency outside [0,1]")
    return (
        torch.tensor(seq, device=device), lengths,
        torch.tensor(y, device=device), torch.tensor(p, device=device),
        torch.tensor(horizon, device=device), torch.tensor(nt, device=device),
    )


def fit_predict(train_rows, target_rows, embeddings, use_nt, device, seed, epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    train = to_tensors(train_rows, embeddings, device)
    target = to_tensors(target_rows, embeddings, device)
    tx, tl, ty, _, th, tn = train
    ox, ol, _, _, oh, on = target

    model = TemporalHead(tn.shape[1], use_nt).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    weights = torch.tensor(row_weights(train_rows), device=device)
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(tx, tl, th, tn if use_nt else None)
        losses = nn.functional.binary_cross_entropy_with_logits(logits, ty, reduction="none")
        loss = torch.sum(losses * weights)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(ox, ol, oh, on if use_nt else None)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--histories", required=True)
    ap.add_argument("--embeddings-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--bootstrap-replicates", type=int, default=5000)
    a = ap.parse_args()

    rows = read_jsonl(a.histories)
    if not rows:
        raise ValueError("History file is empty")
    embdir = Path(a.embeddings_dir)
    index = read_csv(embdir / "embedded_variant_index.csv")
    matrix = np.load(embdir / "variant_embedding_delta.npy", mmap_mode="r")
    ids = [r["variant_id"].strip() for r in index]
    if matrix.ndim != 2 or matrix.shape[0] != len(ids) or len(ids) != len(set(ids)):
        raise ValueError("Embedding matrix/index shape or IDs are invalid")
    embeddings = {vid: np.asarray(matrix[i], dtype=np.float32) for i, vid in enumerate(ids)}
    for r in rows:
        if r["evo2_variant_id"] not in embeddings:
            raise KeyError(f"No NT embedding for variant {r['evo2_variant_id']}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    populations = sorted({r["population"] for r in rows})
    predictions = []
    selections = []
    for outer_i, held in enumerate(populations):
        train = [r for r in rows if r["population"] != held and r["split"] == "TRAIN_CANDIDATE"]
        cal = [r for r in rows if r["population"] != held and r["split"] == "CALIBRATION_CANDIDATE"]
        test = [r for r in rows if r["population"] == held and r["split"] == "CONFIRMATION_CANDIDATE"]
        if not train or not cal or not test:
            raise ValueError(f"Missing train/calibration/test rows for {held}: {len(train)}/{len(cal)}/{len(test)}")

        for name, use_nt in (("history_gru", False), ("history_nt_gru", True)):
            cal_raw = fit_predict(train, cal, embeddings, use_nt, device, a.seed + outer_i, a.epochs)
            persistence_cal = np.asarray([float(r["cutoff_frequency"]) for r in cal])
            best = min(
                (macro_logloss(cal, (1-b)*persistence_cal + b*cal_raw), b)
                for b in BLENDS
            )
            _, blend = best
            test_raw = fit_predict(train, test, embeddings, use_nt, device, a.seed + outer_i, a.epochs)
            persistence_test = np.asarray([float(r["cutoff_frequency"]) for r in test])
            test_pred = np.clip((1-blend)*persistence_test + blend*test_raw, 0, 1)
            selections.append({
                "heldout_population": held, "model": name,
                "selected_persistence_blend": blend,
                "calibration_macro_log_loss": best[0],
                "n_train_rows": len(train), "n_calibration_rows": len(cal), "n_test_rows": len(test),
            })
            for r, pred in zip(test, test_pred):
                predictions.append({
                    "population": r["population"],
                    "cutoff_generation": r["cutoff_generation"],
                    "target_generation": r["target_generation"],
                    "variant_id": r["evo2_variant_id"],
                    "q": r["target_frequency"],
                    "persistence": r["cutoff_frequency"],
                    "model": name,
                    "prediction": float(pred),
                })

    test_rows = [r for r in rows if r["split"] == "CONFIRMATION_CANDIDATE"]
    pred_map = {
        (r["population"], int(r["cutoff_generation"]), int(r["target_generation"]), r["variant_id"], r["model"]): r["prediction"]
        for r in predictions
    }
    model_pop_scores = {}
    for model in ("persistence", "history_gru", "history_nt_gru"):
        if model == "persistence":
            pred = np.asarray([float(r["cutoff_frequency"]) for r in test_rows])
        else:
            pred = np.asarray([
                pred_map[(r["population"], int(r["cutoff_generation"]), int(r["target_generation"]), r["evo2_variant_id"], model)]
                for r in test_rows
            ])
        model_pop_scores[model] = population_metrics(test_rows, pred)

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "heldout_predictions.csv", predictions)
    write_csv(out / "outer_model_selections.csv", selections)
    metric_rows = []
    for model, scores in model_pop_scores.items():
        for j, metric in enumerate(METRICS):
            vals = [v[j] for v in scores.values()]
            metric_rows.append({
                "model": model, "metric": metric,
                "mean_over_heldout_populations": float(np.mean(vals)),
                "population_cluster_bootstrap_95pct_ci": json.dumps(bootstrap_ci(vals, a.seed+j, a.bootstrap_replicates)),
                "n_population_clusters": len(vals),
            })
    delta_rows = []
    for left, right in (("history_gru", "persistence"), ("history_nt_gru", "history_gru"), ("history_nt_gru", "persistence")):
        common = sorted(set(model_pop_scores[left]) & set(model_pop_scores[right]))
        for j, metric in enumerate(METRICS):
            delta = [model_pop_scores[left][p][j] - model_pop_scores[right][p][j] for p in common]
            delta_rows.append({
                "comparison": f"{left}_minus_{right}", "metric": metric,
                "mean_paired_population_delta": float(np.mean(delta)),
                "population_cluster_bootstrap_95pct_ci": json.dumps(bootstrap_ci(delta, a.seed+100+j, a.bootstrap_replicates)),
                "n_population_clusters": len(delta), "negative_favors_left": True,
            })
    write_csv(out / "overall_model_metrics.csv", metric_rows)
    write_csv(out / "paired_population_deltas.csv", delta_rows)
    report = {
        "status": "EXPLORATORY_TEMPORAL_GRU_LOPO",
        "sequence_encoder": "Frozen existing Nucleotide Transformer alternate-minus-reference vector",
        "temporal_encoder": "GRU over SNP frequency, clone sample count, generation, and generation gap",
        "prediction_head": "MLP outputs target allele frequency; fractional BCE training; persistence blend selected on calibration rows",
        "dependency_features": False,
        "validation": "Nested leave-one-population-out; train/calibration on other populations, score held-out confirmation rows",
        "n_populations": len(populations),
        "n_forecast_rows": len(rows),
        "n_confirmation_rows": len(test_rows),
        "n_confirmation_folds": len({(r['population'], r['cutoff_generation'], r['target_generation']) for r in test_rows}),
        "device": device,
        "epochs": a.epochs,
        "outputs": ["heldout_predictions.csv", "outer_model_selections.csv", "overall_model_metrics.csv", "paired_population_deltas.csv"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
