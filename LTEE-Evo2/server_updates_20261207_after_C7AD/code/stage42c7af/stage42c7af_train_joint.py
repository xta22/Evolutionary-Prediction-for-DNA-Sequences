#!/usr/bin/env python3
"""Compare a per-site temporal GRU with a whole-genome temporal encoder.

Input is output from stage42c7af_simulate.py. Models forecast target-snapshot
four-base frequencies at all sites. The joint model first self-attends across
the 96 positions of every sampled historical clone, pools clone embeddings as
an unordered population sample, then runs a GRU across observed generations.
No explicit pairwise/dependency labels are supplied.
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
from torch.utils.data import DataLoader

BASES = "ACGT"
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
METRICS = ("base_frequency_mae", "multiclass_brier", "categorical_log_loss")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def encode_sequence(s):
    try:
        return np.fromiter((BASES.index(c) for c in s), dtype=np.uint8, count=len(s))
    except ValueError as e:
        raise ValueError(f"Unexpected symbol in simulator genome: {s}") from e


def site_frequencies(tokens):
    # tokens: clones x sites, integer codes A,C,G,T
    n, sites = tokens.shape
    out = np.zeros((sites, 4), dtype=np.float32)
    for b in range(4):
        out[:, b] = np.mean(tokens == b, axis=0)
    return out


def load_scenario(root, scenario, seeds):
    examples = []
    sequence_length = None
    for seed in seeds:
        seed_dir = Path(root) / scenario / f"seed_{seed}"
        if not seed_dir.is_dir():
            raise FileNotFoundError(seed_dir)
        for pop_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir() and p.name.startswith("P")):
            observations = read_csv(pop_dir / "observed_genomes.csv")
            folds = read_csv(pop_dir / "folds.csv")
            by_generation = defaultdict(list)
            for r in observations:
                g = int(r["generation"])
                tok = encode_sequence(r["sequence"])
                sequence_length = sequence_length or len(tok)
                if len(tok) != sequence_length:
                    raise ValueError("Inconsistent simulated genome lengths")
                by_generation[g].append(tok)
            for fold in folds:
                cutoff = int(fold["cutoff"])
                target_g = int(fold["target_generation"])
                generations = sorted(g for g in by_generation if g <= cutoff)
                if not generations or cutoff not in generations or target_g not in by_generation:
                    raise ValueError(f"Missing history/cutoff/target in {pop_dir}/{fold['fold_id']}")
                hist = [np.stack(by_generation[g]) for g in generations]
                target = np.stack(by_generation[target_g])
                if any(g > cutoff for g in generations):
                    raise ValueError("Future snapshot leaked into history")
                examples.append({
                    "scenario": scenario, "seed": int(seed), "population": fold["population"],
                    "fold_id": fold["fold_id"], "cutoff": cutoff, "target_generation": target_g,
                    "generations": generations, "history": hist, "target": target,
                    "target_freq": site_frequencies(target),
                    "cutoff_freq": site_frequencies(hist[-1]),
                })
    return examples, sequence_length


def collate(examples, device):
    b = len(examples)
    tmax = max(len(x["history"]) for x in examples)
    kmax = max(x["history"][0].shape[0] for x in examples)
    sites = examples[0]["history"][0].shape[1]
    ntarget = max(x["target"].shape[0] for x in examples)
    tokens = np.zeros((b, tmax, kmax, sites), dtype=np.int64)
    freq = np.zeros((b, tmax, sites, 4), dtype=np.float32)
    times = np.zeros((b, tmax, 2), dtype=np.float32)
    targets = np.zeros((b, ntarget, sites), dtype=np.int64)
    target_freq = np.zeros((b, sites, 4), dtype=np.float32)
    cutoff_freq = np.zeros((b, sites, 4), dtype=np.float32)
    lengths = np.zeros(b, dtype=np.int64)
    for i, ex in enumerate(examples):
        lengths[i] = len(ex["history"])
        prev = ex["generations"][0]
        for j, (g, snap) in enumerate(zip(ex["generations"], ex["history"])):
            k = snap.shape[0]
            tokens[i, j, :k] = snap
            freq[i, j] = site_frequencies(snap)
            times[i, j] = [g / 80.0, 0.0 if j == 0 else (g - prev) / 10.0]
            prev = g
        k = ex["target"].shape[0]
        targets[i, :k] = ex["target"]
        target_freq[i] = ex["target_freq"]
        cutoff_freq[i] = ex["cutoff_freq"]
    return {
        "tokens": torch.as_tensor(tokens, device=device),
        "freq": torch.as_tensor(freq, device=device),
        "times": torch.as_tensor(times, device=device),
        "lengths": torch.as_tensor(lengths, dtype=torch.long),
        "targets": torch.as_tensor(targets, device=device),
        "target_freq": torch.as_tensor(target_freq, device=device),
        "cutoff_freq": torch.as_tensor(cutoff_freq, device=device),
        "target_counts": torch.as_tensor(np.asarray([x["target"].shape[0] for x in examples]), device=device),
    }


class PerSiteGRU(nn.Module):
    """Shared temporal GRU applied separately to each site's four-base history."""
    def __init__(self, hidden=32):
        super().__init__()
        self.gru = nn.GRU(input_size=6, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 4)

    def forward(self, batch):
        b, t, sites, _ = batch["freq"].shape
        x = torch.cat([batch["freq"], batch["times"][:, :, None, :].expand(-1, -1, sites, -1)], dim=-1)
        x = x.permute(0, 2, 1, 3).reshape(b * sites, t, 6)
        lengths = batch["lengths"][:, None].expand(-1, sites).reshape(-1)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return torch.softmax(self.head(h[-1]).reshape(b, sites, 4), dim=-1)


class JointGenomeTemporal(nn.Module):
    """Clone sequence Transformer + permutation-invariant sample pooling + time GRU."""
    def __init__(self, sites, d_model=32, nhead=4, genome_layers=1, time_hidden=64):
        super().__init__()
        self.sites = sites
        self.base_embed = nn.Embedding(4, d_model)
        self.position = nn.Parameter(torch.randn(1, sites, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2*d_model,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.genome_encoder = nn.TransformerEncoder(layer, num_layers=genome_layers)
        # Mean + max over sampled clones yields a sample-order-invariant snapshot state.
        self.temporal_gru = nn.GRU(2*d_model + 2, time_hidden, batch_first=True)
        self.frequency_head = nn.Sequential(
            nn.Linear(time_hidden + 1, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, sites * 4),
        )

    def forward(self, batch, horizon):
        tok = batch["tokens"]  # B,T,K,L
        b, t, k, sites = tok.shape
        x = tok.reshape(b*t*k, sites)
        z = self.base_embed(x) + self.position
        z = self.genome_encoder(z).mean(dim=1)  # one embedding per sampled clone
        z = z.reshape(b, t, k, -1)
        snapshot = torch.cat([z.mean(dim=2), z.max(dim=2).values], dim=-1)
        snapshot = torch.cat([snapshot, batch["times"]], dim=-1)
        packed = pack_padded_sequence(
            snapshot, batch["lengths"].cpu(), batch_first=True, enforce_sorted=False
        )
        _, h = self.temporal_gru(packed)
        logits = self.frequency_head(torch.cat([h[-1], horizon[:, None]], dim=-1))
        return torch.softmax(logits.reshape(b, sites, 4), dim=-1)


def loss_by_fold(prob, target_freq):
    return -(target_freq * torch.log(prob.clamp_min(1e-8))).sum(dim=-1).mean(dim=-1)


def train_model(model, examples, use_joint, device, epochs, batch_size, seed):
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    model.to(device)
    for epoch in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        model.train()
        for start in range(0, len(order), batch_size):
            chunk = [examples[i] for i in order[start:start+batch_size]]
            batch = collate(chunk, device)
            horizon = torch.tensor(
                [(x["target_generation"] - x["cutoff"]) / 10.0 for x in chunk],
                dtype=torch.float32, device=device,
            )
            optimizer.zero_grad(set_to_none=True)
            prob = model(batch, horizon) if use_joint else model(batch)
            loss = loss_by_fold(prob, batch["target_freq"]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model


@torch.no_grad()
def predict(model, examples, use_joint, device, batch_size):
    model.eval()
    output = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start+batch_size]
        batch = collate(chunk, device)
        horizon = torch.tensor(
            [(x["target_generation"] - x["cutoff"]) / 10.0 for x in chunk],
            dtype=torch.float32, device=device,
        )
        prob = model(batch, horizon) if use_joint else model(batch)
        prob = prob.cpu().numpy()
        for ex, p in zip(chunk, prob):
            output.append((ex, p))
    return output


def score_rows(predictions, blend):
    rows = []
    for ex, pred in predictions:
        p = np.clip((1-blend) * ex["cutoff_freq"] + blend * pred, 1e-7, 1.0)
        p0 = np.clip(ex["cutoff_freq"], 1e-5, 1.0)
        p0 = p0 / p0.sum(axis=-1, keepdims=True)
        q = ex["target_freq"]
        mae = np.abs(p-q).mean()
        brier = ((p-q)**2).sum(axis=-1).mean()
        nll = -(q * np.log(p)).sum(axis=-1).mean()
        p0_mae = np.abs(p0-q).mean()
        p0_brier = ((p0-q)**2).sum(axis=-1).mean()
        p0_nll = -(q * np.log(p0)).sum(axis=-1).mean()
        rows.append({
            "scenario": ex["scenario"], "seed": ex["seed"], "population": ex["population"],
            "fold_id": ex["fold_id"], "cutoff": ex["cutoff"],
            "target_generation": ex["target_generation"],
            "base_frequency_mae": float(mae), "multiclass_brier": float(brier),
            "categorical_log_loss": float(nll), "persistence_blend": blend,
            "persistence_base_frequency_mae": float(p0_mae),
            "persistence_multiclass_brier": float(p0_brier),
            "persistence_categorical_log_loss": float(p0_nll),
        })
    return rows


def macro_score(rows, metric):
    # Equal weight to folds within population, populations within seed, then seeds.
    per_pop = defaultdict(list)
    for r in rows:
        per_pop[(r["seed"], r["population"])].append(float(r[metric]))
    per_seed = defaultdict(list)
    for (seed, _), vals in per_pop.items():
        per_seed[seed].append(float(np.mean(vals)))
    return float(np.mean([np.mean(v) for v in per_seed.values()]))


def bootstrap_ci(values, seed, reps=5000):
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    samples = rng.choice(x, (reps, len(x)), replace=True).mean(axis=1)
    return [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--train-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--calibration-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--test-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--scenarios", nargs="+", default=["neutral", "heterogeneous", "context", "regime_shift", "recombination", "selection_only", "epistasis"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--bootstrap-replicates", type=int, default=5000)
    a = ap.parse_args()
    split_sets = [set(a.train_seeds), set(a.calibration_seeds), set(a.test_seeds)]
    if any(split_sets[i] & split_sets[j] for i in range(3) for j in range(i+1, 3)):
        ap.error("train, calibration, and test seeds must be disjoint")
    if not all(split_sets):
        ap.error("all three seed splits must be nonempty")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    test_rows_all, selections = [], []

    for scenario_i, scenario in enumerate(a.scenarios):
        train_rows, sites = load_scenario(a.sim_dir, scenario, a.train_seeds)
        cal_rows, cal_sites = load_scenario(a.sim_dir, scenario, a.calibration_seeds)
        test_rows, test_sites = load_scenario(a.sim_dir, scenario, a.test_seeds)
        if sites != cal_sites or sites != test_sites:
            raise ValueError("Genome length differs across seed splits")
        for model_name, use_joint in (("per_site_gru", False), ("joint_genome_temporal", True)):
            torch.manual_seed(a.seed + scenario_i)
            model = JointGenomeTemporal(sites) if use_joint else PerSiteGRU()
            model = train_model(model, train_rows, use_joint, device,
                                a.epochs, a.batch_size, a.seed + scenario_i)
            cal_pred = predict(model, cal_rows, use_joint, device, a.batch_size)
            blend_scores = []
            for blend in BLENDS:
                scored = score_rows(cal_pred, blend)
                blend_scores.append((macro_score(scored, "categorical_log_loss"), blend))
            cal_loss, selected_blend = min(blend_scores)
            test_pred = predict(model, test_rows, use_joint, device, a.batch_size)
            scored_test = score_rows(test_pred, selected_blend)
            for r in scored_test:
                r["model"] = model_name
            test_rows_all.extend(scored_test)
            selections.append({
                "scenario": scenario, "model": model_name,
                "selected_persistence_blend": selected_blend,
                "calibration_macro_log_loss": cal_loss,
                "n_train_folds": len(train_rows), "n_calibration_folds": len(cal_rows),
                "n_test_folds": len(test_rows), "device": device,
            })
            torch.save(model.state_dict(), out / f"{scenario}_{model_name}.pt")
            print(f"{scenario} {model_name} blend={selected_blend} cal_nll={cal_loss:.5f}", flush=True)

    write_csv(out / "heldout_fold_metrics.csv", test_rows_all)
    write_csv(out / "model_selections.csv", selections)
    summary = []
    for scenario in a.scenarios:
        for model_name in ("persistence", "per_site_gru", "joint_genome_temporal"):
            subset = [r for r in test_rows_all if r["scenario"] == scenario and
                      (r.get("model") == model_name if model_name != "persistence"
                       else r.get("model") == "per_site_gru")]
            if model_name == "persistence":
                # Score the same held-out folds with zero GRU blend.
                subset = [dict(r, model="persistence", persistence_blend=0.0,
                               base_frequency_mae=r["persistence_base_frequency_mae"],
                               multiclass_brier=r["persistence_multiclass_brier"],
                               categorical_log_loss=r["persistence_categorical_log_loss"])
                          for r in subset]
            if not subset:
                continue
            seed_values = defaultdict(list)
            for r in subset:
                seed_values[int(r["seed"])].append(r)
            seed_scores = {}
            for seed, vals in seed_values.items():
                per_pop = defaultdict(list)
                for r in vals:
                    per_pop[r["population"]].append([r[m] for m in METRICS])
                seed_scores[seed] = np.mean([np.mean(v, axis=0) for v in per_pop.values()], axis=0)
            for mi, metric in enumerate(METRICS):
                vals = [x[mi] for x in seed_scores.values()]
                summary.append({
                    "scenario": scenario, "model": model_name, "metric": metric,
                    "mean_over_test_seeds": float(np.mean(vals)),
                    "test_seed_cluster_bootstrap_95pct_ci": json.dumps(bootstrap_ci(vals, a.seed+mi, a.bootstrap_replicates)),
                    "n_test_seeds": len(vals),
                })
    write_csv(out / "summary_by_scenario.csv", summary)

    delta_rows = []
    for scenario in a.scenarios:
        for metric in METRICS:
            values = {}
            for model_name in ("persistence", "per_site_gru", "joint_genome_temporal"):
                subset = [r for r in test_rows_all if r["scenario"] == scenario and
                          (r["model"] == model_name if model_name != "persistence"
                           else r["model"] == "per_site_gru")]
                metric_key = {
                    "persistence": {
                        "base_frequency_mae": "persistence_base_frequency_mae",
                        "multiclass_brier": "persistence_multiclass_brier",
                        "categorical_log_loss": "persistence_categorical_log_loss",
                    },
                    "per_site_gru": {}, "joint_genome_temporal": {},
                }[model_name].get(metric, metric)
                per_seed_pop = defaultdict(list)
                for r in subset:
                    per_seed_pop[(r["seed"], r["population"])].append(float(r[metric_key]))
                per_seed = defaultdict(list)
                for (seed, _), v in per_seed_pop.items():
                    per_seed[seed].append(float(np.mean(v)))
                values[model_name] = {seed: float(np.mean(v)) for seed, v in per_seed.items()}
            for left, right in (("per_site_gru", "persistence"),
                                ("joint_genome_temporal", "per_site_gru"),
                                ("joint_genome_temporal", "persistence")):
                common = sorted(set(values[left]) & set(values[right]))
                delta = [values[left][s] - values[right][s] for s in common]
                delta_rows.append({
                    "scenario": scenario, "comparison": f"{left}_minus_{right}", "metric": metric,
                    "mean_paired_test_seed_delta": float(np.mean(delta)),
                    "test_seed_cluster_bootstrap_95pct_ci": json.dumps(bootstrap_ci(delta, a.seed+len(delta_rows), a.bootstrap_replicates)),
                    "n_test_seeds": len(delta), "negative_favors_left": True,
                })
    write_csv(out / "paired_deltas_by_scenario.csv", delta_rows)

    report = {
        "status": "EXPLORATORY_V3A_WHOLE_GENOME_TEMPORAL_SIMULATOR",
        "data": "96-site, four-base synthetic clone genomes; sampled snapshots; forward-time V3A-style simulator",
        "models": {
            "per_site_gru": "A shared GRU forecasts each site's four-base frequency from that site's history only.",
            "joint_genome_temporal": "A Transformer self-attends over each historical clone genome; mean/max set pooling summarizes sampled clones; a GRU processes snapshots with generation and interval features; a head forecasts all site frequencies jointly.",
            "persistence": "Reuse the cutoff snapshot's site frequencies.",
        },
        "dependency_features": "No explicit dependency labels; cross-site information enters through clone-sequence self-attention.",
        "output_scope": "Forecasts population-level per-site base frequencies, not autoregressive future clone haplotypes.",
        "validation": "Independent simulation seeds are assigned wholly to train, calibration, or test; persistence blending is selected on calibration seeds.",
        "train_seeds": a.train_seeds, "calibration_seeds": a.calibration_seeds,
        "test_seeds": a.test_seeds, "scenarios": a.scenarios, "device": device,
        "caveats": [
            "The model input contains sampled clone genomes, but the prediction head outputs per-site base frequencies; it does not model the full joint probability of a future haplotype.",
            "Simulator results test whether the architecture can exploit patterns generated by these specified mechanisms; they do not establish biological validity.",
            "Scenario-level tests use independent seeds but the same scenario mechanism in training and testing.",
        ],
        "outputs": ["heldout_fold_metrics.csv", "model_selections.csv", "summary_by_scenario.csv", "paired_deltas_by_scenario.csv", "model checkpoints"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
