#!/usr/bin/env python3
"""Matched LTEE comparison of persistence, per-variant GRU, and cross-variant GRU.

Input is the C7AE temporal_forecast_rows.jsonl file. Every example is one
(population, cutoff, target) snapshot containing multiple variants and their
pre-cutoff frequency histories. The cross-site model uses a small learned
latent-token bottleneck for attention, so memory grows linearly (rather than
quadratically) with the number of variants in an LTEE snapshot.

No Evo2, gene annotation, RegulonDB, or future outcomes are used as features.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

EPS = 1e-6
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
METRICS = ("frequency_mae", "target_clone_brier", "target_clone_log_loss")
SPLITS = ("TRAIN_CANDIDATE", "CALIBRATION_CANDIDATE", "CONFIRMATION_CANDIDATE")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def key_of(r):
    return (str(r["population"]), int(r["cutoff_generation"]), int(r["target_generation"]))


def variant_id(r):
    return str(r.get("evo2_variant_id") or r.get("variant_id") or r.get("sequence_id", ""))


def static_vector(r, genome_length):
    pos = int(r.get("position_1based", 1))
    x = (pos - 1) / max(1, genome_length - 1)
    ang = 2.0 * math.pi * x
    # The prepared history rows reliably retain cutoff_allele, but not always
    # ref/alt separately. Encode the observed focal allele without mislabeling it.
    base = str(r.get("alternate_allele", r.get("alt", r.get("cutoff_allele", "N")))).upper()
    out = [x, math.sin(ang), math.cos(ang)]
    out.extend([float(base == b) for b in "ACGT"])
    out.append(float(base not in "ACGT"))
    return np.asarray(out, dtype=np.float32)


def make_groups(rows, genome_length):
    grouped = defaultdict(list)
    for r in rows:
        if r.get("split") not in SPLITS:
            raise ValueError(f"Unexpected split label {r.get('split')!r}")
        if not r.get("history"):
            raise ValueError(f"Empty history for {key_of(r)} variant={variant_id(r)}")
        grouped[(key_of(r), str(r["split"]))].append(r)

    groups = []
    for (key, split), rs in grouped.items():
        rs.sort(key=lambda r: (int(r.get("position_1based", 0)), variant_id(r)))
        if len({variant_id(r) for r in rs}) != len(rs):
            raise ValueError(f"Duplicate variant within forecast snapshot: {key}")
        all_gens = sorted({int(item[0]) for r in rs for item in r["history"]})
        if not all_gens or all_gens[-1] != key[1]:
            raise ValueError(f"History does not end at cutoff for {key}")
        gen_index = {g: i for i, g in enumerate(all_gens)}
        t, v = len(all_gens), len(rs)
        # Channels: frequency, log(sample count), generation, generation gap, observed.
        hist = np.zeros((t, v, 5), dtype=np.float32)
        for j, r in enumerate(rs):
            prev = None
            for gen0, k0, n0 in r["history"]:
                gen, k, n = int(gen0), int(k0), int(n0)
                if n <= 0 or k < 0 or k > n or gen not in gen_index:
                    raise ValueError(f"Invalid history tuple {(gen,k,n)} for {key}")
                ti = gen_index[gen]
                gap = 0 if prev is None else gen - prev
                if gap < 0:
                    raise ValueError(f"History not sorted for {key}")
                hist[ti, j] = [k / n, math.log1p(n) / math.log(100.0),
                               gen / 50000.0, gap / 50000.0, 1.0]
                prev = gen
        target = np.asarray([float(r["target_frequency"]) for r in rs], dtype=np.float32)
        cutoff = np.asarray([float(r["cutoff_frequency"]) for r in rs], dtype=np.float32)
        n_target = np.asarray([int(r.get("n_target_clones", 1)) for r in rs], dtype=np.float32)
        if np.any((target < 0) | (target > 1)) or np.any((cutoff < 0) | (cutoff > 1)):
            raise ValueError(f"Frequency outside [0,1] for {key}")
        groups.append({
            "key": key, "population": key[0], "split": split,
            "cutoff": key[1], "target_generation": key[2],
            "horizon": (key[2] - key[1]) / 50000.0,
            "rows": rs, "history": hist,
            "static": np.stack([static_vector(r, genome_length) for r in rs]),
            "target": target, "cutoff_q": cutoff, "n_target": n_target,
        })
    return groups


class PerVariantGRU(nn.Module):
    """Shared temporal GRU per variant; variants do not communicate."""
    def __init__(self, static_dim, hidden=32):
        super().__init__()
        self.gru = nn.GRU(5 + static_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, batch):
        x = batch["history"]
        b, t, v, c = x.shape
        st = batch["static"][:, None, :, :].expand(-1, t, -1, -1)
        x = torch.cat([x, st], dim=-1).permute(0, 2, 1, 3).reshape(b * v, t, c + st.shape[-1])
        lens = batch["lengths"][:, None].expand(-1, v).reshape(-1)
        _, h = self.gru(pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False))
        h = h[-1].reshape(b, v, -1)
        horizon = batch["horizon"][:, None, None].expand(-1, v, 1)
        return self.head(torch.cat([h, horizon], dim=-1)).squeeze(-1)


class LatentCrossVariantGRU(nn.Module):
    """Linear-memory cross-variant attention at every snapshot, then a GRU."""
    def __init__(self, static_dim, hidden=32, heads=4, n_latents=32):
        super().__init__()
        self.input = nn.Linear(5 + static_dim, hidden)
        self.latents = nn.Parameter(torch.randn(n_latents, hidden) * 0.02)
        self.read_sites = nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=0.1)
        self.send_context = nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=0.1)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.temporal = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, batch):
        x = batch["history"]
        b, t, v, _ = x.shape
        st = batch["static"][:, None, :, :].expand(-1, t, -1, -1)
        x = self.input(torch.cat([x, st], dim=-1)).reshape(b * t, v, -1)
        pad_v = (~batch["variant_mask"])[:, None, :].expand(-1, t, -1).reshape(b * t, v)
        lat = self.latents[None, :, :].expand(b * t, -1, -1)
        context, _ = self.read_sites(lat, x, x, key_padding_mask=pad_v, need_weights=False)
        context = self.norm1(lat + context)
        message, _ = self.send_context(x, context, context, need_weights=False)
        x = self.norm2(x + message).reshape(b, t, v, -1)
        x = x.permute(0, 2, 1, 3).reshape(b * v, t, -1)
        lens = batch["lengths"][:, None].expand(-1, v).reshape(-1)
        _, h = self.temporal(pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False))
        h = h[-1].reshape(b, v, -1)
        horizon = batch["horizon"][:, None, None].expand(-1, v, 1)
        return self.head(torch.cat([h, horizon], dim=-1)).squeeze(-1)


def collate(groups, device):
    b = len(groups)
    tmax = max(g["history"].shape[0] for g in groups)
    vmax = max(g["history"].shape[1] for g in groups)
    sdim = groups[0]["static"].shape[-1]
    hist = np.zeros((b, tmax, vmax, 5), dtype=np.float32)
    static = np.zeros((b, vmax, sdim), dtype=np.float32)
    mask = np.zeros((b, vmax), dtype=bool)
    lengths = np.zeros(b, dtype=np.int64)
    target = np.zeros((b, vmax), dtype=np.float32)
    cutoff = np.zeros((b, vmax), dtype=np.float32)
    n_target = np.ones((b, vmax), dtype=np.float32)
    horizon = np.zeros(b, dtype=np.float32)
    for i, g in enumerate(groups):
        t, v = g["history"].shape[:2]
        hist[i, :t, :v] = g["history"]
        static[i, :v] = g["static"]
        mask[i, :v] = True
        lengths[i] = t
        target[i, :v] = g["target"]
        cutoff[i, :v] = g["cutoff_q"]
        n_target[i, :v] = g["n_target"]
        horizon[i] = g["horizon"]
    return {
        "history": torch.as_tensor(hist, device=device),
        "static": torch.as_tensor(static, device=device),
        "variant_mask": torch.as_tensor(mask, device=device),
        "lengths": torch.as_tensor(lengths, dtype=torch.long),
        "target": torch.as_tensor(target, device=device),
        "cutoff_q": torch.as_tensor(cutoff, device=device),
        "n_target": torch.as_tensor(n_target, device=device),
        "horizon": torch.as_tensor(horizon, device=device),
    }


def fit_model(train_groups, model_name, device, epochs, batch_size, hidden, latents, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    static_dim = train_groups[0]["static"].shape[-1]
    model = (PerVariantGRU(static_dim, hidden) if model_name == "per_variant_gru"
             else LatentCrossVariantGRU(static_dim, hidden, 4, latents)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    # Equal population weight, then equal snapshot weight within population.
    folds_by_pop = defaultdict(int)
    for g in train_groups: folds_by_pop[g["population"]] += 1
    group_weight = {id(g): 1.0 / len(folds_by_pop) / folds_by_pop[g["population"]] for g in train_groups}
    rng = random.Random(seed + 1)
    for _ in range(epochs):
        order = list(range(len(train_groups))); rng.shuffle(order)
        model.train()
        for start in range(0, len(order), batch_size):
            gs = [train_groups[i] for i in order[start:start + batch_size]]
            batch = collate(gs, device)
            logits = model(batch)
            losses = F.binary_cross_entropy_with_logits(logits, batch["target"], reduction="none")
            mask = batch["variant_mask"].float()
            per_group = (losses * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            weights = torch.tensor([group_weight[id(g)] for g in gs], device=device, dtype=torch.float32)
            loss = (per_group * weights).sum() / weights.sum().clamp_min(1e-12)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model


@torch.no_grad()
def predict_groups(model, groups, device, batch_size):
    model.eval(); out = {}
    for start in range(0, len(groups), batch_size):
        gs = groups[start:start + batch_size]
        logits = model(collate(gs, device)).cpu().numpy()
        for i, g in enumerate(gs):
            v = len(g["rows"])
            out[g["key"]] = 1.0 / (1.0 + np.exp(-np.clip(logits[i, :v], -30, 30)))
    return out


def score_rows(groups, pred_by_key, blend):
    rows = []
    for g in groups:
        pred = (1 - blend) * g["cutoff_q"] + blend * pred_by_key[g["key"]]
        for r, q, p in zip(g["rows"], g["target"], np.clip(pred, EPS, 1 - EPS)):
            rows.append({
                "population": g["population"], "cutoff_generation": g["cutoff"],
                "target_generation": g["target_generation"], "variant_id": variant_id(r),
                "target_frequency": float(q), "prediction": float(p),
                "frequency_mae": abs(float(q) - float(p)),
                "target_clone_brier": float(q * (1-p)**2 + (1-q)*p**2),
                "target_clone_log_loss": float(-q*math.log(float(p))-(1-q)*math.log(1-float(p))),
            })
    return rows


def macro_metrics(scored):
    by_fold = defaultdict(lambda: defaultdict(list))
    for r in scored:
        k = (r["population"], r["cutoff_generation"], r["target_generation"])
        for m in METRICS: by_fold[k][m].append(float(r[m]))
    by_pop = defaultdict(lambda: defaultdict(list))
    for (pop, _, _), mm in by_fold.items():
        for m in METRICS: by_pop[pop][m].append(float(np.mean(mm[m])))
    return {p: {m: float(np.mean(v[m])) for m in METRICS} for p, v in by_pop.items()}


def bootstrap_ci(vals, seed, n=5000):
    vals = np.asarray(vals, dtype=float)
    if len(vals) < 2: return [None, None]
    rng = np.random.default_rng(seed)
    draw = rng.choice(vals, size=(n, len(vals)), replace=True).mean(axis=1)
    return [float(np.quantile(draw, .025)), float(np.quantile(draw, .975))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--histories", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--genome-length", type=int, default=4629812)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=1, help="Snapshot groups per update; 1 is safest for large snapshots")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--latents", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--bootstrap-replicates", type=int, default=5000)
    a = ap.parse_args()

    raw = read_jsonl(Path(a.histories))
    if not raw: raise ValueError("History file is empty")
    groups = make_groups(raw, a.genome_length)
    splits_seen = sorted({g["split"] for g in groups})
    if set(splits_seen) != set(SPLITS):
        raise ValueError(f"Expected splits {SPLITS}, found {splits_seen}")
    pops = sorted({g["population"] for g in groups})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    heldout_predictions, selections = [], []
    model_names = ("per_variant_gru", "cross_variant_latent_attention_gru")

    for oi, held in enumerate(pops):
        train = [g for g in groups if g["population"] != held and g["split"] == "TRAIN_CANDIDATE"]
        cal = [g for g in groups if g["population"] != held and g["split"] == "CALIBRATION_CANDIDATE"]
        test = [g for g in groups if g["population"] == held and g["split"] == "CONFIRMATION_CANDIDATE"]
        if not train or not cal or not test:
            raise ValueError(f"Missing split groups for {held}: train/cal/test={len(train)}/{len(cal)}/{len(test)}")
        for mi, model_name in enumerate(model_names):
            seed = a.seed + oi * 101 + mi
            model = fit_model(train, model_name, device, a.epochs, a.batch_size, a.hidden, a.latents, seed)
            cal_raw = predict_groups(model, cal, device, a.batch_size)
            best_blend, best_loss = None, float("inf")
            for blend in BLENDS:
                scores = macro_metrics(score_rows(cal, cal_raw, blend))
                loss = float(np.mean([v["target_clone_log_loss"] for v in scores.values()]))
                if loss < best_loss: best_blend, best_loss = blend, loss
            test_raw = predict_groups(model, test, device, a.batch_size)
            scored = score_rows(test, test_raw, best_blend)
            for row in scored:
                row["model"] = model_name; row["selected_persistence_blend"] = best_blend
            heldout_predictions.extend(scored)
            selections.append({"heldout_population": held, "model": model_name,
                               "selected_persistence_blend": best_blend,
                               "calibration_macro_log_loss": best_loss,
                               "n_train_snapshot_groups": len(train), "n_calibration_snapshot_groups": len(cal),
                               "n_test_snapshot_groups": len(test),
                               "n_train_variants": sum(len(g["rows"]) for g in train),
                               "n_calibration_variants": sum(len(g["rows"]) for g in cal),
                               "n_test_variants": sum(len(g["rows"]) for g in test)})
            torch.save(model.state_dict(), out / f"{held}_{model_name}.pt")
            print(f"heldout={held} model={model_name} blend={best_blend:.2f} cal_logloss={best_loss:.5f}", flush=True)
        for g in test:
            for r, q, p in zip(g["rows"], g["target"], g["cutoff_q"]):
                pp = float(np.clip(p, EPS, 1-EPS))
                heldout_predictions.append({"population":g["population"],"cutoff_generation":g["cutoff"],
                    "target_generation":g["target_generation"],"variant_id":variant_id(r),
                    "target_frequency":float(q),"prediction":pp,"frequency_mae":abs(float(q)-pp),
                    "target_clone_brier":float(q*(1-pp)**2+(1-q)*pp**2),
                    "target_clone_log_loss":float(-q*math.log(pp)-(1-q)*math.log(1-pp)),
                    "model":"persistence","selected_persistence_blend":0.0})

    write_csv(out / "heldout_predictions.csv", heldout_predictions)
    write_csv(out / "outer_model_selections.csv", selections)
    test_scored = [r for r in heldout_predictions]
    pop_scores = {m: macro_metrics([r for r in test_scored if r["model"] == m])
                  for m in ("persistence",) + model_names}
    metric_rows, delta_rows = [], []
    for model, scores in pop_scores.items():
        for metric in METRICS:
            vals = [v[metric] for v in scores.values()]
            metric_rows.append({"model":model,"metric":metric,"mean_over_heldout_populations":float(np.mean(vals)),
                "population_cluster_bootstrap_95pct_ci":json.dumps(bootstrap_ci(vals,a.seed+len(metric_rows),a.bootstrap_replicates)),
                "n_population_clusters":len(vals)})
    comparisons = (("per_variant_gru", "persistence"),
                   ("cross_variant_latent_attention_gru", "per_variant_gru"),
                   ("cross_variant_latent_attention_gru", "persistence"))
    for left, right in comparisons:
        common = sorted(set(pop_scores[left]) & set(pop_scores[right]))
        for metric in METRICS:
            delta = [pop_scores[left][p][metric] - pop_scores[right][p][metric] for p in common]
            delta_rows.append({"comparison":f"{left}_minus_{right}","metric":metric,
                "mean_paired_population_delta":float(np.mean(delta)),
                "population_cluster_bootstrap_95pct_ci":json.dumps(bootstrap_ci(delta,a.seed+100+len(delta_rows),a.bootstrap_replicates)),
                "n_population_clusters":len(delta),"negative_favors_left":True})
    write_csv(out / "overall_model_metrics.csv", metric_rows)
    write_csv(out / "paired_population_deltas.csv", delta_rows)
    split_counts = {s:{"snapshot_groups":sum(g["split"]==s for g in groups),
                       "variant_rows":sum(len(g["rows"]) for g in groups if g["split"]==s)} for s in SPLITS}
    report = {
        "status":"EXPLORATORY_LTEE_CROSS_VARIANT_GRU_LOPO",
        "models":{"persistence":"Predict cutoff_frequency.",
                  "per_variant_gru":"Shared GRU reads each mutation's own frequency history; no communication between mutations.",
                  "cross_variant_latent_attention_gru":"At every historical snapshot, variant tokens attend to 32 learned global latent tokens that summarize and redistribute information across variants; then a temporal GRU forecasts each variant."},
        "features":"Per-variant sampled q, clone sample count, generation, generation gap, observed-history mask, normalized coordinate and ref/alt identity.",
        "validation":"Nested leave-one-population-out; train on TRAIN_CANDIDATE rows from the other populations, select persistence blend on their CALIBRATION_CANDIDATE rows, score held-out CONFIRMATION_CANDIDATE rows.",
        "loss":"Fractional binary cross entropy; equal population and snapshot weighting during training. Metrics are macro averaged by snapshot then population.",
        "n_populations":len(pops),"n_forecast_rows":len(raw),"split_counts":split_counts,
        "n_confirmation_snapshot_groups":sum(g["split"]=="CONFIRMATION_CANDIDATE" for g in groups),
        "attention_latent_count":a.latents,"hidden_dim":a.hidden,"epochs":a.epochs,"device":device,
        "limitations":["The cross-site module is a linear-memory latent bottleneck adaptation, not full all-pairs self-attention; full attention is quadratic and impractical for thousands of LTEE variants per snapshot.",
                       "The attention can learn predictive co-movement, not causal gene regulation.",
                       "This is development evidence on previously inspected LTEE outcomes; only 12 population clusters.",
                       "No Evo2, annotation, RegulonDB, or clone-level pairwise co-occurrence features are included."],
        "outputs":["heldout_predictions.csv","outer_model_selections.csv","overall_model_metrics.csv","paired_population_deltas.csv","per-fold model checkpoints"]}
    (out / "report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
