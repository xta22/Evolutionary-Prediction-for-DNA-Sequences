#!/usr/bin/env python3
"""Benchmark GRU heads on C7AH sparse-genome simulation outputs.

Models: persistence, per-variant GRU, and cross-variant attention + temporal GRU.
No gene/function tags or fitness truth are loaded. Input is the public/ directory
created by stage42c7ah_sparse_genome_simulator.py.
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
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
METRICS = ("frequency_mae", "target_clone_brier", "target_clone_log_loss")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def onehot_base(base):
    out = np.zeros(4, dtype=np.float32)
    out["ACGT".index(base)] = 1.0
    return out


def static_features(row, genome_length):
    p = (int(row["position_1based"]) - 1) / max(1, genome_length - 1)
    ang = 2.0 * math.pi * p
    return np.concatenate((
        np.asarray([p, math.sin(ang), math.cos(ang)], dtype=np.float32),
        onehot_base(row["ref"]), onehot_base(row["alt"]),
    ))


def load_examples(root, scenario, seeds):
    root = Path(root)
    ref_info = json.loads((root / "reference_info.json").read_text(encoding="utf-8"))
    genome_length = int(ref_info["length"])
    examples = []
    max_generation = int(json.loads((root / "config.json").read_text(encoding="utf-8")).get("generations", 1))
    max_gap = int(json.loads((root / "config.json").read_text(encoding="utf-8")).get("observe_step", 1))
    for seed in seeds:
        seed_dir = root / scenario / f"seed_{seed}"
        if not seed_dir.is_dir():
            raise FileNotFoundError(seed_dir)
        for pop_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir() and p.name.startswith("P")):
            rows = read_csv(pop_dir / "forecast_rows.csv")
            by_fold = defaultdict(list)
            for r in rows:
                by_fold[r["fold_id"]].append(r)
            for fold_id, fold_rows in by_fold.items():
                fold_rows.sort(key=lambda r: int(r["position_1based"]))
                gens = [int(x) for x in fold_rows[0]["history_generations"].split(";")]
                expected_len = len(gens)
                if not gens or gens[-1] != int(fold_rows[0]["cutoff_generation"]):
                    raise ValueError(f"History does not end at cutoff: {pop_dir}/{fold_id}")
                if any(len(r["history_generations"].split(";")) != expected_len for r in fold_rows):
                    raise ValueError(f"Inconsistent generation history: {pop_dir}/{fold_id}")
                q = np.asarray([[float(x) for x in r["history_q"].split(";")] for r in fold_rows], dtype=np.float32)
                if q.shape != (len(fold_rows), expected_len):
                    raise ValueError(f"History frequency shape mismatch: {pop_dir}/{fold_id}")
                n_hist = [int(x) for x in fold_rows[0]["history_n"].split(";")]
                if len(n_hist) != expected_len:
                    raise ValueError(f"History sample-size mismatch: {pop_dir}/{fold_id}")
                gaps = [0] + [gens[i] - gens[i-1] for i in range(1, len(gens))]
                max_gap = max(max_gap, *gaps)
                y_count = np.asarray([int(r["target_count"]) for r in fold_rows], dtype=np.float32)
                y_n = np.asarray([int(r["target_sample_size"]) for r in fold_rows], dtype=np.float32)
                if len(set(y_n.tolist())) != 1:
                    raise ValueError(f"Target sample size varies within fold: {pop_dir}/{fold_id}")
                y = y_count / y_n
                if not np.allclose(y, [float(r["target_q"]) for r in fold_rows], atol=1e-7):
                    raise ValueError(f"target_count / target_sample_size does not match target_q: {pop_dir}/{fold_id}")
                cutoff = int(fold_rows[0]["cutoff_generation"])
                target = int(fold_rows[0]["target_generation"])
                if any(int(r["cutoff_generation"]) != cutoff or int(r["target_generation"]) != target for r in fold_rows):
                    raise ValueError(f"Inconsistent fold endpoints: {pop_dir}/{fold_id}")
                examples.append({
                    "scenario": scenario, "seed": int(seed), "population": pop_dir.name,
                    "fold_id": fold_id, "cutoff": cutoff, "target_generation": target,
                    "horizon": target - cutoff, "horizon_scale": max_generation,
                    "generations": gens, "gaps": gaps,
                    "q": q, "static": np.stack([static_features(r, genome_length) for r in fold_rows]),
                    "functional_tags": [r["functional_tag"] for r in fold_rows],
                    "functional_tags_shuffled": [r["functional_tag_shuffled"] for r in fold_rows],
                    "target_count": y_count, "target_n": y_n, "target_q": y,
                    "cutoff_q": q[:, -1], "n_variants": len(fold_rows),
                })
    if not examples:
        raise ValueError(f"No forecast examples found for scenario {scenario}")
    for ex in examples:
        ex["time_features"] = np.asarray([
            [g / max_generation, gap / max_gap] for g, gap in zip(ex["generations"], ex["gaps"])
        ], dtype=np.float32)
    return examples, genome_length, max_generation, max_gap


def collate(examples, device):
    b = len(examples)
    tmax = max(len(x["generations"]) for x in examples)
    vmax = max(x["n_variants"] for x in examples)
    sdim = examples[0]["static"].shape[-1]
    q = np.zeros((b, tmax, vmax), dtype=np.float32)
    times = np.zeros((b, tmax, 2), dtype=np.float32)
    static = np.zeros((b, vmax, sdim), dtype=np.float32)
    mask = np.zeros((b, vmax), dtype=bool)
    lengths = np.zeros(b, dtype=np.int64)
    y = np.zeros((b, vmax), dtype=np.float32)
    yn = np.ones((b, vmax), dtype=np.float32)
    cutoff_q = np.zeros((b, vmax), dtype=np.float32)
    horizon = np.zeros(b, dtype=np.float32)
    for i, ex in enumerate(examples):
        t, v = ex["q"].shape[1], ex["q"].shape[0]
        lengths[i] = t
        q[i, :t, :v] = ex["q"].T
        times[i, :t] = ex["time_features"]
        static[i, :v] = ex["static"]
        mask[i, :v] = True
        y[i, :v] = ex["target_q"]
        yn[i, :v] = ex["target_n"]
        cutoff_q[i, :v] = ex["cutoff_q"]
        horizon[i] = ex["horizon"] / max(1, ex["horizon_scale"])
    return {
        "q": torch.as_tensor(q, device=device),
        "times": torch.as_tensor(times, device=device),
        "static": torch.as_tensor(static, device=device),
        "variant_mask": torch.as_tensor(mask, device=device),
        "lengths": torch.as_tensor(lengths, dtype=torch.long),
        "target_q": torch.as_tensor(y, device=device),
        "target_n": torch.as_tensor(yn, device=device),
        "cutoff_q": torch.as_tensor(cutoff_q, device=device),
        "horizon": torch.as_tensor(horizon, device=device),
    }


class PerVariantGRU(nn.Module):
    """Same shared temporal GRU per mutation; no cross-variant communication."""
    def __init__(self, static_dim, hidden=32):
        super().__init__()
        self.gru = nn.GRU(1 + 2 + static_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, b):
        q, times, static = b["q"], b["times"], b["static"]
        n, t, v = q.shape
        time = times[:, :, None, :].expand(-1, -1, v, -1)
        st = static[:, None, :, :].expand(-1, t, -1, -1)
        x = torch.cat([q[..., None], time, st], dim=-1).permute(0, 2, 1, 3).reshape(n*v, t, -1)
        lens = b["lengths"][:, None].expand(-1, v).reshape(-1)
        _, h = self.gru(pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False))
        h = h[-1].reshape(n, v, -1)
        logits = self.head(torch.cat([h, b["horizon"][:, None, None].expand(-1, v, 1)], dim=-1)).squeeze(-1)
        return logits


class CrossVariantAttentionGRU(nn.Module):
    """Attention across variants at every past snapshot, followed by a temporal GRU."""
    def __init__(self, static_dim, hidden=32, heads=4):
        super().__init__()
        self.input = nn.Linear(1 + 2 + static_dim, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=2*hidden,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.cross_variant = nn.TransformerEncoder(layer, num_layers=1)
        self.temporal = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, b):
        q, times, static = b["q"], b["times"], b["static"]
        n, t, v = q.shape
        time = times[:, :, None, :].expand(-1, -1, v, -1)
        st = static[:, None, :, :].expand(-1, t, -1, -1)
        x = self.input(torch.cat([q[..., None], time, st], dim=-1))
        x = x.reshape(n*t, v, -1)
        pad = (~b["variant_mask"])[:, None, :].expand(-1, t, -1).reshape(n*t, v)
        x = self.cross_variant(x, src_key_padding_mask=pad).reshape(n, t, v, -1)
        x = x.permute(0, 2, 1, 3).reshape(n*v, t, -1)
        lens = b["lengths"][:, None].expand(-1, v).reshape(-1)
        _, h = self.temporal(pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False))
        h = h[-1].reshape(n, v, -1)
        logits = self.head(torch.cat([h, b["horizon"][:, None, None].expand(-1, v, 1)], dim=-1)).squeeze(-1)
        return logits


def binomial_loss(logits, b):
    loss = F.binary_cross_entropy_with_logits(logits, b["target_q"], reduction="none")
    weighted = loss * b["target_n"] * b["variant_mask"]
    denom = (b["target_n"] * b["variant_mask"]).sum().clamp_min(1)
    return weighted.sum() / denom


def fit(model, examples, device, epochs, batch_size, seed):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    rng = random.Random(seed)
    for epoch in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        model.train()
        for start in range(0, len(order), batch_size):
            chunk = [examples[i] for i in order[start:start+batch_size]]
            b = collate(chunk, device)
            opt.zero_grad(set_to_none=True)
            loss = binomial_loss(model(b), b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def predict(model, examples, device, batch_size):
    model.eval()
    preds = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start+batch_size]
        b = collate(chunk, device)
        p = torch.sigmoid(model(b)).cpu().numpy()
        preds.extend([p[i, :x["n_variants"]] for i, x in enumerate(chunk)])
    return preds


def example_scores(ex, pred, blend, name):
    p = np.clip((1-blend)*ex["cutoff_q"] + blend*pred, 1e-7, 1-1e-7)
    q = ex["target_q"]
    n = ex["target_n"]
    k = ex["target_count"]
    brier = q*(1-p)**2 + (1-q)*p**2
    nll = -(k*np.log(p) + (n-k)*np.log1p(-p)) / n
    return {
        "scenario": ex["scenario"], "seed": ex["seed"], "population": ex["population"],
        "fold_id": ex["fold_id"], "cutoff_generation": ex["cutoff"],
        "target_generation": ex["target_generation"], "horizon": ex["horizon"],
        "n_candidate_variants": ex["n_variants"], "model": name, "blend": blend,
        "frequency_mae": float(np.mean(np.abs(p-q))),
        "target_clone_brier": float(np.mean(brier)),
        "target_clone_log_loss": float(np.mean(nll)),
    }


def macro_by_seed(rows, metric):
    by_pop = defaultdict(list)
    for r in rows:
        by_pop[(r["seed"], r["population"])].append(float(r[metric]))
    by_seed = defaultdict(list)
    for (seed, _), vals in by_pop.items():
        by_seed[seed].append(float(np.mean(vals)))
    return {seed: float(np.mean(vals)) for seed, vals in by_seed.items()}


def bootstrap_ci(values, seed, reps):
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    sims = rng.choice(x, size=(reps, len(x)), replace=True).mean(axis=1)
    return [float(np.quantile(sims, .025)), float(np.quantile(sims, .975))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True, help="C7AH public/ directory")
    ap.add_argument("--output", required=True)
    ap.add_argument("--train-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--calibration-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--test-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--scenarios", nargs="+", default=["neutral", "context_mutation", "tag_selection", "epistasis"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--bootstrap-replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()
    split = [set(a.train_seeds), set(a.calibration_seeds), set(a.test_seeds)]
    if any(split[i] & split[j] for i in range(3) for j in range(i+1, 3)):
        ap.error("train, calibration, and test seeds must be disjoint")
    if any(not x for x in split):
        ap.error("each seed split must be nonempty")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    all_test, selections = [], []
    static_dim = None
    data_counts = {}

    for si, scenario in enumerate(a.scenarios):
        tr, _, _, _ = load_examples(a.input_dir, scenario, a.train_seeds)
        ca, _, _, _ = load_examples(a.input_dir, scenario, a.calibration_seeds)
        te, _, _, _ = load_examples(a.input_dir, scenario, a.test_seeds)
        static_dim = tr[0]["static"].shape[-1]
        data_counts[scenario] = {"train_folds":len(tr), "calibration_folds":len(ca), "test_folds":len(te),
                                 "train_candidate_rows":sum(x["n_variants"] for x in tr),
                                 "calibration_candidate_rows":sum(x["n_variants"] for x in ca),
                                 "test_candidate_rows":sum(x["n_variants"] for x in te)}
        for mi, name in enumerate(("per_variant_gru", "cross_variant_attention_gru")):
            torch.manual_seed(a.seed + si*101 + mi)
            if name == "per_variant_gru":
                model = PerVariantGRU(static_dim, a.hidden)
            else:
                model = CrossVariantAttentionGRU(static_dim, a.hidden)
            model = fit(model, tr, device, a.epochs, a.batch_size, a.seed + si*101 + mi)
            cal_preds = predict(model, ca, device, a.batch_size)
            best_blend, best_loss = None, float("inf")
            for blend in BLENDS:
                scores = [example_scores(ex, p, blend, name) for ex, p in zip(ca, cal_preds)]
                seed_scores = macro_by_seed(scores, "target_clone_log_loss")
                loss = float(np.mean(list(seed_scores.values())))
                if loss < best_loss:
                    best_loss, best_blend = loss, blend
            test_preds = predict(model, te, device, a.batch_size)
            scored = [example_scores(ex, p, best_blend, name) for ex, p in zip(te, test_preds)]
            all_test.extend(scored)
            selections.append({"scenario":scenario,"model":name,"selected_persistence_blend":best_blend,
                               "calibration_macro_log_loss":best_loss,"n_train_folds":len(tr),
                               "n_calibration_folds":len(ca),"n_test_folds":len(te)})
            torch.save(model.state_dict(), out / f"{scenario}_{name}.pt")
            print(f"{scenario} {name}: blend={best_blend:.2f} calibration_log_loss={best_loss:.5f}", flush=True)

        # Persistence baseline is computed on exactly the same held-out folds.
        for ex in te:
            all_test.append(example_scores(ex, ex["cutoff_q"], 0.0, "persistence"))

    write_csv(out / "heldout_fold_metrics.csv", all_test)
    write_csv(out / "model_selections.csv", selections)
    summary, deltas = [], []
    for scenario in a.scenarios:
        for model_name in ("persistence", "per_variant_gru", "cross_variant_attention_gru"):
            rows = [r for r in all_test if r["scenario"] == scenario and r["model"] == model_name]
            for metric in METRICS:
                byseed = macro_by_seed(rows, metric)
                vals = list(byseed.values())
                summary.append({"scenario":scenario,"model":model_name,"metric":metric,
                                "mean_test_seed_macro":float(np.mean(vals)),
                                "test_seed_bootstrap_95pct_ci":json.dumps(bootstrap_ci(vals,a.seed+len(summary),a.bootstrap_replicates)),
                                "n_test_seeds":len(vals)})
        for metric in METRICS:
            models = ("per_variant_gru", "cross_variant_attention_gru", "persistence")
            vals = {m: macro_by_seed([r for r in all_test if r["scenario"]==scenario and r["model"]==m],metric) for m in models}
            for left, right in ((models[1], models[0]), (models[0], models[2]), (models[1], models[2])):
                common = sorted(set(vals[left]) & set(vals[right]))
                ds = [vals[left][s] - vals[right][s] for s in common]
                deltas.append({"scenario":scenario,"comparison":f"{left}_minus_{right}","metric":metric,
                               "mean_paired_test_seed_delta":float(np.mean(ds)),
                               "test_seed_bootstrap_95pct_ci":json.dumps(bootstrap_ci(ds,a.seed+len(deltas),a.bootstrap_replicates)),
                               "n_test_seeds":len(ds),"negative_favors_left":True})
    write_csv(out / "summary_by_scenario.csv", summary)
    write_csv(out / "paired_deltas_by_scenario.csv", deltas)
    report = {
        "status":"EXPLORATORY_C7AH_UNTAGGED_GRU_BENCHMARK",
        "purpose":"Run the prior per-site GRU and cross-site attention-GRU family on the new sparse-genome simulator before adding tag features.",
        "models":{
            "persistence":"Predict the cutoff sampled frequency.",
            "per_variant_gru":"A shared temporal GRU reads each candidate mutation's own sampled frequency history.",
            "cross_variant_attention_gru":"At each historical snapshot, self-attention exchanges information among candidate mutation tokens; a temporal GRU then produces each mutation's forecast. No explicit gene/function tags are loaded."
        },
        "loss":"Binomial negative log likelihood from target_count and target_sample_size; reported per sampled clone.",
        "validation":"Seed-grouped train/calibration/test split. Persistence blend is selected on calibration seeds; test seeds are not used for fitting or calibration.",
        "train_seeds":a.train_seeds,"calibration_seeds":a.calibration_seeds,"test_seeds":a.test_seeds,
        "scenarios":a.scenarios,"device":device,"data_counts":data_counts,
        "limitations":[
            "This is the untagged architecture benchmark; the next tagger experiment should reuse the same split and add functional_tag or functional_tag_shuffled as a separate input ablation.",
            "The attention model learns cross-variant statistical context from frequency histories; this script does not pass explicit clone-level pairwise co-occurrence counts.",
            "With the current five-seed pilot, the test split contains only one independent seed; scores are a pipeline check, not a stable performance estimate."
        ],
        "outputs":["heldout_fold_metrics.csv","model_selections.csv","summary_by_scenario.csv","paired_deltas_by_scenario.csv","model checkpoints"]
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
