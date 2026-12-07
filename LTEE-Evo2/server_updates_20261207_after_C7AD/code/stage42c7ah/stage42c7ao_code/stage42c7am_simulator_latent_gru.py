#!/usr/bin/env python3
"""C7AH simulator test of the scalable latent cross-variant temporal GRU.

Compares persistence, the existing per-variant GRU, and a latent-bottleneck
cross-variant attention GRU on the same seed-held-out folds. Requires the
existing stage42c7ah_gru_benchmark.py module in the same directory.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import stage42c7ah_gru_benchmark as base


class LatentCrossVariantGRU(torch.nn.Module):
    """Cross-variant communication through learned latent tokens at each time."""
    def __init__(self, static_dim, hidden=32, heads=4, n_latents=32):
        super().__init__()
        self.input = torch.nn.Linear(1 + 2 + static_dim, hidden)
        self.latents = torch.nn.Parameter(torch.randn(n_latents, hidden) * 0.02)
        self.read_sites = torch.nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=0.1)
        self.send_context = torch.nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=0.1)
        self.norm1 = torch.nn.LayerNorm(hidden)
        self.norm2 = torch.nn.LayerNorm(hidden)
        self.temporal = torch.nn.GRU(hidden, hidden, batch_first=True)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden + 1, hidden), torch.nn.ReLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden, 1),
        )

    def forward(self, b):
        q, times, static = b["q"], b["times"], b["static"]
        n, t, v = q.shape
        time = times[:, :, None, :].expand(-1, -1, v, -1)
        st = static[:, None, :, :].expand(-1, t, -1, -1)
        x = self.input(torch.cat([q[..., None], time, st], dim=-1)).reshape(n * t, v, -1)
        pad = (~b["variant_mask"])[:, None, :].expand(-1, t, -1).reshape(n * t, v)
        latent = self.latents[None, :, :].expand(n * t, -1, -1)
        context, _ = self.read_sites(latent, x, x, key_padding_mask=pad, need_weights=False)
        context = self.norm1(latent + context)
        message, _ = self.send_context(x, context, context, need_weights=False)
        x = self.norm2(x + message).reshape(n, t, v, -1)
        x = x.permute(0, 2, 1, 3).reshape(n * v, t, -1)
        lengths = b["lengths"][:, None].expand(-1, v).reshape(-1)
        from torch.nn.utils.rnn import pack_padded_sequence
        _, h = self.temporal(pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False))
        h = h[-1].reshape(n, v, -1)
        horizon = b["horizon"][:, None, None].expand(-1, v, 1)
        return self.head(torch.cat([h, horizon], dim=-1)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--train-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--calibration-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--test-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--scenarios", nargs="+", default=["neutral", "context_mutation", "tag_selection", "epistasis"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--latents", type=int, default=32)
    ap.add_argument("--bootstrap-replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261206)
    a = ap.parse_args()

    parts = [set(a.train_seeds), set(a.calibration_seeds), set(a.test_seeds)]
    if any(parts[i] & parts[j] for i in range(3) for j in range(i + 1, 3)):
        ap.error("train, calibration, and test seeds must be disjoint")
    if any(not x for x in parts):
        ap.error("each seed split must be nonempty")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    heldout, selections, counts = [], [], {}
    model_names = ("per_variant_gru", "cross_variant_latent_attention_gru")

    for si, scenario in enumerate(a.scenarios):
        train, _, _, _ = base.load_examples(a.input_dir, scenario, a.train_seeds)
        cal, _, _, _ = base.load_examples(a.input_dir, scenario, a.calibration_seeds)
        test, _, _, _ = base.load_examples(a.input_dir, scenario, a.test_seeds)
        static_dim = train[0]["static"].shape[-1]
        counts[scenario] = {
            "train_folds": len(train), "calibration_folds": len(cal), "test_folds": len(test),
            "train_candidate_rows": sum(x["n_variants"] for x in train),
            "calibration_candidate_rows": sum(x["n_variants"] for x in cal),
            "test_candidate_rows": sum(x["n_variants"] for x in test),
        }
        for mi, name in enumerate(model_names):
            model_seed = a.seed + si * 101 + mi
            torch.manual_seed(model_seed)
            if name == "per_variant_gru":
                model = base.PerVariantGRU(static_dim, a.hidden)
            else:
                model = LatentCrossVariantGRU(static_dim, a.hidden, 4, a.latents)
            model = base.fit(model, train, device, a.epochs, a.batch_size, model_seed)
            cal_preds = base.predict(model, cal, device, a.batch_size)
            best_blend, best_loss = None, float("inf")
            for blend in base.BLENDS:
                scores = [base.example_scores(ex, p, blend, name) for ex, p in zip(cal, cal_preds)]
                by_seed = base.macro_by_seed(scores, "target_clone_log_loss")
                loss = float(np.mean(list(by_seed.values())))
                if loss < best_loss:
                    best_blend, best_loss = blend, loss
            test_preds = base.predict(model, test, device, a.batch_size)
            heldout.extend(base.example_scores(ex, pred, best_blend, name)
                           for ex, pred in zip(test, test_preds))
            selections.append({
                "scenario": scenario, "model": name,
                "selected_persistence_blend": best_blend,
                "calibration_seed_macro_log_loss": best_loss,
                "n_train_folds": len(train), "n_calibration_folds": len(cal), "n_test_folds": len(test),
            })
            torch.save(model.state_dict(), out / f"{scenario}_{name}.pt")
            print(f"{scenario} {name}: blend={best_blend:.2f} cal_logloss={best_loss:.5f}", flush=True)
        for ex in test:
            heldout.append(base.example_scores(ex, ex["cutoff_q"], 0.0, "persistence"))

    base.write_csv(out / "heldout_fold_metrics.csv", heldout)
    base.write_csv(out / "model_selections.csv", selections)
    summary, deltas = [], []
    all_models = ("persistence",) + model_names
    for scenario in a.scenarios:
        by_model_metric = {}
        for model in all_models:
            rows = [r for r in heldout if r["scenario"] == scenario and r["model"] == model]
            for metric in base.METRICS:
                by_seed = base.macro_by_seed(rows, metric)
                vals = list(by_seed.values())
                by_model_metric[(model, metric)] = by_seed
                summary.append({"scenario": scenario, "model": model, "metric": metric,
                    "mean_test_seed_macro": float(np.mean(vals)),
                    "test_seed_bootstrap_95pct_ci": json.dumps(base.bootstrap_ci(vals, a.seed + len(summary), a.bootstrap_replicates)),
                    "n_test_seeds": len(vals)})
        for metric in base.METRICS:
            for left, right in ((model_names[1], model_names[0]),
                                (model_names[0], "persistence"),
                                (model_names[1], "persistence")):
                lm, rm = by_model_metric[(left, metric)], by_model_metric[(right, metric)]
                common = sorted(set(lm) & set(rm))
                diff = [lm[s] - rm[s] for s in common]
                deltas.append({"scenario": scenario, "comparison": f"{left}_minus_{right}", "metric": metric,
                    "mean_paired_test_seed_delta": float(np.mean(diff)),
                    "test_seed_bootstrap_95pct_ci": json.dumps(base.bootstrap_ci(diff, a.seed + len(deltas), a.bootstrap_replicates)),
                    "n_test_seeds": len(diff), "negative_favors_left": True})
    base.write_csv(out / "summary_by_scenario.csv", summary)
    base.write_csv(out / "paired_deltas_by_scenario.csv", deltas)
    report = {
        "status": "EXPLORATORY_C7AM_SIMULATOR_LATENT_CROSS_VARIANT_GRU",
        "models": {
            "persistence": "Predict the cutoff sampled frequency.",
            "per_variant_gru": "Existing shared temporal GRU reads each variant's own history.",
            "cross_variant_latent_attention_gru": "At each historical snapshot, variants exchange information through 32 learned latent tokens, followed by a temporal GRU.",
        },
        "validation": "Seed-held-out train/calibration/test split; calibrate persistence blend by calibration-seed macro target-clone log loss.",
        "train_seeds": a.train_seeds, "calibration_seeds": a.calibration_seeds, "test_seeds": a.test_seeds,
        "scenarios": a.scenarios, "device": device, "epochs": a.epochs,
        "latent_count": a.latents, "hidden_dim": a.hidden, "data_counts": counts,
        "limitations": [
            "This tests predictive utility on C7AH's synthetic mechanisms, not direct biological validity.",
            "No restricted simulator fitness truth is loaded by this training script.",
            "The attention module is latent-bottleneck attention, not full all-pairs attention.",
            "The simulator's tag-selection and epistasis mechanisms are simplified and known by construction.",
        ],
        "outputs": ["heldout_fold_metrics.csv", "model_selections.csv", "summary_by_scenario.csv", "paired_deltas_by_scenario.csv", "model checkpoints"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
