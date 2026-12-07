#!/usr/bin/env python3
"""C7AN: complex-annotation ablation on the C7AH simulator with latent GRU.

Compares no annotation, correctly aligned complex annotation, and the same
annotation bundles shuffled across variants within each seed-population run.
Architectures are the per-variant GRU and C7AM latent cross-variant GRU.
Only public simulator forecasts and annotation files are read.
"""
import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

import stage42c7ah_gru_benchmark as base
from stage42c7am_simulator_latent_gru import LatentCrossVariantGRU


CONDITIONS = ("no_annotation", "complex_annotation", "shuffled_complex_annotation")
ARCHITECTURES = ("per_variant_gru", "cross_variant_latent_attention_gru")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def split_terms(value):
    if not value:
        return []
    return [x.strip() for x in re.split(r"[;&|]", str(value)) if x.strip()]


def complex_tokens(row):
    """Typed annotations only; never include forecast outcomes or truth fields."""
    out = []
    for field, prefix in (("mutation_class", "mutation"),
                          ("consequence_terms", "consequence"),
                          ("feature_types_overlapping", "feature")):
        out.extend(f"{prefix}={x}" for x in split_terms(row.get(field, "")))
    for field, prefix in (("gene_ids", "gene"), ("locus_tags", "locus"),
                          ("gene_products", "product")):
        for term in split_terms(row.get(field, "")):
            term = re.sub(r"\s+", " ", term).strip()[:160]
            if term and term not in {".", "-", "unknown"}:
                out.append(f"{prefix}={term}")
    for field, prefix in (("n_overlapping_CDS", "n_cds"),
                          ("n_overlapping_RNA_features", "n_rna"),
                          ("n_overlapping_regulatory_features", "n_regulatory"),
                          ("within_upstream_window", "upstream")):
        value = row.get(field, "")
        if value != "":
            out.append(f"{prefix}={value}")
    raw = row.get("external_function_annotations_json", "")
    if raw:
        try:
            records = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            records = []
        keys = ("COG_category", "Preferred_name", "GOs", "EC", "KEGG_ko",
                "KEGG_Pathway", "KEGG_Module", "BRITE", "PFAMs")
        for record in records if isinstance(records, list) else []:
            fields = record.get("external_annotation_fields", {})
            if isinstance(fields, dict):
                for key in keys:
                    out.extend(f"eggnog_{key}={x[:160]}"
                               for x in split_terms(fields.get(key, "")))
    return list(dict.fromkeys(out))[:48] or ["complex_annotation=<MISSING>"]


def annotation_path(root, scenario, seed, population):
    return Path(root) / (
        f"{scenario}__seed_{seed}__{population}__"
        "variant_annotations_complex_annotations.csv"
    )


def attach_annotation_tokens(examples, public_root, annotation_root, condition, shuffle_seed):
    """Align by variant ID; shuffled arm permutes bundles within each run."""
    cache = {}
    for ex in examples:
        run_key = (ex["scenario"], ex["seed"], ex["population"])
        if run_key not in cache:
            popdir = Path(public_root) / ex["scenario"] / f"seed_{ex['seed']}" / ex["population"]
            forecast_path = popdir / "forecast_rows.csv"
            forecasts = read_csv(forecast_path)
            by_fold = defaultdict(list)
            for row in forecasts:
                by_fold[row["fold_id"]].append(row)
            ann_path = annotation_path(annotation_root, *run_key)
            if not ann_path.is_file():
                raise FileNotFoundError(f"Missing annotation file: {ann_path}")
            ann_rows = read_csv(ann_path)
            actual = {r["variant_id"]: complex_tokens(r) for r in ann_rows}
            if condition == "shuffled_complex_annotation":
                ids = sorted(actual)
                source = ids.copy()
                key_seed = shuffle_seed + sum((i + 1) * ord(c) for i, c in enumerate("|".join(map(str, run_key))))
                random.Random(key_seed).shuffle(source)
                # target variant receives another variant's annotation bundle.
                actual = {target: actual[src] for target, src in zip(ids, source)}
            cache[run_key] = (by_fold, actual)
        by_fold, ann = cache[run_key]
        if ex["fold_id"] not in by_fold:
            raise KeyError(f"Forecast fold missing: {run_key}, {ex['fold_id']}")
        rows = sorted(by_fold[ex["fold_id"]], key=lambda r: int(r["position_1based"]))
        if len(rows) != ex["n_variants"]:
            raise ValueError(f"Forecast row count mismatch: {run_key}, {ex['fold_id']}")
        if condition == "no_annotation":
            ex["annotation_tokens"] = [[] for _ in rows]
        else:
            missing = [r["variant_id"] for r in rows if r["variant_id"] not in ann]
            if missing:
                raise KeyError(f"{len(missing)} variants lack annotations; examples={missing[:5]}")
            ex["annotation_tokens"] = [ann[r["variant_id"]] for r in rows]


def build_vocab(examples):
    tokens = sorted({token for ex in examples for group in ex["annotation_tokens"] for token in group})
    return {"<UNK>": 1, **{token: i + 2 for i, token in enumerate(tokens)}}


def map_tokens(examples, vocab):
    for ex in examples:
        ex["annotation_ids"] = [np.asarray([vocab.get(t, 1) for t in group], dtype=np.int64)
                                for group in ex["annotation_tokens"]]


def collate_annotated(examples, device):
    b = base.collate(examples, device)
    kmax = max(1, max((len(g) for ex in examples for g in ex["annotation_ids"]), default=0))
    ids = np.zeros((len(examples), b["q"].shape[2], kmax), dtype=np.int64)
    for i, ex in enumerate(examples):
        for j, group in enumerate(ex["annotation_ids"]):
            ids[i, j, :len(group)] = group
    b["annotation_ids"] = torch.as_tensor(ids, dtype=torch.long, device=device)
    return b


def mean_annotation_embedding(embedding, ids):
    value = embedding(ids)
    mask = (ids != 0).unsqueeze(-1)
    return (value * mask).sum(dim=2) / mask.sum(dim=2).clamp_min(1)


class AnnotatedPerVariantGRU(nn.Module):
    def __init__(self, static_dim, vocab_size, hidden=32, annotation_dim=12):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, annotation_dim, padding_idx=0)
        self.gru = nn.GRU(1 + 2 + static_dim + annotation_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, b):
        q, times, static = b["q"], b["times"], b["static"]
        n, t, v = q.shape
        time = times[:, :, None, :].expand(-1, -1, v, -1)
        st = static[:, None, :, :].expand(-1, t, -1, -1)
        ann = mean_annotation_embedding(self.embedding, b["annotation_ids"])
        ann = ann[:, None, :, :].expand(-1, t, -1, -1)
        x = torch.cat([q[..., None], time, st, ann], dim=-1).permute(0, 2, 1, 3).reshape(n * v, t, -1)
        lengths = b["lengths"][:, None].expand(-1, v).reshape(-1)
        _, h = self.gru(pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False))
        h = h[-1].reshape(n, v, -1)
        horizon = b["horizon"][:, None, None].expand(-1, v, 1)
        return self.head(torch.cat([h, horizon], dim=-1)).squeeze(-1)


class AnnotatedLatentCrossVariantGRU(nn.Module):
    def __init__(self, static_dim, vocab_size, hidden=32, heads=4, n_latents=32, annotation_dim=12):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, annotation_dim, padding_idx=0)
        self.input = nn.Linear(1 + 2 + static_dim + annotation_dim, hidden)
        self.latents = nn.Parameter(torch.randn(n_latents, hidden) * 0.02)
        self.read_sites = nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=0.1)
        self.send_context = nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=0.1)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.temporal = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, b):
        q, times, static = b["q"], b["times"], b["static"]
        n, t, v = q.shape
        time = times[:, :, None, :].expand(-1, -1, v, -1)
        st = static[:, None, :, :].expand(-1, t, -1, -1)
        ann = mean_annotation_embedding(self.embedding, b["annotation_ids"])
        ann = ann[:, None, :, :].expand(-1, t, -1, -1)
        x = self.input(torch.cat([q[..., None], time, st, ann], dim=-1)).reshape(n * t, v, -1)
        pad = (~b["variant_mask"])[:, None, :].expand(-1, t, -1).reshape(n * t, v)
        latent = self.latents[None, :, :].expand(n * t, -1, -1)
        context, _ = self.read_sites(latent, x, x, key_padding_mask=pad, need_weights=False)
        context = self.norm1(latent + context)
        message, _ = self.send_context(x, context, context, need_weights=False)
        x = self.norm2(x + message).reshape(n, t, v, -1)
        x = x.permute(0, 2, 1, 3).reshape(n * v, t, -1)
        lengths = b["lengths"][:, None].expand(-1, v).reshape(-1)
        _, h = self.temporal(pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False))
        h = h[-1].reshape(n, v, -1)
        horizon = b["horizon"][:, None, None].expand(-1, v, 1)
        return self.head(torch.cat([h, horizon], dim=-1)).squeeze(-1)


def fit_annotated(model, examples, device, epochs, batch_size, seed):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        model.train()
        for start in range(0, len(order), batch_size):
            chunk = [examples[i] for i in order[start:start + batch_size]]
            b = collate_annotated(chunk, device)
            opt.zero_grad(set_to_none=True)
            loss = base.binomial_loss(model(b), b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def predict_annotated(model, examples, device, batch_size):
    model.eval()
    preds = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        p = torch.sigmoid(model(collate_annotated(chunk, device))).cpu().numpy()
        preds.extend([p[i, :ex["n_variants"]] for i, ex in enumerate(chunk)])
    return preds


def make_model(architecture, static_dim, vocab_size, hidden, latents, annotation_dim):
    if architecture == "per_variant_gru":
        return AnnotatedPerVariantGRU(static_dim, vocab_size, hidden, annotation_dim)
    return AnnotatedLatentCrossVariantGRU(static_dim, vocab_size, hidden, 4, latents, annotation_dim)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--annotation-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--train-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--calibration-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--test-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--scenarios", nargs="+", default=["neutral", "context_mutation", "tag_selection", "epistasis"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--latents", type=int, default=32)
    ap.add_argument("--annotation-dim", type=int, default=12)
    ap.add_argument("--bootstrap-replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261206)
    a = ap.parse_args()
    splits = [set(a.train_seeds), set(a.calibration_seeds), set(a.test_seeds)]
    if any(splits[i] & splits[j] for i in range(3) for j in range(i + 1, 3)):
        ap.error("train, calibration, and test seeds must be disjoint")
    if any(not s for s in splits):
        ap.error("each seed split must be nonempty")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    heldout, selections, counts, vocab_sizes = [], [], {}, {}

    for si, scenario in enumerate(a.scenarios):
        data = {}
        for split_name, seeds in (("train", a.train_seeds), ("calibration", a.calibration_seeds), ("test", a.test_seeds)):
            data[split_name], *_ = base.load_examples(a.input_dir, scenario, seeds)
        tr, ca, te = (data[k] for k in ("train", "calibration", "test"))
        counts[scenario] = {"train_folds": len(tr), "calibration_folds": len(ca), "test_folds": len(te),
                            "train_candidate_rows": sum(x["n_variants"] for x in tr),
                            "calibration_candidate_rows": sum(x["n_variants"] for x in ca),
                            "test_candidate_rows": sum(x["n_variants"] for x in te)}
        for ci, condition in enumerate(CONDITIONS):
            for group in (tr, ca, te):
                attach_annotation_tokens(group, a.input_dir, a.annotation_dir, condition, a.seed + si * 1009)
            vocab = build_vocab(tr) if condition != "no_annotation" else {"<UNK>": 1}
            for group in (tr, ca, te):
                map_tokens(group, vocab)
            vocab_sizes[f"{scenario}__{condition}"] = len(vocab)

            for ai, architecture in enumerate(ARCHITECTURES):
                run_seed = a.seed + si * 1000 + ci * 100 + ai
                torch.manual_seed(run_seed)
                np.random.seed(run_seed)
                if condition == "no_annotation":
                    model = (base.PerVariantGRU(tr[0]["static"].shape[-1], a.hidden)
                             if architecture == "per_variant_gru"
                             else LatentCrossVariantGRU(tr[0]["static"].shape[-1], a.hidden, 4, a.latents))
                    model = base.fit(model, tr, device, a.epochs, a.batch_size, run_seed)
                    predict_fn = lambda xs: base.predict(model, xs, device, a.batch_size)
                else:
                    model = make_model(architecture, tr[0]["static"].shape[-1], len(vocab) + 1,
                                       a.hidden, a.latents, a.annotation_dim)
                    model = fit_annotated(model, tr, device, a.epochs, a.batch_size, run_seed)
                    predict_fn = lambda xs: predict_annotated(model, xs, device, a.batch_size)

                cal_pred = predict_fn(ca)
                name = f"{architecture}__{condition}"
                best_blend, best_loss = None, float("inf")
                for blend in base.BLENDS:
                    scores = [base.example_scores(ex, p, blend, name) for ex, p in zip(ca, cal_pred)]
                    losses = list(base.macro_by_seed(scores, "target_clone_log_loss").values())
                    loss = float(np.mean(losses))
                    if loss < best_loss:
                        best_blend, best_loss = blend, loss
                test_pred = predict_fn(te)
                heldout.extend(base.example_scores(ex, p, best_blend, name) for ex, p in zip(te, test_pred))
                selections.append({"scenario": scenario, "architecture": architecture,
                    "annotation_input": condition, "selected_persistence_blend": best_blend,
                    "calibration_seed_macro_log_loss": best_loss, "vocabulary_size": len(vocab),
                    "n_train_folds": len(tr), "n_calibration_folds": len(ca), "n_test_folds": len(te)})
                torch.save(model.state_dict(), out / f"{scenario}_{architecture}_{condition}.pt")
                print(f"{scenario} {architecture} {condition}: blend={best_blend:.2f} cal_logloss={best_loss:.5f}", flush=True)

        for ex in te:
            heldout.append(base.example_scores(ex, ex["cutoff_q"], 0.0, "persistence"))

    base.write_csv(out / "heldout_fold_metrics.csv", heldout)
    base.write_csv(out / "model_selections.csv", selections)
    summaries, deltas = [], []
    names = [f"{arch}__{cond}" for arch in ARCHITECTURES for cond in CONDITIONS] + ["persistence"]
    for scenario in a.scenarios:
        for name in names:
            rows = [r for r in heldout if r["scenario"] == scenario and r["model"] == name]
            for metric in base.METRICS:
                by_seed = base.macro_by_seed(rows, metric)
                vals = list(by_seed.values())
                summaries.append({"scenario": scenario, "model": name, "metric": metric,
                    "mean_test_seed_macro": float(np.mean(vals)),
                    "test_seed_bootstrap_95pct_ci": json.dumps(base.bootstrap_ci(vals, a.seed + len(summaries), a.bootstrap_replicates)),
                    "n_test_seeds": len(vals)})
        for arch in ARCHITECTURES:
            grouped = {cond: {metric: base.macro_by_seed(
                [r for r in heldout if r["scenario"] == scenario and r["model"] == f"{arch}__{cond}"], metric)
                for metric in base.METRICS} for cond in CONDITIONS}
            for metric in base.METRICS:
                for left, right in (("complex_annotation", "no_annotation"),
                                    ("shuffled_complex_annotation", "no_annotation"),
                                    ("complex_annotation", "shuffled_complex_annotation")):
                    lm, rm = grouped[left][metric], grouped[right][metric]
                    common = sorted(set(lm) & set(rm))
                    diff = [lm[s] - rm[s] for s in common]
                    deltas.append({"scenario": scenario, "architecture": arch,
                        "comparison": f"{left}_minus_{right}", "metric": metric,
                        "mean_paired_test_seed_delta": float(np.mean(diff)),
                        "test_seed_bootstrap_95pct_ci": json.dumps(base.bootstrap_ci(diff, a.seed + len(deltas), a.bootstrap_replicates)),
                        "n_test_seeds": len(diff), "negative_favors_left": True})
    base.write_csv(out / "summary_by_scenario.csv", summaries)
    base.write_csv(out / "paired_annotation_deltas_by_scenario.csv", deltas)
    report = {
        "status": "EXPLORATORY_C7AN_SIMULATOR_COMPLEX_ANNOTATION_ABLATION",
        "conditions": list(CONDITIONS), "architectures": list(ARCHITECTURES),
        "train_seeds": a.train_seeds, "calibration_seeds": a.calibration_seeds, "test_seeds": a.test_seeds,
        "scenarios": a.scenarios,
        "validation": "Same seed-held-out train/calibration/test splits for every arm; calibrate persistence blend on calibration seeds only.",
        "annotation_representation": "Typed categorical tokens embedded and mean-pooled per variant; true/shuffled annotations are fixed static features.",
        "shuffling": "Permute complete annotation bundles across variants within each scenario-seed-population run, using a fixed seed; preserves bundle frequencies while breaking variant-to-annotation alignment.",
        "vocabulary": "Built from training-seed annotation tokens only; unseen calibration/test tokens map to UNK.",
        "complex_annotation_fields": ["mutation class", "consequence", "overlapping features", "gene/locus/product", "upstream/CDS context", "eggNOG functional terms"],
        "device": device, "epochs": a.epochs, "hidden_dim": a.hidden, "latent_count": a.latents,
        "data_counts": counts, "vocabulary_sizes": vocab_sizes,
        "limitations": [
            "Database annotations describe simulated mutations' reference-genome context; they are not simulated fitness effects.",
            "The simulator's selection mechanisms are not defined by these annotations, so this is an information-transfer ablation rather than a positive-control causal test.",
            "Six held-out seeds are the independent test units; uncertainty remains substantial.",
            "No restricted simulator truth is read by this model-training script.",
        ],
        "outputs": ["heldout_fold_metrics.csv", "model_selections.csv", "summary_by_scenario.csv",
                    "paired_annotation_deltas_by_scenario.csv", "model checkpoints"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
