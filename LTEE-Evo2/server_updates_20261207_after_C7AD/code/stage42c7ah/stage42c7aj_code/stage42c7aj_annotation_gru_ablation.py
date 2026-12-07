#!/usr/bin/env python3
"""C7AH simulator: compare no tags, coarse simulator tags, and C7AI annotations.

Uses the existing C7AH seed split, per-variant GRU and cross-variant-attention
GRU. The complex arm encodes consequence, feature, gene/product and eggNOG
annotation tokens as a mean of learned categorical embeddings. Vocabularies are
built from training seeds only. Simulator restricted truth is never read.
"""
import argparse
import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

import stage42c7ah_gru_benchmark as base


CONDITIONS = ("no_annotation", "basic_tag", "complex_annotation")
ARCHS = ("per_variant_gru", "cross_variant_attention_gru")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def split_terms(value):
    if not value:
        return []
    return [x.strip() for x in re.split(r"[;&|]", value) if x.strip()]


def complex_tokens(row):
    """Return typed, bounded-vocabulary features, never outcome-derived fields."""
    out = []
    for field, prefix in (("mutation_class", "mutation"),
                          ("consequence_terms", "consequence"),
                          ("feature_types_overlapping", "feature")):
        for term in split_terms(row.get(field, "")):
            out.append(f"{prefix}={term}")
    for field, prefix in (("gene_ids", "gene"), ("locus_tags", "locus"),
                          ("gene_products", "product")):
        for term in split_terms(row.get(field, "")):
            # Avoid empty/placeholder values and cap unusually long free text.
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
    # Functional-map fields are preserved as JSON in the C7AI annotation file.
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
            if not isinstance(fields, dict):
                continue
            for key in keys:
                for term in split_terms(str(fields.get(key, ""))):
                    out.append(f"eggnog_{key}={term[:160]}")
    # De-duplicate and cap token count per mutation so long annotations do not
    # dominate the mean representation.
    return list(dict.fromkeys(out))[:48]


def annotation_file(root, scenario, seed, population):
    # C7AI writes flattened filenames: scenario__seed_1000__P00__...csv
    p = Path(root) / f"{scenario}__seed_{seed}__{population}__variant_annotations_complex_annotations.csv"
    if not p.is_file():
        raise FileNotFoundError(f"Missing complex annotation file: {p}")
    return p


def attach_tokens(examples, public_root, annotation_root, condition):
    """Align annotation by population/fold/variant ID; verify against base row order."""
    cache = {}
    for ex in examples:
        key = (ex["scenario"], ex["seed"], ex["population"])
        if key not in cache:
            popdir = Path(public_root) / ex["scenario"] / f"seed_{ex['seed']}" / ex["population"]
            forecasts = read_csv(popdir / "forecast_rows.csv")
            by_fold = defaultdict(list)
            for r in forecasts:
                by_fold[r["fold_id"]].append(r)
            ann_path = annotation_file(annotation_root, *key)
            ann = {r["variant_id"]: r for r in read_csv(ann_path)}
            cache[key] = (by_fold, ann)
        by_fold, ann = cache[key]
        rows = sorted(by_fold[ex["fold_id"]], key=lambda r: int(r["position_1based"]))
        if len(rows) != ex["n_variants"]:
            raise ValueError(f"Forecast row count mismatch: {key} {ex['fold_id']}")
        tokens_by_variant = []
        for row in rows:
            if condition == "basic_tag":
                toks = ["functional_tag=" + (row.get("functional_tag") or "<MISSING>")]
            elif condition == "complex_annotation":
                item = ann.get(row["variant_id"])
                if item is None:
                    raise ValueError(f"Variant {row['variant_id']} missing from {annotation_file(annotation_root, *key)}")
                toks = complex_tokens(item)
                if not toks:
                    toks = ["complex_annotation=<MISSING>"]
            else:
                toks = []
            tokens_by_variant.append(toks)
        ex["annotation_tokens"] = tokens_by_variant


def build_vocab(examples):
    toks = sorted({t for ex in examples for group in ex["annotation_tokens"] for t in group})
    # 0 = padding, 1 = unseen in training. All test-only categories map to UNK.
    return {"<UNK>": 1, **{token: i + 2 for i, token in enumerate(toks)}}


def map_tokens(examples, vocab):
    for ex in examples:
        ex["annotation_ids"] = [np.asarray([vocab.get(t, 1) for t in group], dtype=np.int64)
                                 for group in ex["annotation_tokens"]]


def collate_annotated(examples, device):
    b = base.collate(examples, device)
    kmax = max(1, max((len(group) for ex in examples for group in ex["annotation_ids"]), default=0))
    ids = np.zeros((len(examples), b["q"].shape[2], kmax), dtype=np.int64)
    for i, ex in enumerate(examples):
        for j, group in enumerate(ex["annotation_ids"]):
            ids[i, j, :len(group)] = group
    b["annotation_ids"] = torch.as_tensor(ids, dtype=torch.long, device=device)
    return b


class AnnotatedPerVariantGRU(nn.Module):
    def __init__(self, static_dim, vocab_size, hidden=32, embed_dim=12):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(1 + 2 + static_dim + embed_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, b):
        q, times, static = b["q"], b["times"], b["static"]
        n, t, v = q.shape
        time = times[:, :, None, :].expand(-1, -1, v, -1)
        st = static[:, None, :, :].expand(-1, t, -1, -1)
        emb = self.embedding(b["annotation_ids"])
        mask = (b["annotation_ids"] != 0).unsqueeze(-1)
        ann = (emb * mask).sum(dim=2) / mask.sum(dim=2).clamp_min(1)
        ann = ann[:, None, :, :].expand(-1, t, -1, -1)
        x = torch.cat([q[..., None], time, st, ann], dim=-1).permute(0, 2, 1, 3).reshape(n*v, t, -1)
        lens = b["lengths"][:, None].expand(-1, v).reshape(-1)
        _, h = self.gru(pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False))
        h = h[-1].reshape(n, v, -1)
        horizon = b["horizon"][:, None, None].expand(-1, v, 1)
        return self.head(torch.cat([h, horizon], dim=-1)).squeeze(-1)


class AnnotatedCrossVariantAttentionGRU(nn.Module):
    def __init__(self, static_dim, vocab_size, hidden=32, heads=4, embed_dim=12):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.input = nn.Linear(1 + 2 + static_dim + embed_dim, hidden)
        layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=heads,
                    dim_feedforward=2*hidden, dropout=0.1, batch_first=True, norm_first=True)
        self.cross_variant = nn.TransformerEncoder(layer, num_layers=1)
        self.temporal = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, b):
        q, times, static = b["q"], b["times"], b["static"]
        n, t, v = q.shape
        time = times[:, :, None, :].expand(-1, -1, v, -1)
        st = static[:, None, :, :].expand(-1, t, -1, -1)
        emb = self.embedding(b["annotation_ids"])
        mask = (b["annotation_ids"] != 0).unsqueeze(-1)
        ann = (emb * mask).sum(dim=2) / mask.sum(dim=2).clamp_min(1)
        ann = ann[:, None, :, :].expand(-1, t, -1, -1)
        x = self.input(torch.cat([q[..., None], time, st, ann], dim=-1)).reshape(n*t, v, -1)
        pad = (~b["variant_mask"])[:, None, :].expand(-1, t, -1).reshape(n*t, v)
        x = self.cross_variant(x, src_key_padding_mask=pad).reshape(n, t, v, -1)
        x = x.permute(0, 2, 1, 3).reshape(n*v, t, -1)
        lens = b["lengths"][:, None].expand(-1, v).reshape(-1)
        _, h = self.temporal(pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False))
        h = h[-1].reshape(n, v, -1)
        horizon = b["horizon"][:, None, None].expand(-1, v, 1)
        return self.head(torch.cat([h, horizon], dim=-1)).squeeze(-1)


def fit(model, examples, device, epochs, batch_size, seed, annotated):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(examples))); rng.shuffle(order)
        model.train()
        for start in range(0, len(order), batch_size):
            chunk = [examples[i] for i in order[start:start+batch_size]]
            b = collate_annotated(chunk, device) if annotated else base.collate(chunk, device)
            opt.zero_grad(set_to_none=True)
            loss = base.binomial_loss(model(b), b)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model


@torch.no_grad()
def predict(model, examples, device, batch_size, annotated):
    model.eval(); preds = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start+batch_size]
        b = collate_annotated(chunk, device) if annotated else base.collate(chunk, device)
        p = torch.sigmoid(model(b)).cpu().numpy()
        preds.extend([p[i, :ex["n_variants"]] for i, ex in enumerate(chunk)])
    return preds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True, help="C7AH public directory")
    ap.add_argument("--annotation-dir", required=True, help="C7AI complex_annotations_eggnog output directory")
    ap.add_argument("--output", required=True)
    ap.add_argument("--train-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--calibration-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--test-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--scenarios", nargs="+", default=["neutral", "context_mutation", "tag_selection", "epistasis"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--annotation-dim", type=int, default=12)
    ap.add_argument("--bootstrap-replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261203)
    a = ap.parse_args()
    splits = [set(a.train_seeds), set(a.calibration_seeds), set(a.test_seeds)]
    if any(splits[i] & splits[j] for i in range(3) for j in range(i+1, 3)):
        ap.error("train, calibration, and test seeds must be disjoint")
    if any(not x for x in splits): ap.error("each seed split must be nonempty")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    all_scores, selections, counts, vocab_sizes = [], [], {}, {}
    for si, scenario in enumerate(a.scenarios):
        splits_data = {}
        for split_name, seeds in (("train", a.train_seeds), ("calibration", a.calibration_seeds), ("test", a.test_seeds)):
            ex, *_ = base.load_examples(a.input_dir, scenario, seeds)
            splits_data[split_name] = ex
        tr, ca, te = (splits_data[x] for x in ("train", "calibration", "test"))
        counts[scenario] = {"train_folds":len(tr),"calibration_folds":len(ca),"test_folds":len(te),
            "train_candidate_rows":sum(x["n_variants"] for x in tr),
            "calibration_candidate_rows":sum(x["n_variants"] for x in ca),
            "test_candidate_rows":sum(x["n_variants"] for x in te)}
        for ci, condition in enumerate(CONDITIONS):
            for group in (tr, ca, te): attach_tokens(group, a.input_dir, a.annotation_dir, condition)
            vocab = build_vocab(tr) if condition != "no_annotation" else {}
            if condition != "no_annotation":
                for group in (tr, ca, te): map_tokens(group, vocab)
            vocab_sizes[f"{scenario}__{condition}"] = len(vocab)
            for ai, arch in enumerate(ARCHS):
                run_seed = a.seed + si*1000 + ai*100 + ci
                torch.manual_seed(run_seed); np.random.seed(run_seed)
                annotated = condition != "no_annotation"
                if not annotated:
                    model = base.PerVariantGRU(tr[0]["static"].shape[-1], a.hidden) if arch == ARCHS[0] else base.CrossVariantAttentionGRU(tr[0]["static"].shape[-1], a.hidden)
                elif arch == ARCHS[0]:
                    model = AnnotatedPerVariantGRU(tr[0]["static"].shape[-1], len(vocab)+2, a.hidden, a.annotation_dim)
                else:
                    model = AnnotatedCrossVariantAttentionGRU(tr[0]["static"].shape[-1], len(vocab)+2, a.hidden, 4, a.annotation_dim)
                model = fit(model, tr, device, a.epochs, a.batch_size, run_seed, annotated)
                cp = predict(model, ca, device, a.batch_size, annotated)
                best_blend, best_loss = None, float("inf")
                for blend in base.BLENDS:
                    scores = [base.example_scores(ex, p, blend, f"{arch}__{condition}") for ex,p in zip(ca,cp)]
                    values = list(base.macro_by_seed(scores, "target_clone_log_loss").values())
                    loss = float(np.mean(values))
                    if loss < best_loss: best_blend, best_loss = blend, loss
                tp = predict(model, te, device, a.batch_size, annotated)
                all_scores.extend(base.example_scores(ex,p,best_blend,f"{arch}__{condition}") for ex,p in zip(te,tp))
                selections.append({"scenario":scenario,"architecture":arch,"annotation_input":condition,
                    "selected_gru_blend":best_blend,"calibration_macro_log_loss":best_loss,
                    "n_train_folds":len(tr),"n_calibration_folds":len(ca),"n_test_folds":len(te),"vocabulary_size":len(vocab)})
                torch.save(model.state_dict(),out/f"{scenario}_{arch}_{condition}.pt")
                print(f"{scenario} {arch} {condition}: GRU blend={best_blend:.2f}, cal log loss={best_loss:.5f}",flush=True)
        for ex in te:
            all_scores.append(base.example_scores(ex,ex["cutoff_q"],0.0,"persistence"))
    base.write_csv(out/"heldout_fold_metrics.csv",all_scores)
    base.write_csv(out/"model_selections.csv",selections)
    summary, deltas = [], []
    names = [f"{arch}__{condition}" for arch in ARCHS for condition in CONDITIONS] + ["persistence"]
    for scenario in a.scenarios:
        for name in names:
            rows=[r for r in all_scores if r["scenario"]==scenario and r["model"]==name]
            for metric in base.METRICS:
                byseed=base.macro_by_seed(rows,metric); vals=list(byseed.values())
                summary.append({"scenario":scenario,"model":name,"metric":metric,
                    "mean_test_seed_macro":float(np.mean(vals)),"test_seed_bootstrap_95pct_ci":json.dumps(base.bootstrap_ci(vals,a.seed+len(summary),a.bootstrap_replicates)),"n_test_seeds":len(vals)})
        for arch in ARCHS:
            for metric in base.METRICS:
                group={c:base.macro_by_seed([r for r in all_scores if r["scenario"]==scenario and r["model"]==f"{arch}__{c}"],metric) for c in CONDITIONS}
                for left,right in (("complex_annotation","no_annotation"),("complex_annotation","basic_tag"),("basic_tag","no_annotation")):
                    common=sorted(set(group[left])&set(group[right])); ds=[group[left][s]-group[right][s] for s in common]
                    deltas.append({"scenario":scenario,"architecture":arch,"comparison":f"{left}_minus_{right}","metric":metric,
                        "mean_paired_test_seed_delta":float(np.mean(ds)),"test_seed_bootstrap_95pct_ci":json.dumps(base.bootstrap_ci(ds,a.seed+len(deltas),a.bootstrap_replicates)),"n_test_seeds":len(ds),"negative_favors_left":True})
    base.write_csv(out/"summary_by_scenario.csv",summary); base.write_csv(out/"paired_annotation_deltas_by_scenario.csv",deltas)
    report={"status":"EXPLORATORY_C7AJ_COMPLEX_ANNOTATION_GRU_ABLATION",
        "conditions":list(CONDITIONS),"architectures":list(ARCHS),"train_seeds":a.train_seeds,
        "calibration_seeds":a.calibration_seeds,"test_seeds":a.test_seeds,"scenarios":a.scenarios,
        "validation":"Seed-grouped train/calibration/test; same folds/rows across annotation conditions; calibration selects only persistence blend.",
        "complex_inputs":"mutation class; consequence; overlapping features; gene/locus/product; upstream/CDS context; eggNOG function/pathway terms when present.",
        "token_vocabularies":"Built from training-seed annotations only; unseen test tokens map to UNK.",
        "loss":"Binomial negative log likelihood from target_count and target_sample_size.","device":device,"data_counts":counts,"vocabulary_sizes":vocab_sizes,
        "limitations":["Annotations are reference/database descriptors, not measured fitness effects.","Same seed split should be retained for direct comparison with earlier C7AH benchmark.","Test seeds are the independent units; few test seeds produce uncertain estimates.","Historical confirmation seeds are development data if previously inspected."],
        "outputs":["heldout_fold_metrics.csv","model_selections.csv","summary_by_scenario.csv","paired_annotation_deltas_by_scenario.csv","model checkpoints"]}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
