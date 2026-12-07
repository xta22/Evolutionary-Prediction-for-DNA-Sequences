#!/usr/bin/env python3
"""LTEE LOPO ablation of complex variant annotations in temporal GRU models.

Compares no annotation, true complex annotation, and variant-shuffled annotation
for both the shared per-variant GRU and latent cross-variant attention GRU.
Requires stage42c7al_ltee_crosssite_gru.py in the same directory.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import stage42c7al_ltee_crosssite_gru as base


TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.:+-]*")
SPLITS = base.SPLITS
CONDITIONS = ("no_annotation", "true_annotation", "shuffled_annotation")
MODELS = ("per_variant_gru", "cross_variant_latent_attention_gru")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_values(value):
    return [x.strip() for x in re.split(r"[;|&,]", str(value or "")) if x.strip()]


def annotation_tokens(r):
    """Convert structured consequences and functional evidence to namespaced terms."""
    out = set()
    for x in split_values(r.get("mutation_class")):
        out.add("class=" + x.lower())
    for x in split_values(r.get("consequence_terms")):
        out.add("consequence=" + x.lower())
    for x in split_values(r.get("feature_types_overlapping")):
        out.add("feature=" + x.lower())
    for field in ("within_upstream_window", "n_overlapping_CDS", "n_overlapping_RNA_features",
                  "n_overlapping_regulatory_features"):
        value = str(r.get(field, "")).strip()
        if value:
            out.add(field.lower() + "=" + value)
    # Gene names and product words encode gene/function context without using
    # exact codon or amino-acid strings that can act as near-unique variant IDs.
    for x in split_values(r.get("gene_ids")):
        out.add("gene=" + x.lower())
    for product in split_values(r.get("gene_products")):
        for word in TOKEN_RE.findall(product.lower()):
            if len(word) > 1 and word not in {"protein", "putative", "family", "like"}:
                out.add("product=" + word)
    # eggNOG terms are provenance-preserving external annotations. Tokenize
    # each field separately so, for example, a GO term cannot collide with EC.
    for json_field in ("external_function_annotations_json", "function_evidence_json"):
        raw = str(r.get(json_field, "")).strip()
        if not raw:
            continue
        try:
            records = json.loads(raw)
        except json.JSONDecodeError:
            continue
        for record in records if isinstance(records, list) else []:
            fields = record.get("external_annotation_fields", {}) if isinstance(record, dict) else {}
            for key, value in fields.items():
                if not value or str(value).strip() in {"-", "NA", "None"}:
                    continue
                for term in split_values(value):
                    out.add(str(key).lower() + "=" + term.lower())
            evidence = str(record.get("evidence", "")) if isinstance(record, dict) else ""
            for term in TOKEN_RE.findall(evidence.lower()):
                if term not in {"annotation", "confidence"}:
                    out.add("evidence=" + term)
    return sorted(out) or ["annotation=missing"]


def hash_vector(tokens, dim):
    v = np.zeros(dim, dtype=np.float32)
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        number = int.from_bytes(digest, "little", signed=False)
        index = number % dim
        sign = 1.0 if ((number >> 32) & 1) else -1.0
        v[index] += sign
    norm = float(np.linalg.norm(v))
    if norm > 0:
        v /= norm
    return v


def load_annotation_vectors(path, dim):
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"Annotation table is empty: {path}")
    needed = {"variant_id", "mutation_class", "consequence_terms", "gene_ids", "gene_products"}
    missing = needed - set(rows[0])
    if missing:
        raise ValueError(f"Annotation CSV is missing columns: {sorted(missing)}")
    vectors, token_count = {}, {}
    for r in rows:
        vid = str(r["variant_id"]).strip()
        if not vid or vid in vectors:
            raise ValueError(f"Empty or duplicate annotation variant_id: {vid!r}")
        tokens = annotation_tokens(r)
        vectors[vid] = hash_vector(tokens, dim)
        token_count[vid] = len(tokens)
    return vectors, token_count, rows


def annotate_missing_variants(raw_history_rows, vectors, token_count, annotation_rows,
                              dim, annotator_path, reference_path, function_map_path):
    needed = {base.variant_id(r) for r in raw_history_rows}
    missing = sorted(needed - set(vectors))
    if not missing:
        return 0
    for path in (annotator_path, reference_path, function_map_path):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Cannot annotate {len(missing)} uncovered history variants; missing file: {path}")
    spec = importlib.util.spec_from_file_location("stage42c7ai_complex_variant_annotation", annotator_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load annotation module from {annotator_path}")
    annotator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(annotator)
    from Bio import SeqIO
    record = SeqIO.read(str(reference_path), "genbank")
    seq, features, starts, prefix_max = annotator.get_feature_records(record)
    coding = [x for x in features if x["type"] == "CDS"]
    function_map = annotator.read_function_map(function_map_path)
    row_for_id = {}
    for r in raw_history_rows:
        row_for_id.setdefault(base.variant_id(r), r)
    added = []
    for vid in missing:
        r = row_for_id[vid]
        pos = int(r["position_1based"])
        ref = str(seq[pos - 1]).upper()
        alt = str(r.get("alternate_allele") or r.get("alt") or r.get("cutoff_allele") or "").upper()
        if len(alt) != 1 or alt not in "ACGT" or alt == ref:
            raise ValueError(f"Cannot recover reference/alternate alleles for {vid}: position={pos}, ref={ref}, alt={alt!r}")
        source = {"variant_id": vid, "position_1based": pos, "ref": ref, "alt": alt}
        ann = annotator.annotate_one(source, seq, features, coding, starts, prefix_max,
                                     function_map, upstream_window=300)
        ann["variant_id"] = vid
        tokens = annotation_tokens(ann)
        vectors[vid] = hash_vector(tokens, dim)
        token_count[vid] = len(tokens)
        added.append(ann)
    annotation_rows.extend(added)
    return len(added)


def attach_condition(groups, vectors, condition, shuffle_seed):
    ids = sorted({base.variant_id(r) for g in groups for r in g["rows"]})
    missing = sorted(set(ids) - set(vectors))
    if missing:
        raise KeyError(f"No annotation vectors for {len(missing)} forecast variants; examples={missing[:5]}")
    if condition == "no_annotation":
        selected = {vid: np.zeros_like(next(iter(vectors.values()))) for vid in ids}
    elif condition == "true_annotation":
        selected = {vid: vectors[vid] for vid in ids}
    else:
        rng = np.random.default_rng(shuffle_seed)
        permuted = list(ids)
        rng.shuffle(permuted)
        selected = {vid: vectors[permuted[i]] for i, vid in enumerate(ids)}
    out = []
    for g in groups:
        g2 = dict(g)
        ann = np.stack([selected[base.variant_id(r)] for r in g["rows"]])
        g2["static"] = np.concatenate([g["static"], ann], axis=1)
        out.append(g2)
    return out


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def paired_deltas(scored, seed, reps):
    out = []
    for model in MODELS:
        condition_scores = {}
        for condition in CONDITIONS:
            rows = [r for r in scored if r["model"] == model and r["annotation_condition"] == condition]
            condition_scores[condition] = base.macro_metrics(rows)
        for left, right in (("true_annotation", "no_annotation"),
                            ("shuffled_annotation", "no_annotation"),
                            ("true_annotation", "shuffled_annotation")):
            a, b = condition_scores[left], condition_scores[right]
            common = sorted(set(a) & set(b))
            for mi, metric in enumerate(base.METRICS):
                d = [a[p][metric] - b[p][metric] for p in common]
                out.append({"model": model, "comparison": f"{left}_minus_{right}", "metric": metric,
                    "mean_paired_population_delta": float(np.mean(d)),
                    "population_cluster_bootstrap_95pct_ci": json.dumps(base.bootstrap_ci(d, seed + len(out), reps)),
                    "n_population_clusters": len(d), "negative_favors_left": True})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--histories", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--annotation-script", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--function-map", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--hash-dim", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--latents", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--bootstrap-replicates", type=int, default=2000)
    a = ap.parse_args()
    if a.hash_dim < 32:
        ap.error("--hash-dim must be at least 32")

    raw = base.read_jsonl(Path(a.histories))
    if not raw:
        raise ValueError("History file is empty")
    variants, token_count, annotation_rows = load_annotation_vectors(Path(a.annotations), a.hash_dim)
    n_annotations_generated = annotate_missing_variants(
        raw, variants, token_count, annotation_rows, a.hash_dim,
        Path(a.annotation_script), Path(a.reference), Path(a.function_map))
    groups = base.make_groups(raw, genome_length=4629812)
    populations = sorted({g["population"] for g in groups})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    all_predictions, selections = [], []
    split_counts = {s: {"snapshot_groups": sum(g["split"] == s for g in groups),
                        "variant_rows": sum(len(g["rows"]) for g in groups if g["split"] == s)} for s in SPLITS}

    for oi, held in enumerate(populations):
        for ci, condition in enumerate(CONDITIONS):
            conditioned = attach_condition(groups, variants, condition, a.seed + 7000)
            train = [g for g in conditioned if g["population"] != held and g["split"] == "TRAIN_CANDIDATE"]
            cal = [g for g in conditioned if g["population"] != held and g["split"] == "CALIBRATION_CANDIDATE"]
            test = [g for g in conditioned if g["population"] == held and g["split"] == "CONFIRMATION_CANDIDATE"]
            if not train or not cal or not test:
                raise ValueError(f"Missing train/cal/test snapshot groups for {held}: {len(train)}/{len(cal)}/{len(test)}")
            for mi, model_name in enumerate(MODELS):
                # Keep initialization and minibatch order matched across annotation conditions.
                model_seed = a.seed + oi * 1009 + mi
                model = base.fit_model(train, model_name, device, a.epochs, a.batch_size,
                                       a.hidden, a.latents, model_seed)
                cal_raw = base.predict_groups(model, cal, device, a.batch_size)
                best_blend, best_loss = None, float("inf")
                for blend in base.BLENDS:
                    scores = base.score_rows(cal, cal_raw, blend)
                    pop_scores = base.macro_metrics(scores)
                    loss = float(np.mean([x["target_clone_log_loss"] for x in pop_scores.values()]))
                    if loss < best_loss:
                        best_blend, best_loss = blend, loss
                test_raw = base.predict_groups(model, test, device, a.batch_size)
                scored = base.score_rows(test, test_raw, best_blend)
                for row in scored:
                    row["model"] = model_name
                    row["annotation_condition"] = condition
                    row["selected_persistence_blend"] = best_blend
                all_predictions.extend(scored)
                selections.append({"heldout_population": held, "model": model_name,
                    "annotation_condition": condition, "selected_persistence_blend": best_blend,
                    "calibration_macro_log_loss": best_loss, "n_train_groups": len(train),
                    "n_calibration_groups": len(cal), "n_test_groups": len(test)})
                torch.save(model.state_dict(), out / f"{held}_{condition}_{model_name}.pt")
                print(f"heldout={held} condition={condition} model={model_name} blend={best_blend:.2f} cal_logloss={best_loss:.5f}", flush=True)

        test = [g for g in groups if g["population"] == held and g["split"] == "CONFIRMATION_CANDIDATE"]
        for row in base.score_rows(test, {g["key"]: g["cutoff_q"] for g in test}, 0.0):
            row["model"] = "persistence"; row["annotation_condition"] = "not_applicable"
            row["selected_persistence_blend"] = 0.0
            all_predictions.append(row)

    write_csv(out / "heldout_predictions.csv", all_predictions)
    write_csv(out / "outer_model_selections.csv", selections)
    summary = []
    for model in ("persistence",) + MODELS:
        for condition in (("not_applicable",) if model == "persistence" else CONDITIONS):
            rows = [r for r in all_predictions if r["model"] == model and r["annotation_condition"] == condition]
            popscores = base.macro_metrics(rows)
            for mi, metric in enumerate(base.METRICS):
                vals = [x[metric] for x in popscores.values()]
                summary.append({"model": model, "annotation_condition": condition, "metric": metric,
                    "mean_over_heldout_populations": float(np.mean(vals)),
                    "population_cluster_bootstrap_95pct_ci": json.dumps(base.bootstrap_ci(vals, a.seed + len(summary), a.bootstrap_replicates)),
                    "n_population_clusters": len(vals)})
    write_csv(out / "overall_model_metrics.csv", summary)
    deltas = paired_deltas(all_predictions, a.seed + 10000, a.bootstrap_replicates)
    write_csv(out / "paired_annotation_deltas.csv", deltas)

    report = {
        "status": "EXPLORATORY_LTEE_COMPLEX_ANNOTATION_LOPO_ABLATION",
        "annotation_conditions": {
            "no_annotation": "Zero vector appended to coordinate/allele features.",
            "true_annotation": "True annotation terms from REL606/eggNOG annotation table.",
            "shuffled_annotation": "Annotation vectors randomly reassigned among variant IDs with a fixed seed; marginal feature distribution retained.",
        },
        "annotation_encoding": f"Structured categorical and functional terms are tokenized, signed-hashed into {a.hash_dim} dimensions, L2-normalized, and passed through trainable model input layers.",
        "models": list(MODELS),
        "validation": "Nested leave-one-population-out; TRAIN_CANDIDATE rows from other populations fit the model; CALIBRATION_CANDIDATE rows select persistence blend; held-out CONFIRMATION_CANDIDATE rows are scored.",
        "n_annotation_rows": len(annotation_rows), "n_annotated_variants": len(variants),
        "n_annotations_generated_for_history_variants_missing_from_source_table": n_annotations_generated,
        "n_history_rows": len(raw), "n_populations": len(populations), "split_counts": split_counts,
        "device": device, "epochs": a.epochs, "hash_dim": a.hash_dim, "hidden_dim": a.hidden,
        "input_sha256": {"histories": sha256(a.histories), "annotations": sha256(a.annotations)},
        "limitations": [
            "This tests predictive value of static annotations, not causal variant effects.",
            "The hash representation can collide; the true-versus-shuffled comparison is the primary control.",
            "Population-held-out validation allows a recurrent variant's static annotation to appear in training rows from another population.",
            "Only 12 population clusters; confidence intervals are descriptive.",
            "LTEE outcomes have already been inspected; this is development evidence, not a blind test.",
        ],
        "outputs": ["heldout_predictions.csv", "outer_model_selections.csv", "overall_model_metrics.csv", "paired_annotation_deltas.csv", "model checkpoints"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
