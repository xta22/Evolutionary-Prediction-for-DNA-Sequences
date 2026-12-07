#!/usr/bin/env python3
"""Ablate functional-tag inputs on the C7AH sparse-genome GRU benchmark.

Runs the same seed split for untagged, true functional-tag, and shuffled-tag
variants of both the per-variant GRU and cross-variant-attention GRU. Tags are
used as learned categorical embeddings; this is not a separate tag-prediction
network. The simulator's restricted fitness truth is never read.
"""
import argparse
import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

import stage42c7ah_gru_benchmark as base


def add_tag_ids(train, calibration, test):
    vocab = sorted({tag for ex in train for tag in (ex["functional_tags"] + ex["functional_tags_shuffled"])})
    # ID zero is reserved for tags absent from training.
    mapping = {tag: i + 1 for i, tag in enumerate(vocab)}
    for ex in train + calibration + test:
        ex["tag_ids_true"] = np.asarray([mapping.get(x, 0) for x in ex["functional_tags"]], dtype=np.int64)
        ex["tag_ids_shuffled"] = np.asarray([mapping.get(x, 0) for x in ex["functional_tags_shuffled"]], dtype=np.int64)
    return {"<UNK>": 0, **mapping}


def collate_tagged(examples, device, tag_mode):
    b = base.collate(examples, device)
    if tag_mode == "none":
        return b
    max_variants = b["q"].shape[2]
    ids = np.zeros((len(examples), max_variants), dtype=np.int64)
    key = "tag_ids_true" if tag_mode == "functional_tag" else "tag_ids_shuffled"
    for i, ex in enumerate(examples):
        ids[i, :ex["n_variants"]] = ex[key]
    b["tag_ids"] = torch.as_tensor(ids, dtype=torch.long, device=device)
    return b


class TaggedPerVariantGRU(base.PerVariantGRU):
    def __init__(self, static_dim, n_tags, hidden=32, tag_dim=8):
        super().__init__(static_dim, hidden)
        self.tag_embedding = nn.Embedding(n_tags, tag_dim, padding_idx=0)
        self.gru = nn.GRU(1 + 2 + static_dim + tag_dim, hidden, batch_first=True)

    def forward(self, b):
        q, times, static = b["q"], b["times"], b["static"]
        n, t, v = q.shape
        time = times[:, :, None, :].expand(-1, -1, v, -1)
        st = static[:, None, :, :].expand(-1, t, -1, -1)
        tag = self.tag_embedding(b["tag_ids"])[:, None, :, :].expand(-1, t, -1, -1)
        x = torch.cat([q[..., None], time, st, tag], dim=-1).permute(0, 2, 1, 3).reshape(n*v, t, -1)
        lens = b["lengths"][:, None].expand(-1, v).reshape(-1)
        _, h = self.gru(pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False))
        h = h[-1].reshape(n, v, -1)
        logits = self.head(torch.cat([h, b["horizon"][:, None, None].expand(-1, v, 1)], dim=-1)).squeeze(-1)
        return logits


class TaggedCrossVariantAttentionGRU(base.CrossVariantAttentionGRU):
    def __init__(self, static_dim, n_tags, hidden=32, heads=4, tag_dim=8):
        super().__init__(static_dim, hidden, heads)
        self.tag_embedding = nn.Embedding(n_tags, tag_dim, padding_idx=0)
        self.input = nn.Linear(1 + 2 + static_dim + tag_dim, hidden)

    def forward(self, b):
        q, times, static = b["q"], b["times"], b["static"]
        n, t, v = q.shape
        time = times[:, :, None, :].expand(-1, -1, v, -1)
        st = static[:, None, :, :].expand(-1, t, -1, -1)
        tag = self.tag_embedding(b["tag_ids"])[:, None, :, :].expand(-1, t, -1, -1)
        x = self.input(torch.cat([q[..., None], time, st, tag], dim=-1)).reshape(n*t, v, -1)
        pad = (~b["variant_mask"])[:, None, :].expand(-1, t, -1).reshape(n*t, v)
        x = self.cross_variant(x, src_key_padding_mask=pad).reshape(n, t, v, -1)
        x = x.permute(0, 2, 1, 3).reshape(n*v, t, -1)
        lens = b["lengths"][:, None].expand(-1, v).reshape(-1)
        _, h = self.temporal(pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False))
        h = h[-1].reshape(n, v, -1)
        logits = self.head(torch.cat([h, b["horizon"][:, None, None].expand(-1, v, 1)], dim=-1)).squeeze(-1)
        return logits


def fit(model, examples, device, tag_mode, epochs, batch_size, seed):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        model.train()
        for start in range(0, len(order), batch_size):
            chunk = [examples[i] for i in order[start:start+batch_size]]
            batch = collate_tagged(chunk, device, tag_mode)
            opt.zero_grad(set_to_none=True)
            loss = base.binomial_loss(model(batch), batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def predict(model, examples, device, tag_mode, batch_size):
    model.eval()
    out = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start+batch_size]
        batch = collate_tagged(chunk, device, tag_mode)
        probs = torch.sigmoid(model(batch)).cpu().numpy()
        out.extend([probs[i, :ex["n_variants"]] for i, ex in enumerate(chunk)])
    return out


def score(examples, preds, blend, model_name):
    rows = []
    for ex, pred in zip(examples, preds):
        rows.append(base.example_scores(ex, pred, blend, model_name))
    return rows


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
    ap.add_argument("--tag-dim", type=int, default=8)
    ap.add_argument("--bootstrap-replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261202)
    a = ap.parse_args()
    sets = [set(a.train_seeds), set(a.calibration_seeds), set(a.test_seeds)]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i+1, 3)):
        ap.error("train, calibration, and test seeds must be disjoint")
    if any(not x for x in sets):
        ap.error("each seed split must be nonempty")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    modes = ("none", "functional_tag", "functional_tag_shuffled")
    architectures = ("per_variant_gru", "cross_variant_attention_gru")
    all_test, selections, vocab_reports, data_counts = [], [], {}, {}

    for si, scenario in enumerate(a.scenarios):
        tr, _, _, _ = base.load_examples(a.input_dir, scenario, a.train_seeds)
        ca, _, _, _ = base.load_examples(a.input_dir, scenario, a.calibration_seeds)
        te, _, _, _ = base.load_examples(a.input_dir, scenario, a.test_seeds)
        vocab = add_tag_ids(tr, ca, te)
        vocab_reports[scenario] = vocab
        n_tags = max(vocab.values()) + 1
        static_dim = tr[0]["static"].shape[-1]
        data_counts[scenario] = {"train_folds":len(tr),"calibration_folds":len(ca),"test_folds":len(te),
                                 "train_candidate_rows":sum(x["n_variants"] for x in tr),
                                 "calibration_candidate_rows":sum(x["n_variants"] for x in ca),
                                 "test_candidate_rows":sum(x["n_variants"] for x in te)}

        for ai, arch in enumerate(architectures):
            for mi, mode in enumerate(modes):
                model_name = f"{arch}__{mode}"
                run_seed = a.seed + si*1000 + ai*100 + mi
                torch.manual_seed(run_seed)
                if arch == "per_variant_gru":
                    model = base.PerVariantGRU(static_dim, a.hidden) if mode == "none" else TaggedPerVariantGRU(static_dim,n_tags,a.hidden,a.tag_dim)
                else:
                    model = base.CrossVariantAttentionGRU(static_dim,a.hidden) if mode == "none" else TaggedCrossVariantAttentionGRU(static_dim,n_tags,a.hidden,4,a.tag_dim)
                model = fit(model,tr,device,mode,a.epochs,a.batch_size,run_seed)
                cal_preds = predict(model,ca,device,mode,a.batch_size)
                best_blend, best_loss = 0.0, float("inf")
                for blend in base.BLENDS:
                    cal_rows = score(ca,cal_preds,blend,model_name)
                    seed_scores = base.macro_by_seed(cal_rows,"target_clone_log_loss")
                    cal_loss = float(np.mean(list(seed_scores.values())))
                    if cal_loss < best_loss:
                        best_blend,best_loss = blend,cal_loss
                test_preds = predict(model,te,device,mode,a.batch_size)
                all_test.extend(score(te,test_preds,best_blend,model_name))
                selections.append({"scenario":scenario,"architecture":arch,"tag_input":mode,
                                   "selected_persistence_blend":best_blend,
                                   "calibration_macro_log_loss":best_loss,"n_train_folds":len(tr),
                                   "n_calibration_folds":len(ca),"n_test_folds":len(te)})
                torch.save(model.state_dict(),out/f"{scenario}_{model_name}.pt")
                print(f"{scenario} {model_name}: blend={best_blend:.2f} calibration_log_loss={best_loss:.5f}",flush=True)

        for ex in te:
            all_test.append(base.example_scores(ex,ex["cutoff_q"],0.0,"persistence"))

    base.write_csv(out/"heldout_fold_metrics.csv",all_test)
    base.write_csv(out/"model_selections.csv",selections)
    (out/"tag_vocabularies.json").write_text(json.dumps(vocab_reports,indent=2),encoding="utf-8")
    summary, deltas = [], []
    model_names = [f"{arch}__{mode}" for arch in architectures for mode in modes] + ["persistence"]
    for scenario in a.scenarios:
        for model_name in model_names:
            rows = [r for r in all_test if r["scenario"]==scenario and r["model"]==model_name]
            for metric in base.METRICS:
                vals = list(base.macro_by_seed(rows,metric).values())
                summary.append({"scenario":scenario,"model":model_name,"metric":metric,
                                "mean_test_seed_macro":float(np.mean(vals)),
                                "test_seed_bootstrap_95pct_ci":json.dumps(base.bootstrap_ci(vals,a.seed+len(summary),a.bootstrap_replicates)),
                                "n_test_seeds":len(vals)})
        for arch in architectures:
            for metric in base.METRICS:
                model_scores = {mode:base.macro_by_seed([r for r in all_test if r["scenario"]==scenario and r["model"]==f"{arch}__{mode}"],metric) for mode in modes}
                for left,right in (("functional_tag","none"),("functional_tag","functional_tag_shuffled"),("functional_tag_shuffled","none")):
                    common=sorted(set(model_scores[left])&set(model_scores[right]))
                    ds=[model_scores[left][s]-model_scores[right][s] for s in common]
                    deltas.append({"scenario":scenario,"architecture":arch,
                                   "comparison":f"{left}_minus_{right}","metric":metric,
                                   "mean_paired_test_seed_delta":float(np.mean(ds)),
                                   "test_seed_bootstrap_95pct_ci":json.dumps(base.bootstrap_ci(ds,a.seed+len(deltas),a.bootstrap_replicates)),
                                   "n_test_seeds":len(ds),"negative_favors_left":True})
    base.write_csv(out/"summary_by_scenario.csv",summary)
    base.write_csv(out/"paired_tag_deltas_by_scenario.csv",deltas)
    report={"status":"EXPLORATORY_C7AH_FUNCTIONAL_TAG_INPUT_ABLATION",
            "tag_use":"Functional tags enter as learned categorical embeddings attached to each variant token; there is no auxiliary tag-prediction objective.",
            "conditions":["none","functional_tag","functional_tag_shuffled"],
            "architectures":list(architectures),
            "validation":"Same seed-grouped split and calibration-blend procedure as the untagged benchmark.",
            "train_seeds":a.train_seeds,"calibration_seeds":a.calibration_seeds,"test_seeds":a.test_seeds,
            "scenarios":a.scenarios,"device":device,"data_counts":data_counts,
            "limitations":["The pilot has one independent test seed, so this checks the tag-input pipeline rather than establishing generalization.",
                           "The shuffled-tag arm is a negative control; true tags should beat both no-tag and shuffled-tag arms mainly in tag_selection.",
                           "Fitness truth remains in the restricted simulator output and is not read."],
            "outputs":["heldout_fold_metrics.csv","model_selections.csv","summary_by_scenario.csv","paired_tag_deltas_by_scenario.csv","tag_vocabularies.json","model checkpoints"]}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
