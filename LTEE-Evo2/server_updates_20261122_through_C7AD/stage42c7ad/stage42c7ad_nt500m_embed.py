#!/usr/bin/env python3
"""Extract frozen Nucleotide Transformer v2 embeddings for paired SNP windows.

For each variant, mean-pool the final hidden layer for the reference and
alternate 2,048-bp windows, then save alternate minus reference. The tokenizer
and model are loaded from Hugging Face with the model card's remote code.
"""
import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np


MODEL_ID = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"


def read_fasta(path):
    records, name, chunks = {}, None, []
    with path.open(encoding="ascii") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    if name in records:
                        raise ValueError(f"Duplicate FASTA record: {name}")
                    records[name] = "".join(chunks).upper()
                name, chunks = line[1:].split()[0], []
            else:
                chunks.append(re.sub(r"\s+", "", line))
    if name is not None:
        if name in records:
            raise ValueError(f"Duplicate FASTA record: {name}")
        records[name] = "".join(chunks).upper()
    if not records:
        raise ValueError(f"No FASTA records in {path}")
    return records


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True,
                    help="C7AB input bundle with variant_index.csv and variant_windows.fasta")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--batch-sequences", type=int, default=8,
                    help="Number of reference/alternate sequences per GPU batch")
    ap.add_argument("--revision", default=None,
                    help="Optional Hugging Face commit hash for reproducibility")
    args = ap.parse_args()
    inp = args.input_dir.expanduser().resolve()
    out = args.output.expanduser().resolve()
    index_path, fasta_path = inp / "variant_index.csv", inp / "variant_windows.fasta"
    for p in (index_path, fasta_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    if args.batch_sequences < 2:
        raise ValueError("--batch-sequences must be at least 2")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory must be absent or empty: {out}")
    with index_path.open(newline="", encoding="utf-8-sig") as f:
        index_rows = list(csv.DictReader(f))
    if not index_rows:
        raise ValueError("variant_index.csv has no rows")
    required = {"variant_id", "reference_fasta_id", "alternate_fasta_id"}
    missing = required - set(index_rows[0])
    if missing:
        raise ValueError(f"variant_index.csv missing columns: {sorted(missing)}")
    sequences = read_fasta(fasta_path)
    seq_pairs = []
    for row in index_rows:
        try:
            seq_pairs.append((sequences[row["reference_fasta_id"]],
                              sequences[row["alternate_fasta_id"]]))
        except KeyError as e:
            raise ValueError(f"Missing FASTA record for {row['variant_id']}: {e}") from e
    lengths = {len(s) for pair in seq_pairs for s in pair}
    if lengths != {2048}:
        raise ValueError(f"Expected all sequence windows to be 2,048 bp; found lengths {sorted(lengths)}")

    try:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except Exception as exc:
        raise RuntimeError("Need PyTorch and Transformers in the active Big Red environment") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; submit this script as a GPU Slurm job")

    load_args = {"trust_remote_code": True}
    if args.revision:
        load_args["revision"] = args.revision
    print(f"Loading {args.model} on {torch.cuda.get_device_name(0)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **load_args)
    model = AutoModelForMaskedLM.from_pretrained(args.model, **load_args)
    model = model.to(device="cuda:0", dtype=torch.bfloat16).eval()

    # Flatten ref/alt pairs so each GPU batch is fully utilized. Keep a pooled
    # vector for each sequence, then subtract ref from alt in variant order.
    all_sequences = [s for pair in seq_pairs for s in pair]
    pooled = []
    started = time.time()
    with torch.inference_mode():
        for start in range(0, len(all_sequences), args.batch_sequences):
            batch = all_sequences[start:start + args.batch_sequences]
            tokens = tokenizer(batch, return_tensors="pt", padding=True,
                               truncation=False)
            tokens = {k: v.to("cuda:0") for k, v in tokens.items()}
            outputs = model(**tokens, output_hidden_states=True, return_dict=True)
            hidden = outputs.hidden_states[-1].float()
            mask = tokens.get("attention_mask")
            if mask is None:
                mask = (tokens["input_ids"] != tokenizer.pad_token_id).long()
            mask = mask.to(hidden.dtype).unsqueeze(-1)
            vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            vectors = vectors.cpu().numpy().astype(np.float32, copy=False)
            if not np.isfinite(vectors).all():
                raise RuntimeError(f"Non-finite embedding near sequence index {start}")
            pooled.extend(vectors)
            done = min(start + len(batch), len(all_sequences))
            if done % 256 == 0 or done == len(all_sequences):
                print(f"Embedded {done}/{len(all_sequences)} windows in {time.time()-started:.1f}s", flush=True)
    matrix = np.stack([pooled[2*i+1] - pooled[2*i] for i in range(len(index_rows))]).astype(np.float32)

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "variant_embedding_delta.npy", matrix)
    with (out / "embedded_variant_index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(index_rows[0]))
        w.writeheader()
        w.writerows(index_rows)
    report = {
        "status": "FROZEN_NUCLEOTIDE_TRANSFORMER_V2_EMBEDDINGS_COMPLETE",
        "model": args.model,
        "revision": args.revision,
        "pooling": "mean of final hidden-layer token vectors, masked at padding positions; follows model-card embedding recipe",
        "variant_embedding": "alternate-window pooled vector minus reference-window pooled vector",
        "n_variants": len(index_rows),
        "n_sequence_windows": len(all_sequences),
        "window_bp": 2048,
        "embedding_dimension": int(matrix.shape[1]),
        "batch_sequences": args.batch_sequences,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "input_fasta_sha256": sha256(fasta_path),
        "input_index_sha256": sha256(index_path),
        "outputs": ["variant_embedding_delta.npy", "embedded_variant_index.csv", "embedding_report.json"],
        "limitations": [
            "Frozen 500M parameter model; no fine-tuning.",
            "Uses REL606 focal-SNP reference/alternate windows; other clone-specific mutations are absent.",
            "This is a representation comparison on the same SNP forecast task, not a claim that one backbone is generally superior.",
            "The model card specifies CC-BY-NC-SA 4.0; check institutional/commercial-use requirements before reuse.",
        ],
    }
    (out / "embedding_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
