#!/usr/bin/env python3
"""Cache frozen Evo2 single-substitution embeddings for simulator founder genomes.

For each unique founder genome, encode the founder and all 3*L single-base
substitutions. The stored feature for (site, base) is the projected pooled
Evo2 embedding delta relative to the founder allele. No simulator outcomes
are read: generation-zero founders are the only input.
"""
import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np

BASES = "ACGT"

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-dir", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--model", default="evo2_7b")
    ap.add_argument("--layer", default="blocks.28.mlp.l3")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--projection-dim", type=int, default=16)
    ap.add_argument("--projection-seed", type=int, default=20261129)
    a=ap.parse_args()
    sim=a.sim_dir.expanduser().resolve(); out=a.output.expanduser().resolve()
    if not sim.is_dir(): raise FileNotFoundError(sim)
    if out.exists() and any(out.iterdir()): raise ValueError(f"Output must be empty: {out}")
    founders=set(); lengths=set()
    for p in sorted(sim.glob("*/seed_*/P*/observed_genomes.csv")):
        rows=read_csv(p)
        seqs=[r["sequence"].upper() for r in rows if int(r["generation"])==0]
        if not seqs: raise ValueError(f"No generation-0 founder in {p}")
        if len(set(seqs)) != 1: raise ValueError(f"Populations do not share one founder in {p}")
        founders.add(seqs[0]); lengths.update(map(len,seqs))
    if not founders: raise ValueError(f"No observed_genomes.csv files under {sim}")
    if len(lengths)!=1: raise ValueError(f"Inconsistent founder lengths: {lengths}")
    sites=lengths.pop(); founders=sorted(founders)
    if any(any(c not in BASES for c in s) for s in founders): raise ValueError("Founder sequence must use A/C/G/T")
    try:
        import torch
        from evo2 import Evo2
    except Exception as e: raise RuntimeError("Activate the Big Red Evo2 environment before running") from e
    if not torch.cuda.is_available(): raise RuntimeError("Run on an allocated GPU node")
    print(f"Loading {a.model}; {len(founders)} unique founders x {sites} sites",flush=True)
    model=Evo2(a.model)
    if hasattr(model,"model") and hasattr(model.model,"eval"): model.model.eval()
    projection_rng=np.random.default_rng(a.projection_seed)
    # Fixed, label-independent Gaussian projection from Evo2 width to a compact head.
    projection=None; matrix=np.zeros((len(founders),sites,4,a.projection_dim),np.float32)
    jobs=[]
    for fi,seq in enumerate(founders):
        for i,ref in enumerate(seq):
            for alt in BASES:
                if alt==ref: continue
                mutant=seq[:i]+alt+seq[i+1:]
                jobs.append((fi,i,alt,mutant))
    def embed(strings):
        ids=[model.tokenizer.tokenize(s) for s in strings]
        if any(len(x)!=sites for x in ids):
            raise RuntimeError("Evo2 tokenizer is not one token per simulated base; cannot align token states to sites")
        input_ids=torch.tensor(ids,dtype=torch.int,device="cuda:0")
        with torch.inference_mode():
            _, d=model(input_ids,return_embeddings=True,layer_names=[a.layer])
        z=d[a.layer]
        if z.ndim!=3 or z.shape[0]!=len(strings): raise RuntimeError(f"Unexpected hidden-state shape {tuple(z.shape)}")
        return z.float().mean(dim=1).cpu().numpy()
    started=time.time(); done=0
    for fi,seq in enumerate(founders):
        ref=embed([seq])[0]
        if projection is None:
            projection_rng=np.random.default_rng(a.projection_seed)
            projection=projection_rng.normal(0,1/np.sqrt(a.projection_dim),(len(ref),a.projection_dim)).astype(np.float32)
        if ref.shape[0]!=projection.shape[0]: raise RuntimeError("Embedding dimension changed")
        founder_jobs=[j for j in jobs if j[0]==fi]
        for start in range(0,len(founder_jobs),a.batch_size):
            chunk=founder_jobs[start:start+a.batch_size]
            z=embed([j[3] for j in chunk])
            delta=(z-ref[None,:]) @ projection
            for row,j in zip(delta,chunk): matrix[j[0],j[1],BASES.index(j[2])]=row
            done+=len(chunk)
            if done % 2048 < a.batch_size or done==len(jobs):
                print(f"Embedded {done}/{len(jobs)} substitutions in {time.time()-started:.1f}s",flush=True)
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/"evo2_substitution_delta_proj.npy",matrix.astype(np.float16))
    with open(out/"founder_index.csv","w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["founder_id","sequence"])
        for i,s in enumerate(founders): w.writerow([f"founder{i:05d}",s])
    np.save(out/"projection_matrix.npy",projection)
    report={"status":"FROZEN_EVO2_SIMULATOR_SUBSTITUTION_CACHE_COMPLETE","model":a.model,"layer":a.layer,
      "pooling":"mean over token axis for 96-base founder and each single-substitution sequence",
      "feature":"projected embedding(mutant) - embedding(founder)","n_unique_founders":len(founders),"n_sites":sites,
      "n_single_substitutions":len(jobs),"embedding_projection_dim":a.projection_dim,"projection_seed":a.projection_seed,
      "device":torch.cuda.get_device_name(0),"torch_version":torch.__version__,"cuda_version":torch.version.cuda,
      "simulator_config_sha256":sha256(sim/"config.json") if (sim/"config.json").is_file() else None,
      "outputs":["evo2_substitution_delta_proj.npy","founder_index.csv","projection_matrix.npy"],
      "caveats":["The model is frozen; simulator outcomes are not used in embedding extraction.",
      "Founder-background single substitutions approximate the previous focal-variant embedding approach; evolving clone backgrounds are not encoded.",
      "Synthetic 96-base genomes are out of distribution for a model trained on natural genomic sequences."]}
    (out/"embedding_report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
