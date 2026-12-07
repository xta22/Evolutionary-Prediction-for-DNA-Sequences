#!/usr/bin/env python3
"""Same-split simulator comparison: per-site GRU, spatial-temporal GRU, Evo2 head.

Reads the C7AF simulator output. Evo2 is represented by frozen, founder-context
single-substitution embedding deltas from stage42c7ag_evo2_cache.py.
"""
import argparse, csv, json, random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

BASES="ACGT"
BLENDS=(0.0,0.25,0.5,0.75,1.0)
ALPHAS=(0.001,0.01,0.1,1.0,10.0)
MODELS=("persistence","per_site_gru","site_attention_gru","history_logistic","evo2_history_logistic")
METRICS=("base_frequency_mae","multiclass_brier","categorical_log_loss")

def read_csv(p):
    with open(p,newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))
def write_csv(p,rows):
    p=Path(p)
    if not rows: p.write_text("",encoding="utf-8"); return
    with open(p,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def encode(s): return np.fromiter((BASES.index(c) for c in s),dtype=np.uint8,count=len(s))
def decode(tokens): return "".join(BASES[int(x)] for x in tokens)
def freqs(tok): return np.stack([(tok==i).mean(axis=0) for i in range(4)],axis=-1).astype(np.float32)

def load(root,scenario,seeds):
    out=[]; nsites=None
    for seed in seeds:
        sd=Path(root)/scenario/f"seed_{seed}"
        if not sd.is_dir(): raise FileNotFoundError(sd)
        for pd in sorted(x for x in sd.iterdir() if x.is_dir() and x.name.startswith("P")):
            obs=read_csv(pd/"observed_genomes.csv"); folds=read_csv(pd/"folds.csv")
            by=defaultdict(list)
            for r in obs:
                tok=encode(r["sequence"]); nsites=nsites or len(tok)
                if len(tok)!=nsites: raise ValueError("Inconsistent genome lengths")
                by[int(r["generation"])].append(tok)
            for f in folds:
                cutoff=int(f["cutoff"]); target_g=int(f["target_generation"])
                gs=sorted(g for g in by if g<=cutoff)
                if cutoff not in gs or target_g not in by: raise ValueError(f"Missing snapshot: {pd}/{f['fold_id']}")
                hist=[np.stack(by[g]) for g in gs]; target=np.stack(by[target_g])
                out.append({"scenario":scenario,"seed":int(seed),"population":f["population"],
                  "fold_id":f["fold_id"],"cutoff":cutoff,"target_generation":target_g,
                  "generations":gs,"history":hist,"target_freq":freqs(target),
                  "cutoff_freq":freqs(hist[-1]),"target_count":len(target),
                  "founder_sequence":decode(hist[0][0])})
    return out,nsites

def batch_examples(examples,device):
    b=len(examples); tm=max(len(x["history"]) for x in examples); l=examples[0]["history"][0].shape[1]
    freq=np.zeros((b,tm,l,4),np.float32); times=np.zeros((b,tm,2),np.float32); lengths=[]
    y=np.stack([x["target_freq"] for x in examples]); cutoff=np.stack([x["cutoff_freq"] for x in examples])
    for i,x in enumerate(examples):
        lengths.append(len(x["history"])); prev=x["generations"][0]
        for t,(g,snap) in enumerate(zip(x["generations"],x["history"])):
            freq[i,t]=freqs(snap); times[i,t]=[g/80.0,0.0 if t==0 else (g-prev)/10.0]; prev=g
    return {"freq":torch.tensor(freq,device=device),"times":torch.tensor(times,device=device),
      "lengths":torch.tensor(lengths,dtype=torch.long),"target_freq":torch.tensor(y,device=device),
      "cutoff_freq":torch.tensor(cutoff,device=device)}

class PerSiteGRU(nn.Module):
    def __init__(self,hidden=32):
        super().__init__(); self.gru=nn.GRU(6,hidden,batch_first=True); self.head=nn.Linear(hidden,4)
    def forward(self,b):
        x=b["freq"]; n,t,l,_=x.shape
        x=torch.cat([x,b["times"][:,:,None,:].expand(-1,-1,l,-1)],-1).permute(0,2,1,3).reshape(n*l,t,6)
        lens=b["lengths"][:,None].expand(-1,l).reshape(-1)
        _,h=self.gru(pack_padded_sequence(x,lens.cpu(),batch_first=True,enforce_sorted=False))
        return torch.softmax(self.head(h[-1]).reshape(n,l,4),-1)

class SiteAttentionGRU(nn.Module):
    """Cross-site attention per snapshot, then a separate temporal GRU per site."""
    def __init__(self,sites,hidden=32,heads=4):
        super().__init__(); self.sites=sites
        self.pos=nn.Parameter(torch.randn(1,sites,hidden)*0.02)
        self.inp=nn.Linear(6,hidden)
        layer=nn.TransformerEncoderLayer(hidden,heads,2*hidden,dropout=0.1,batch_first=True,norm_first=True)
        self.spatial=nn.TransformerEncoder(layer,num_layers=1)
        self.temporal=nn.GRU(hidden,hidden,batch_first=True)
        self.head=nn.Sequential(nn.Linear(hidden+1,hidden),nn.ReLU(),nn.Linear(hidden,4))
    def forward(self,b):
        f=b["freq"]; n,t,l,_=f.shape
        x=torch.cat([f,b["times"][:,:,None,:].expand(-1,-1,l,-1)],-1)
        x=self.inp(x.reshape(n*t,l,6))+self.pos
        x=self.spatial(x).reshape(n,t,l,-1).permute(0,2,1,3).reshape(n*l,t,-1)
        lens=b["lengths"][:,None].expand(-1,l).reshape(-1)
        _,h=self.temporal(pack_padded_sequence(x,lens.cpu(),batch_first=True,enforce_sorted=False))
        horizon=((torch.full_like(b["lengths"],10,dtype=torch.float32,device=f.device))/10.0)[:,None,None].expand(-1,l,1)
        logits=self.head(torch.cat([h[-1].reshape(n,l,-1),horizon],-1))
        return torch.softmax(logits,-1)

class LinearHead(nn.Module):
    def __init__(self,nfeatures):
        super().__init__(); self.linear=nn.Linear(nfeatures,4)
    def forward(self,x): return torch.softmax(self.linear(x),-1)

def logistic_features(examples,embed_by_founder,use_evo2,device):
    rows=[]
    for x in examples:
        f=x["cutoff_freq"]; gs=x["generations"]
        prev=freqs(x["history"][-2]) if len(gs)>1 else f
        gap=max(1,gs[-1]-gs[-2]) if len(gs)>1 else 10
        trend=(f-prev)*(10.0/gap)
        core=np.concatenate([f,trend,np.full((len(f),1),(x["target_generation"]-x["cutoff"])/10.0,np.float32)],axis=-1)
        if use_evo2:
            if x["founder_sequence"] not in embed_by_founder: raise KeyError(f"Founder missing from Evo2 cache: {x['founder_sequence'][:20]}")
            e=embed_by_founder[x["founder_sequence"]].astype(np.float32).reshape(len(f),-1)
            core=np.concatenate([core,e],axis=-1)
        rows.append(torch.tensor(core,device=device))
    return torch.stack(rows)

def loss_frac(prob,y): return -(y*torch.log(prob.clamp_min(1e-8))).sum(-1).mean()
def fit_gru(model,rows,device,epochs,batch_size,seed):
    model.to(device); opt=torch.optim.AdamW(model.parameters(),lr=0.002,weight_decay=0.01); rng=random.Random(seed)
    for ep in range(epochs):
        ix=list(range(len(rows))); rng.shuffle(ix); model.train()
        for st in range(0,len(ix),batch_size):
            chunk=[rows[i] for i in ix[st:st+batch_size]]; b=batch_examples(chunk,device)
            opt.zero_grad(set_to_none=True); loss=loss_frac(model(b),b["target_freq"]); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    return model
@torch.no_grad()
def pred_gru(model,rows,device,batch_size):
    model.eval(); out=[]
    for st in range(0,len(rows),batch_size):
        chunk=rows[st:st+batch_size]; b=batch_examples(chunk,device); out.extend(model(b).cpu().numpy())
    return out
def fit_linear(rows,features,alpha,epochs,seed):
    torch.manual_seed(seed); device=features.device; model=LinearHead(features.shape[-1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=0.03,weight_decay=alpha)
    y=torch.tensor(np.stack([x["target_freq"] for x in rows]),device=device)
    rng=np.random.default_rng(seed)
    for ep in range(epochs):
        idx=rng.permutation(len(rows))
        for st in range(0,len(rows),32):
            ii=idx[st:st+32]; opt.zero_grad(set_to_none=True)
            loss=loss_frac(model(features[ii]),y[ii]); loss.backward(); opt.step()
    return model
@torch.no_grad()
def pred_linear(model,features): model.eval(); return model(features).cpu().numpy()

def score_probs(rows,preds,blend,model_name):
    out=[]
    for x,z in zip(rows,preds):
        p=np.clip((1-blend)*x["cutoff_freq"]+blend*z,1e-7,1.0); p=p/p.sum(-1,keepdims=True); y=x["target_freq"]
        out.append({"scenario":x["scenario"],"seed":x["seed"],"population":x["population"],"fold_id":x["fold_id"],
          "model":model_name,"base_frequency_mae":float(np.abs(p-y).mean()),
          "multiclass_brier":float(((p-y)**2).sum(-1).mean()),
          "categorical_log_loss":float(-(y*np.log(p)).sum(-1).mean()),"persistence_blend":blend})
    return out
def macro_seed(rows,metric):
    pp=defaultdict(list)
    for r in rows: pp[(int(r["seed"]),r["population"])].append(float(r[metric]))
    ss=defaultdict(list)
    for (s,_),v in pp.items(): ss[s].append(float(np.mean(v)))
    return {s:float(np.mean(v)) for s,v in ss.items()}
def boot(vals,seed,reps):
    x=np.asarray(vals,float)
    if len(x)<2:return [None,None]
    rng=np.random.default_rng(seed); z=rng.choice(x,(reps,len(x)),replace=True).mean(1)
    return [float(np.quantile(z,.025)),float(np.quantile(z,.975))]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-dir",required=True); ap.add_argument("--embedding-dir",required=True); ap.add_argument("--output",required=True)
    ap.add_argument("--train-seeds",type=int,nargs="+",required=True); ap.add_argument("--calibration-seeds",type=int,nargs="+",required=True); ap.add_argument("--test-seeds",type=int,nargs="+",required=True)
    ap.add_argument("--scenarios",nargs="+",default=["neutral","heterogeneous","context","regime_shift","recombination","selection_only","epistasis"])
    ap.add_argument("--epochs",type=int,default=50); ap.add_argument("--batch-size",type=int,default=16); ap.add_argument("--linear-epochs",type=int,default=100)
    ap.add_argument("--seed",type=int,default=20261129); ap.add_argument("--bootstrap-replicates",type=int,default=5000)
    a=ap.parse_args(); sets=[set(a.train_seeds),set(a.calibration_seeds),set(a.test_seeds)]
    if any(sets[i]&sets[j] for i in range(3) for j in range(i+1,3)): ap.error("seed splits must be disjoint")
    ed=Path(a.embedding_dir); em=np.load(ed/"evo2_substitution_delta_proj.npy",mmap_mode="r")
    founders=read_csv(ed/"founder_index.csv"); embed={r["sequence"]:em[i] for i,r in enumerate(founders)}
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); device="cuda" if torch.cuda.is_available() else "cpu"
    all_rows=[]; selections=[]; comparisons=[]
    for si,scenario in enumerate(a.scenarios):
        tr,sites=load(a.sim_dir,scenario,a.train_seeds); ca,_=load(a.sim_dir,scenario,a.calibration_seeds); te,_=load(a.sim_dir,scenario,a.test_seeds)
        if not tr or not ca or not te: raise ValueError(f"Empty split for {scenario}")
        # Train two shared-parameter temporal models on exactly the same examples.
        for name,cls in (("per_site_gru",lambda:PerSiteGRU()),("site_attention_gru",lambda:SiteAttentionGRU(sites))):
            torch.manual_seed(a.seed+si); model=fit_gru(cls(),tr,device,a.epochs,a.batch_size,a.seed+si)
            cp=pred_gru(model,ca,device,a.batch_size)
            scored=[(loss,blend) for blend in BLENDS for loss in [np.mean([r["categorical_log_loss"] for r in score_probs(ca,cp,blend,name)])]]
            cal_loss,blend=min(scored); tp=pred_gru(model,te,device,a.batch_size)
            all_rows.extend(score_probs(te,tp,blend,name)); selections.append({"scenario":scenario,"model":name,"selected_blend":blend,"calibration_macro_log_loss":cal_loss})
            torch.save(model.state_dict(),out/f"{scenario}_{name}.pt")
            print(f"{scenario} {name}: blend={blend:.2f} cal_nll={cal_loss:.5f}",flush=True)
        # Old-style focal-variant Evo2 representation + lightweight multinomial logistic ridge head.
        for name,use_evo in (("history_logistic",False),("evo2_history_logistic",True)):
            train_x=logistic_features(tr,embed,use_evo,device); cal_x=logistic_features(ca,embed,use_evo,device); test_x=logistic_features(te,embed,use_evo,device)
            best=None
            for ai,alpha in enumerate(ALPHAS):
                model=fit_linear(tr,train_x,alpha,a.linear_epochs,a.seed+si+ai)
                cp=pred_linear(model,cal_x)
                for blend in BLENDS:
                    rows=score_probs(ca,cp,blend,name); nll=float(np.mean([r["categorical_log_loss"] for r in rows]))
                    if best is None or nll<best[0]: best=(nll,alpha,blend,model)
            cal_loss,alpha,blend,model=best; tp=pred_linear(model,test_x)
            all_rows.extend(score_probs(te,tp,blend,name)); selections.append({"scenario":scenario,"model":name,"selected_alpha":alpha,"selected_blend":blend,"calibration_macro_log_loss":cal_loss})
            torch.save(model.state_dict(),out/f"{scenario}_{name}.pt")
            print(f"{scenario} {name}: alpha={alpha:g} blend={blend:.2f} cal_nll={cal_loss:.5f}",flush=True)
        # Persistence rows come from a matched model-free prediction.
        all_rows.extend(score_probs(te,[x["cutoff_freq"] for x in te],0.0,"persistence"))
    write_csv(out/"heldout_fold_metrics.csv",all_rows); write_csv(out/"model_selections.csv",selections)
    summary=[]; deltas=[]
    for scenario in a.scenarios:
        for name in MODELS:
            sub=[r for r in all_rows if r["scenario"]==scenario and r["model"]==name]
            if not sub:continue
            for metric in METRICS:
                byseed=macro_seed(sub,metric); vals=list(byseed.values())
                summary.append({"scenario":scenario,"model":name,"metric":metric,"mean_over_test_seeds":float(np.mean(vals)),
                  "test_seed_cluster_bootstrap_95pct_ci":json.dumps(boot(vals,a.seed+len(summary),a.bootstrap_replicates)),"n_test_seeds":len(vals)})
        for metric in METRICS:
            dct={m:macro_seed([r for r in all_rows if r["scenario"]==scenario and r["model"]==m],metric) for m in MODELS}
            for left,right in (("per_site_gru","persistence"),("site_attention_gru","per_site_gru"),
                               ("evo2_history_logistic","history_logistic"),("evo2_history_logistic","per_site_gru")):
                common=sorted(set(dct[left])&set(dct[right])); ds=[dct[left][s]-dct[right][s] for s in common]
                deltas.append({"scenario":scenario,"comparison":f"{left}_minus_{right}","metric":metric,
                  "mean_paired_test_seed_delta":float(np.mean(ds)),"test_seed_cluster_bootstrap_95pct_ci":json.dumps(boot(ds,a.seed+len(deltas),a.bootstrap_replicates)),
                  "n_test_seeds":len(ds),"negative_favors_left":True})
    write_csv(out/"summary_by_scenario.csv",summary); write_csv(out/"paired_deltas_by_scenario.csv",deltas)
    report={"status":"EXPLORATORY_SAME_SPLIT_EVO2_AND_SPATIOTEMPORAL_GRU_SIMULATOR_COMPARISON",
      "models":{"per_site_gru":"Existing shared GRU, each site's own four-base frequency history.",
      "site_attention_gru":"At each historical snapshot, self-attention exchanges information among site states; a temporal GRU then predicts each site separately.",
      "history_logistic":"Multinomial logistic ridge on per-site current frequency, recent frequency trend, and horizon.",
      "evo2_history_logistic":"Same lightweight head plus frozen Evo2 founder-background single-substitution embedding deltas.",
      "persistence":"Reuse cutoff frequencies."},
      "evo2":"Frozen evo2_7b; embeddings projected to 16 dimensions with a fixed random matrix; not fine-tuned.",
      "data_scope":"96-site synthetic simulator; forecasts sampled snapshot frequencies at the configured horizon.",
      "validation":"Same independent seed split for every model; alpha and persistence blend selected on calibration seeds; test seeds untouched by fitting/calibration.",
      "train_seeds":a.train_seeds,"calibration_seeds":a.calibration_seeds,"test_seeds":a.test_seeds,"scenarios":a.scenarios,"device":device,
      "caveats":["Evo2 single-substitution vectors use the founder background and omit evolving clone-specific backgrounds.",
      "Synthetic 96-base sequences are out of distribution for Evo2; conclusions apply to these simulator mechanisms.",
      "All neural models forecast marginal per-site base frequencies, not joint future clone haplotypes.",
      "This is development evidence; no unseen simulator scenario is held out."],
      "outputs":["heldout_fold_metrics.csv","model_selections.csv","summary_by_scenario.csv","paired_deltas_by_scenario.csv","model checkpoints"]}
    (out/"report.json").write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=="__main__": main()
