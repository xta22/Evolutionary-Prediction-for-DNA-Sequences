#!/usr/bin/env python3
"""Nested population-LOPO ablation of REL606 mutation annotations."""
import argparse, csv, hashlib, json, math, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

SPLITS = {"TRAIN_CANDIDATE", "CALIBRATION_CANDIDATE", "CONFIRMATION_CANDIDATE"}
METRICS = ("frequency_mae", "target_clone_brier", "target_clone_log_loss")
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
ALPHAS = (0.1, 1.0, 10.0, 100.0)
ANN_NUMERIC = ("is_coding", "is_rna", "is_intergenic_or_noncoding", "is_transition",
               "is_transversion", "effect_synonymous", "effect_missense", "effect_stop_gained",
               "effect_stop_lost", "effect_start_lost", "effect_other_coding")

def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f: return list(csv.DictReader(f))
def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def mean(x): return float(np.mean(x)) if len(x) else float("nan")
def weights(rows):
    folds=defaultdict(set); counts=Counter()
    for r in rows: folds[r["population"]].add(r["fold"]); counts[r["fold"]]+=1
    return np.asarray([1/len(folds)/len(folds[r["population"]])/counts[r["fold"]] for r in rows])
def pred_score(rows, pred):
    out=[]
    for r,p in zip(rows,pred):
        p=float(np.clip(p,1e-6,1-1e-6)); q=r["q"]
        out.append((abs(p-q), q*(1-p)**2+(1-q)*p**2, -q*math.log(p)-(1-q)*math.log(1-p)))
    return np.asarray(out)
def macro(rows,pred):
    vals=pred_score(rows,pred); fold=defaultdict(list)
    for r,v in zip(rows,vals): fold[r["fold"]].append(v)
    pop=defaultdict(list)
    for (p,_,_),v in fold.items(): pop[p].append(np.mean(v,axis=0))
    by={p:np.mean(v,axis=0) for p,v in pop.items()}
    return np.mean(list(by.values()),axis=0),by
def fit_ridge(x,y,w,alpha):
    xx=np.column_stack([np.ones(len(x)),x]); g=xx.T@(w[:,None]*xx); rhs=xx.T@(w*y)
    g[1:,1:]+=alpha*np.eye(g.shape[0]-1)
    return np.linalg.solve(g,rhs)
def standardize(train_x,other_x,w):
    mu=np.sum(train_x*w[:,None],axis=0); var=np.sum((train_x-mu)**2*w[:,None],axis=0)
    sd=np.sqrt(np.maximum(var,1e-12)); return (train_x-mu)/sd,(other_x-mu)/sd
def ridge_pred(x,b): return np.clip(np.column_stack([np.ones(len(x)),x])@b,0,1)
def hist_pred(rows,b): return np.clip(b[0]+b[1]*np.array([r["p"] for r in rows])+b[2]*np.array([r["trend"] for r in rows]),0,1)
def fit_history(rows):
    x=np.column_stack([np.ones(len(rows)),[r["p"] for r in rows],[r["trend"] for r in rows]])
    y=np.array([r["q"] for r in rows]); w=weights(rows); g=x.T@(w[:,None]*x); g[1,1]+=1e-8; g[2,2]+=1e-8
    return np.linalg.solve(g,x.T@(w*y))
def calibrate(rows,raw):
    best=None
    for blend in BLENDS:
        pred=np.clip((1-blend)*np.array([r["p"] for r in rows])+blend*raw,0,1)
        m,_=macro(rows,pred); item=(m[2],blend)
        if best is None or item<best: best=item
    return best[1]
def bootstrap_ci(v,seed,n=20000):
    if len(v)<2:return [None,None]
    rng=np.random.default_rng(seed); a=np.asarray(v); draws=np.mean(a[rng.integers(0,len(a),(n,len(a)))],axis=1)
    return [float(np.quantile(draws,.025)),float(np.quantile(draws,.975))]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir",type=Path,required=True); p.add_argument("--embeddings-dir",type=Path,required=True)
    p.add_argument("--annotations",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--projection-dim",type=int,default=16); p.add_argument("--projection-seed",type=int,default=20261118)
    a=p.parse_args(); inp=a.input_dir; embdir=a.embeddings_dir; out=a.output
    if out.exists() and any(out.iterdir()): raise ValueError(f"Output directory must be absent or empty: {out}")
    fp=inp/"forecast_rows.csv"; ip=inp/"variant_index.csv"; ep=embdir/"variant_embedding_delta.npy"; eip=embdir/"embedded_variant_index.csv"
    fr=read_csv(fp); ir=read_csv(ip); ei=read_csv(eip); ar=read_csv(a.annotations)
    ids=[x["variant_id"] for x in ir]
    if ids != [x["variant_id"] for x in ei]: raise ValueError("Embedded index and variant_index order differ")
    ann={x["variant_id"]:x for x in ar}
    if len(ann)!=len(ar) or set(ids)-set(ann): raise ValueError("Annotation IDs are missing or duplicated")
    matrix=np.load(ep,mmap_mode="r")
    if matrix.ndim!=2 or matrix.shape[0]!=len(ids): raise ValueError("Embedding matrix/index mismatch")
    idpos={v:i for i,v in enumerate(ids)}; parsed=[]
    required={"evo2_variant_id","population","split","cutoff_generation","target_generation","cutoff_frequency","target_frequency","trend_per_10k"}
    if fr and required-set(fr[0]): raise ValueError(f"Missing forecast columns: {sorted(required-set(fr[0]))}")
    for raw in fr:
        v=raw["evo2_variant_id"]
        if v not in idpos: raise ValueError(f"Unknown variant {v}")
        split=raw["split"]
        if split not in SPLITS: raise ValueError(f"Unexpected split {split}")
        pop=raw["population"]; cut=int(raw["cutoff_generation"]); tgt=int(raw["target_generation"])
        q=float(raw["target_frequency"]); x=float(raw["cutoff_frequency"])
        if not (0<=q<=1 and 0<=x<=1): raise ValueError("Frequency out of range")
        z=ann[v]
        parsed.append({"population":pop,"split":split,"cutoff":cut,"target":tgt,"fold":(pop,cut,tgt),"p":x,"q":q,
                       "trend":float(raw["trend_per_10k"]),"variant":v,"z":np.asarray([float(z[k]) for k in ANN_NUMERIC]),
                       "genes":[g for g in z.get("gene_ids","").split(";") if g]})
    rng=np.random.default_rng(a.projection_seed)
    projection=rng.normal(0,1/math.sqrt(a.projection_dim),(matrix.shape[1],a.projection_dim)).astype(np.float32)
    projected=np.asarray(matrix@projection,dtype=np.float64)
    for r in parsed:r["evo"]=projected[idpos[r["variant"]]]
    populations=sorted({r["population"] for r in parsed}); poprows=[]; foldrows=[]; selections=[]
    models=("history_only","history_plus_evo2","history_plus_annotation","history_plus_evo2_annotation")
    for held in populations:
        tr=[r for r in parsed if r["population"]!=held and r["split"]=="TRAIN_CANDIDATE"]
        ca=[r for r in parsed if r["population"]!=held and r["split"]=="CALIBRATION_CANDIDATE"]
        te=[r for r in parsed if r["population"]==held and r["split"]=="CONFIRMATION_CANDIDATE"]
        if not tr or not ca or not te:raise ValueError(f"Missing split for held-out population {held}")
        hb=fit_history(tr); hblend=calibrate(ca,hist_pred(ca,hb)); htest=np.clip((1-hblend)*np.array([r["p"] for r in te])+hblend*hist_pred(te,hb),0,1)
        # Gene indicators are selected by training occurrence only, then frozen for calibration/test.
        gc=Counter(g for r in tr for g in r["genes"])
        topgenes=[g for g,_ in sorted(gc.items(),key=lambda kv:(-kv[1],kv[0]))[:32]]
        annfun=lambda r:np.concatenate([r["z"],np.asarray([float(g in r["genes"]) for g in topgenes])])
        def design(rows,include_evo,include_ann):
            cols=[np.asarray([[r["p"],r["trend"]] for r in rows])]
            if include_ann:cols.append(np.vstack([annfun(r) for r in rows]))
            if include_evo:cols.append(np.vstack([r["evo"] for r in rows]))
            return np.column_stack(cols)
        fitted={}; selections_for_pop={}
        testpred={"history_only":htest}
        for name,inc_evo,inc_ann in (("history_plus_evo2",True,False),("history_plus_annotation",False,True),("history_plus_evo2_annotation",True,True)):
            tx=design(tr,inc_evo,inc_ann); cx=design(ca,inc_evo,inc_ann); vx=design(te,inc_evo,inc_ann)
            txs,cxs=standardize(tx,cx,weights(tr)); _,vxs=standardize(tx,vx,weights(tr))
            y=np.asarray([r["q"] for r in tr]); w=weights(tr); candidates=[]
            for alpha in ALPHAS:
                coef=fit_ridge(txs,y,w,alpha); cr=ridge_pred(cxs,coef)
                for blend in BLENDS:
                    pred=np.clip((1-blend)*np.array([r["p"] for r in ca])+blend*cr,0,1)
                    mm,_=macro(ca,pred); candidates.append((mm[2],alpha,blend,coef))
            best=min(candidates,key=lambda t:(t[0],t[1],t[2])); _,alpha,blend,coef=best
            vr=ridge_pred(vxs,coef); testpred[name]=np.clip((1-blend)*np.array([r["p"] for r in te])+blend*vr,0,1)
            selections_for_pop[name]={"alpha":alpha,"blend":blend,"calibration_log_loss":best[0]}
        bymodel={}; foldvals=defaultdict(list)
        for name,pred in testpred.items():
            vals=pred_score(te,pred)
            for r,v in zip(te,vals):foldvals[(name,r["fold"])].append(v)
        for (name,fold),vals in foldvals.items():
            arr=np.mean(vals,axis=0); foldrows.append({"heldout_population":held,"population":fold[0],"cutoff_generation":fold[1],"target_generation":fold[2],"model":name,"n_site_allele_rows":len(vals),**dict(zip(METRICS,map(float,arr)))})
            bymodel.setdefault(name,[]).append(arr)
        means={m:np.mean(bymodel[m],axis=0) for m in models}
        poprows.append({"heldout_population":held,**{f"{m}_{metric}":float(means[m][i]) for m in models for i,metric in enumerate(METRICS)}})
        selections.append({"heldout_population":held,"n_top_gene_features":len(topgenes),"top_gene_ids":";".join(topgenes),
                           "history_blend":hblend,**{f"{m}_{k}":v for m,d in selections_for_pop.items() for k,v in d.items()}})
    comparisons=[]
    for metric in METRICS:
        for left,right in (("history_plus_annotation","history_only"),("history_plus_evo2","history_only"),
                           ("history_plus_evo2_annotation","history_only"),("history_plus_evo2_annotation","history_plus_evo2")):
            diffs=[r[f"{left}_{metric}"]-r[f"{right}_{metric}"] for r in poprows]
            comparisons.append({"comparison":f"{left}_minus_{right}","metric":metric,"mean_paired_population_delta":mean(diffs),
                                "population_cluster_bootstrap_95pct_ci":json.dumps(bootstrap_ci(diffs,88211+len(comparisons))),
                                "n_population_clusters":len(diffs),"negative_favors_left":True})
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"outer_population_metrics.csv",poprows); write_csv(out/"outer_fold_metrics.csv",foldrows); write_csv(out/"outer_model_selections.csv",selections); write_csv(out/"paired_deltas.csv",comparisons)
    report={"status":"EXPLORATORY_REL606_ANNOTATION_FEATURE_ABLATION","validation":"nested leave-one-population-out; train/calibration on other populations; score held-out confirmation rows",
            "models":list(models),"annotation_features":list(ANN_NUMERIC)+["up to 32 gene indicators selected by training occurrence only"],
            "primary_selection_metric":"population-macro target-clone log loss","n_populations":len(populations),"n_rows":len(parsed),"n_confirmation_folds":len({r["fold"] for r in parsed if r["split"]=="CONFIRMATION_CANDIDATE"}),
            "caveats":["Exploratory because confirmation results were previously viewed.","Only 12 population clusters.","Only low-dimensional consequences and training-selected common gene indicators are added; no population identity is used.","Evo2 stays frozen; existing embeddings are reused."],
            "sha256":{"forecast_rows":sha(fp),"variant_index":sha(ip),"embeddings":sha(ep),"annotations":sha(a.annotations)},
            "outputs":["outer_population_metrics.csv","outer_fold_metrics.csv","outer_model_selections.csv","paired_deltas.csv"]}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()
