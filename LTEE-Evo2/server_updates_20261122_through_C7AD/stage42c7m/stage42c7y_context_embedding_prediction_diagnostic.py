#!/usr/bin/env python3
"""Compare C7M focal-reference and C7X cutoff-clone-context embeddings/predictions.

No Evo2 inference is performed. This replays the C7M/C7X nested-LOPO ridge
fits and calibration from stored embeddings, then reports representation and
held-out prediction shifts on matched population-time-variant rows.
"""
import argparse, csv, hashlib, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

SPLITS={"TRAIN_CANDIDATE","CALIBRATION_CANDIDATE","CONFIRMATION_CANDIDATE"}
BLENDS=(0.0,0.25,0.5,0.75,1.0)
ALPHAS=(0.1,1.0,10.0,100.0)
METRICS=("frequency_mae","target_clone_brier","target_clone_log_loss")

def read_csv(p):
    with p.open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    if not rows:raise ValueError(f"No rows to write: {p}")
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def mean(x):return float(np.mean(x)) if len(x) else None
def cluster_ci(pop_values,seed,n_boot=20000):
    vals=np.asarray(list(pop_values),dtype=float)
    if len(vals)<2:return [None,None]
    rng=np.random.default_rng(seed)
    draws=vals[rng.integers(0,len(vals),(n_boot,len(vals)))].mean(axis=1)
    return [float(np.quantile(draws,.025)),float(np.quantile(draws,.975))]
def weights(rows):
    folds=defaultdict(set); counts=defaultdict(int)
    for r in rows:folds[r["population"]].add(r["fold"]);counts[r["fold"]]+=1
    return np.asarray([1/len(folds)/len(folds[r["population"]])/counts[r["fold"]] for r in rows])
def standardize(train_x,other_x,train_rows):
    w=weights(train_rows);mu=np.sum(train_x*w[:,None],axis=0)
    sd=np.sqrt(np.maximum(np.sum((train_x-mu)**2*w[:,None],axis=0),1e-12))
    return (train_x-mu)/sd,(other_x-mu)/sd
def fit_ridge(x,y,w,alpha):
    xx=np.column_stack((np.ones(len(x)),x));g=xx.T@(w[:,None]*xx);rhs=xx.T@(w*y)
    g[1:,1:]+=alpha*np.eye(g.shape[0]-1)
    return np.linalg.solve(g,rhs)
def ridge_predict(x,b):return np.clip(np.column_stack((np.ones(len(x)),x))@b,0,1)
def history_fit(rows):
    x=np.column_stack((np.ones(len(rows)),[r["p"] for r in rows],[r["trend"] for r in rows]))
    y=np.asarray([r["q"] for r in rows]);w=weights(rows);g=x.T@(w[:,None]*x)
    g[1,1]+=1e-8;g[2,2]+=1e-8
    return np.linalg.solve(g,x.T@(w*y))
def history_raw(rows,b):
    x=np.column_stack((np.ones(len(rows)),[r["p"] for r in rows],[r["trend"] for r in rows]))
    return np.clip(x@b,0,1)
def scores(rows,pred):
    out=[]
    for r,p in zip(rows,pred):
        p=float(np.clip(p,1e-6,1-1e-6));q=r["q"]
        out.append((abs(p-q),q*(1-p)**2+(1-q)*p**2,-q*math.log(p)-(1-q)*math.log(1-p)))
    return np.asarray(out)
def macro_ll(rows,pred):
    fold=defaultdict(list)
    for r,s in zip(rows,scores(rows,pred)):fold[r["fold"]].append(s)
    pop=defaultdict(list)
    for (p,_,_),v in fold.items():pop[p].append(np.mean(v,axis=0))
    return float(np.mean([np.mean(v,axis=0)[2] for v in pop.values()]))
def select_model(train,cal,train_z,cal_z):
    tx=np.column_stack(([r["p"] for r in train],[r["trend"] for r in train],train_z))
    cx=np.column_stack(([r["p"] for r in cal],[r["trend"] for r in cal],cal_z))
    txs,cxs=standardize(tx,cx,train);y=np.asarray([r["q"] for r in train]);w=weights(train)
    candidates=[]
    for alpha in ALPHAS:
        coef=fit_ridge(txs,y,w,alpha);raw=ridge_predict(cxs,coef)
        for blend in BLENDS:
            pred=np.clip((1-blend)*np.asarray([r["p"] for r in cal])+blend*raw,0,1)
            candidates.append((macro_ll(cal,pred),alpha,blend,coef))
    return min(candidates,key=lambda x:(x[0],x[1],x[2]))
def make_base_rows(path):
    raw=read_csv(path);out=[]
    req={"evo2_variant_id","population","split","cutoff_generation","target_generation","cutoff_frequency","target_frequency","trend_per_10k"}
    if not raw or req-set(raw[0]):raise ValueError(f"Invalid forecast file {path}")
    for i,r in enumerate(raw):
        pop=r["population"].strip();cut=int(r["cutoff_generation"]);tgt=int(r["target_generation"])
        split=r["split"].strip()
        if split not in SPLITS:raise ValueError(f"Unexpected split: {split}")
        out.append({"row_id":i,"key":(pop,cut,tgt,r["evo2_variant_id"].strip()),"population":pop,
                    "split":split,"cutoff":cut,"target":tgt,"fold":(pop,cut,tgt),"variant":r["evo2_variant_id"].strip(),
                    "p":float(r["cutoff_frequency"]),"q":float(r["target_frequency"]),"trend":float(r["trend_per_10k"])})
    return out
def read_c7m(input_dir,embed_dir,projection):
    rows=make_base_rows(input_dir/"forecast_rows.csv")
    idx=read_csv(input_dir/"variant_index.csv");eidx=read_csv(embed_dir/"embedded_variant_index.csv")
    ids=[r["variant_id"] for r in idx]
    if ids != [r["variant_id"] for r in eidx]:raise ValueError("C7M embedding index/order mismatch")
    raw=np.load(embed_dir/"variant_embedding_delta.npy",mmap_mode="r")
    if raw.ndim!=2 or raw.shape[0]!=len(ids):raise ValueError("C7M embedding matrix/index mismatch")
    z=np.asarray(raw@projection,dtype=np.float64)
    lookup={v:i for i,v in enumerate(ids)}
    for r in rows:
        if r["variant"] not in lookup:raise ValueError(f"C7M missing variant {r['variant']}")
        r["z"]=z[lookup[r["variant"]]]
    return rows,raw
def read_c7x(input_dir,embed_dir,projection):
    rows=make_base_rows(input_dir/"forecast_rows.csv")
    mp=read_csv(input_dir/"context_map.csv");idx=read_csv(embed_dir/"embedded_variant_index.csv")
    ids=[r["context_id"] for r in idx]
    if len(set(ids))!=len(ids):raise ValueError("Duplicate C7X embedded context IDs")
    raw=np.load(embed_dir/"variant_embedding_delta.npy",mmap_mode="r")
    if raw.ndim!=2 or raw.shape[0]!=len(ids):raise ValueError("C7X embedding matrix/index mismatch")
    z=np.asarray(raw@projection,dtype=np.float64);lookup={v:i for i,v in enumerate(ids)}
    mlookup={}
    for r in mp:
        k=(r["population"].strip(),int(r["cutoff_generation"]),int(r["target_generation"]),r["evo2_variant_id"].strip())
        cids=[v for v in r["context_ids"].split(";") if v]
        if k in mlookup or not cids or any(v not in lookup for v in cids):raise ValueError(f"Bad C7X context map row {k}")
        mlookup[k]=np.mean(z[[lookup[v] for v in cids]],axis=0)
    for r in rows:
        if r["key"] not in mlookup:raise ValueError(f"C7X has no contexts for {r['key']}")
        r["z"]=mlookup[r["key"]]
    return rows,raw
def population_means(rows,values):
    fold=defaultdict(list)
    for r,v in zip(rows,values):fold[r["fold"]].append(v)
    pop=defaultdict(list)
    for (p,_,_),v in fold.items():pop[p].append(float(np.mean(v)))
    return {p:float(np.mean(v)) for p,v in pop.items()}
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--c7m-input",type=Path,required=True);ap.add_argument("--c7m-embeddings",type=Path,required=True)
    ap.add_argument("--c7x-input",type=Path,required=True);ap.add_argument("--c7x-embeddings",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--projection-dim",type=int,default=16)
    ap.add_argument("--projection-seed",type=int,default=20261118);ap.add_argument("--bootstrap-replicates",type=int,default=20000)
    a=ap.parse_args();out=a.output
    if out.exists() and any(out.iterdir()):raise ValueError(f"Output directory must be absent or empty: {out}")
    if a.bootstrap_replicates<100 or a.projection_dim<1:raise ValueError("Invalid projection/bootstrap setting")
    pm=a.c7m_embeddings/"variant_embedding_delta.npy";px=a.c7x_embeddings/"variant_embedding_delta.npy"
    mm=np.load(pm,mmap_mode="r");mx=np.load(px,mmap_mode="r")
    if mm.ndim!=2 or mx.ndim!=2 or mm.shape[1]!=mx.shape[1]:raise ValueError("C7M/C7X embedding dimensions differ")
    rng=np.random.default_rng(a.projection_seed)
    proj=rng.normal(0.0,1.0/math.sqrt(a.projection_dim),(mm.shape[1],a.projection_dim)).astype(np.float32)
    c7m_rows,_=read_c7m(a.c7m_input,a.c7m_embeddings,proj)
    c7x_rows,_=read_c7x(a.c7x_input,a.c7x_embeddings,proj)
    if len(c7m_rows)!=len(c7x_rows):raise ValueError("C7M/C7X forecast row counts differ")
    for m,x in zip(c7m_rows,c7x_rows):
        if m["key"]!=x["key"] or m["split"]!=x["split"] or abs(m["p"]-x["p"])>1e-12 or abs(m["q"]-x["q"])>1e-12:
            raise ValueError("C7M/C7X forecast rows are not aligned")
    del mm,mx

    rep=[]
    for m,x in zip(c7m_rows,c7x_rows):
        zm,zx=m["z"],x["z"];delta=zx-zm
        nm=float(np.linalg.norm(zm));nx=float(np.linalg.norm(zx));nd=float(np.linalg.norm(delta))
        cos=float(np.dot(zm,zx)/(nm*nx)) if nm>0 and nx>0 else float("nan")
        rep.append({"population":m["population"],"fold":m["fold"],"cosine_similarity":cos,
                    "projected_l2_shift":nd,"relative_l2_shift":nd/max(nm,1e-12)})
    rep_by_pop={}
    for metric in ("cosine_similarity","projected_l2_shift","relative_l2_shift"):
        vals=population_means(rep,[r[metric] for r in rep])
        rep_by_pop[metric]=vals

    populations=sorted({r["population"] for r in c7m_rows})
    pred_rows=[];selection=[]
    for held in populations:
        tr=[r for r in c7m_rows if r["population"]!=held and r["split"]=="TRAIN_CANDIDATE"]
        ca=[r for r in c7m_rows if r["population"]!=held and r["split"]=="CALIBRATION_CANDIDATE"]
        te_m=[r for r in c7m_rows if r["population"]==held and r["split"]=="CONFIRMATION_CANDIDATE"]
        te_x=[r for r in c7x_rows if r["population"]==held and r["split"]=="CONFIRMATION_CANDIDATE"]
        if not tr or not ca or not te_m or len(te_m)!=len(te_x):raise ValueError(f"Missing/misaligned split for {held}")
        hb=history_fit(tr);hcal_raw=history_raw(ca,hb);hchoices=[]
        for blend in BLENDS:
            hp=np.clip((1-blend)*np.asarray([r["p"] for r in ca])+blend*hcal_raw,0,1)
            hchoices.append((macro_ll(ca,hp),blend))
        hll,hblend=min(hchoices,key=lambda x:(x[0],x[1]))
        hist=np.clip((1-hblend)*np.asarray([r["p"] for r in te_m])+hblend*history_raw(te_m,hb),0,1)
        model_preds={}; choices={}
        for label,train_rows,cal_rows,test_rows in (("c7m",tr,ca,te_m),("c7x",tr,ca,te_x)):
            ztr=np.vstack([r["z"] for r in train_rows]);zca=np.vstack([r["z"] for r in cal_rows]);zte=np.vstack([r["z"] for r in test_rows])
            best_ll,alpha,blend,coef=select_model(train_rows,cal_rows,ztr,zca)
            tx=np.column_stack(([r["p"] for r in train_rows],[r["trend"] for r in train_rows],ztr))
            vx=np.column_stack(([r["p"] for r in test_rows],[r["trend"] for r in test_rows],zte))
            txs,vxs=standardize(tx,vx,train_rows);raw=ridge_predict(vxs,coef)
            model_preds[label]=np.clip((1-blend)*np.asarray([r["p"] for r in test_rows])+blend*raw,0,1)
            choices[label]=(alpha,blend,best_ll)
        for i,(m,x) in enumerate(zip(te_m,te_x)):
            pred_rows.append({"population":held,"cutoff_generation":m["cutoff"],"target_generation":m["target"],
                              "variant_id":m["variant"],"cutoff_frequency":m["p"],"target_frequency":m["q"],
                              "history_only_prediction":float(hist[i]),"c7m_prediction":float(model_preds["c7m"][i]),
                              "c7x_prediction":float(model_preds["c7x"][i]),
                              "c7x_minus_c7m":float(model_preds["c7x"][i]-model_preds["c7m"][i]),
                              "abs_c7x_minus_c7m":float(abs(model_preds["c7x"][i]-model_preds["c7m"][i])),
                              "c7m_minus_history":float(model_preds["c7m"][i]-hist[i]),
                              "abs_c7m_minus_history":float(abs(model_preds["c7m"][i]-hist[i])),
                              "c7x_minus_history":float(model_preds["c7x"][i]-hist[i]),
                              "abs_c7x_minus_history":float(abs(model_preds["c7x"][i]-hist[i]))})
        selection.append({"heldout_population":held,"history_blend":hblend,"history_calibration_log_loss":hll,
                          "c7m_alpha":choices["c7m"][0],"c7m_blend":choices["c7m"][1],"c7m_calibration_log_loss":choices["c7m"][2],
                          "c7x_alpha":choices["c7x"][0],"c7x_blend":choices["c7x"][1],"c7x_calibration_log_loss":choices["c7x"][2]})

    pred_lookup={};
    for r in pred_rows:pred_lookup.setdefault(r["population"],[]).append(r)
    metric_by_pop={};
    for model,col in (("history_only","history_only_prediction"),("c7m","c7m_prediction"),("c7x","c7x_prediction")):
        for met_i,metric in enumerate(METRICS):
            per_pop={}
            for pop,rr in pred_lookup.items():
                fake=[{"population":r["population"],"fold":(r["population"],r["cutoff_generation"],r["target_generation"]),"q":r["target_frequency"]} for r in rr]
                vals=scores(fake,[r[col] for r in rr])[:,met_i]
                folds=defaultdict(list)
                for f,v in zip(fake,vals):folds[f["fold"]].append(float(v))
                per_pop[pop]=float(np.mean([np.mean(v) for v in folds.values()]))
            metric_by_pop[(model,metric)]=per_pop
    metrics=[]
    for model in ("history_only","c7m","c7x"):
        for metric in METRICS:
            vals=metric_by_pop[(model,metric)]
            metrics.append({"model":model,"metric":metric,"mean_over_populations":mean(list(vals.values())),
                            "population_cluster_bootstrap_95pct_ci":json.dumps(cluster_ci(vals.values(),55400+len(metrics),a.bootstrap_replicates)),
                            "n_population_clusters":len(vals)})
    deltas=[]
    for metric in METRICS:
        for left,right in (("c7m","history_only"),("c7x","history_only"),("c7x","c7m")):
            lv=metric_by_pop[(left,metric)];rv=metric_by_pop[(right,metric)]
            ds=[lv[p]-rv[p] for p in populations]
            deltas.append({"comparison":f"{left}_minus_{right}","metric":metric,"mean_paired_population_delta":mean(ds),
                           "population_cluster_bootstrap_95pct_ci":json.dumps(cluster_ci(ds,66400+len(deltas),a.bootstrap_replicates)),
                           "n_population_clusters":len(ds),"negative_favors_left":True})
    change_rows=[]
    for pop,rr in pred_lookup.items():
        item={"population":pop}
        for col in ("c7x_minus_c7m","abs_c7x_minus_c7m","c7m_minus_history","abs_c7m_minus_history","c7x_minus_history","abs_c7x_minus_history"):
            fold=defaultdict(list)
            for r in rr:fold[(r["cutoff_generation"],r["target_generation"])].append(r[col])
            item[f"mean_{col}"]=float(np.mean([np.mean(v) for v in fold.values()]))
        change_rows.append(item)
    rep_rows=[]
    for pop in populations:
        rr=[r for r in rep if r["population"]==pop]
        entry={"population":pop,"n_rows":len(rr)}
        for met in ("cosine_similarity","projected_l2_shift","relative_l2_shift"):
            fold=defaultdict(list)
            for r in rr:fold[r["fold"]].append(r[met])
            entry[f"mean_{met}"]=float(np.mean([np.nanmean(v) for v in fold.values()]))
        rep_rows.append(entry)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"embedding_shift_by_population.csv",rep_rows)
    write_csv(out/"prediction_change_by_population.csv",change_rows)
    write_csv(out/"heldout_predictions.csv",pred_rows)
    write_csv(out/"outer_model_selections_replayed.csv",selection)
    write_csv(out/"model_metrics_replayed.csv",metrics)
    write_csv(out/"paired_metric_deltas_replayed.csv",deltas)
    summary={}
    for metric in ("cosine_similarity","projected_l2_shift","relative_l2_shift"):
        vals=list(rep_by_pop[metric].values())
        summary[metric]={"population_macro_mean":mean(vals),"population_cluster_bootstrap_95pct_ci":cluster_ci(vals,77400+len(summary),a.bootstrap_replicates)}
    for col in ("abs_c7x_minus_c7m","abs_c7m_minus_history","abs_c7x_minus_history","c7x_minus_c7m","c7m_minus_history","c7x_minus_history"):
        per={r["population"]:r[f"mean_{col}"] for r in change_rows};vals=list(per.values())
        summary[col]={"population_macro_mean":mean(vals),"population_cluster_bootstrap_95pct_ci":cluster_ci(vals,88400+len(summary),a.bootstrap_replicates)}
    report={"status":"EXPLORATORY_C7M_C7X_EMBEDDING_AND_PREDICTION_DIAGNOSTIC",
            "design":"Same row keys, 16D random projection/seed, nested population LOPO, ridge and calibration grids; no Evo2 inference.",
            "n_rows":len(c7m_rows),"n_confirmation_rows":len(pred_rows),"n_population_clusters":len(populations),
            "projection_dim":a.projection_dim,"projection_seed":a.projection_seed,
            "embedding_change_definition":"Compare shared 16D random-projected C7M focal-reference embedding with C7X mean clone-background embedding for each fold-variant row.",
            "prediction_change_definition":"Re-fit and calibrate C7M and C7X models separately inside each outer LOPO round; compare their held-out predictions and compare each with history-only.",
            "summary":summary,
            "limitations":["Only 12 population clusters; bootstrap intervals are exploratory.","C7X local contexts contain SNPs only within 2,048 bp; no indels/structural variants.","This replays the selected ridge/blend pipeline and does not isolate the causal contribution of Evo2 from p/trend within its model head.","Previously inspected outcomes mean this is development diagnosis, not a blind test."],
            "sha256":{"c7m_forecast_rows":sha(a.c7m_input/"forecast_rows.csv"),"c7x_forecast_rows":sha(a.c7x_input/"forecast_rows.csv"),
                      "c7m_embeddings":sha(pm),"c7x_embeddings":sha(px),"c7x_context_map":sha(a.c7x_input/"context_map.csv")},
            "outputs":["embedding_shift_by_population.csv","prediction_change_by_population.csv","heldout_predictions.csv",
                       "outer_model_selections_replayed.csv","model_metrics_replayed.csv","paired_metric_deltas_replayed.csv"]}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()

