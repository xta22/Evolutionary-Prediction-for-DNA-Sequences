#!/usr/bin/env python3
"""Compare compact forecast heads on the fixed C7X embeddings with nested LOPO.

Heads: current weighted-MSE ridge, fractional-BCE ridge, additive hinge-spline
ridge, and a small one-hidden-layer tanh MLP. Each is fit with and without the
16 projected Evo2 features. Evo2 embeddings are reused; no GPU inference.
"""
import argparse,csv,hashlib,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np

SPLITS={"TRAIN_CANDIDATE","CALIBRATION_CANDIDATE","CONFIRMATION_CANDIDATE"}
METRICS=("frequency_mae","target_clone_brier","target_clone_log_loss")
ALPHAS=(0.1,1.0,10.0,100.0)
BLENDS=(0.0,0.25,0.5,0.75,1.0)
MLP_DECAYS=(0.001,0.01,0.1)
MLP_SEEDS=(7101,7102,7103)
MLP_STEPS=500

def read_csv(p):
    with p.open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    if not rows:raise ValueError(f"No output rows for {p}")
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def mean(x):return float(np.mean(x)) if len(x) else None
def cluster_ci(values,seed,n=20000):
    a=np.asarray(list(values),dtype=float)
    if len(a)<2:return [None,None]
    rng=np.random.default_rng(seed);d=a[rng.integers(0,len(a),(n,len(a)))].mean(axis=1)
    return [float(np.quantile(d,.025)),float(np.quantile(d,.975))]
def row_weights(rows):
    pops=defaultdict(set);counts=defaultdict(int)
    for r in rows:pops[r["population"]].add(r["fold"]);counts[r["fold"]]+=1
    return np.asarray([1/len(pops)/len(pops[r["population"]])/counts[r["fold"]] for r in rows],dtype=float)
def standardize(train_x,other_x,rows):
    w=row_weights(rows);mu=np.sum(train_x*w[:,None],axis=0)
    sd=np.sqrt(np.maximum(np.sum((train_x-mu)**2*w[:,None],axis=0),1e-12))
    return (train_x-mu)/sd,(other_x-mu)/sd,mu,sd
def sigmoid(x):
    x=np.clip(x,-35,35);return 1/(1+np.exp(-x))
def scores(rows,pred):
    ans=[]
    for r,p in zip(rows,pred):
        p=float(np.clip(p,1e-6,1-1e-6));q=r["q"]
        ans.append((abs(p-q),q*(1-p)**2+(1-q)*p**2,-q*math.log(p)-(1-q)*math.log(1-p)))
    return np.asarray(ans)
def macro_metrics(rows,pred):
    by_fold=defaultdict(list)
    for r,v in zip(rows,scores(rows,pred)):by_fold[r["fold"]].append(v)
    by_pop=defaultdict(list)
    for (p,_,_),v in by_fold.items():by_pop[p].append(np.mean(v,axis=0))
    return np.mean([np.mean(v,axis=0) for v in by_pop.values()],axis=0)
def fit_ridge(x,y,w,alpha):
    xx=np.column_stack((np.ones(len(x)),x));g=xx.T@(w[:,None]*xx);rhs=xx.T@(w*y)
    g[1:,1:]+=alpha*np.eye(g.shape[0]-1)
    return np.linalg.solve(g,rhs)
def ridge_raw(x,b):return np.clip(np.column_stack((np.ones(len(x)),x))@b,0,1)
def logistic_fit(x,y,w,alpha,max_iter=200,tol=1e-8):
    """Weighted fractional-BCE logistic regression with L2 penalty, Newton steps."""
    xx=np.column_stack((np.ones(len(x)),x));b=np.zeros(xx.shape[1]);pen=np.ones(xx.shape[1]);pen[0]=0
    def obj(v):
        z=xx@v
        loss=np.sum(w*(np.logaddexp(0,z)-y*z))+.5*alpha*np.sum((pen*v)**2)
        return float(loss)
    old=obj(b)
    for _ in range(max_iter):
        z=xx@b;p=sigmoid(z);d=w*(p-y);h=w*p*(1-p)
        grad=xx.T@d+alpha*pen*b
        hess=xx.T@(h[:,None]*xx)+alpha*np.diag(pen)+1e-9*np.eye(xx.shape[1])
        step=np.linalg.solve(hess,grad)
        rate=1.0
        while rate>1e-7:
            cand=b-rate*step;val=obj(cand)
            if val<=old:break
            rate*=.5
        if rate<=1e-7:break
        b=cand
        if abs(old-val)<tol:break
        old=val
    return b
def weighted_quantile(x,w,q):
    order=np.argsort(x);xx=np.asarray(x)[order];ww=np.asarray(w)[order]
    c=np.cumsum(ww)/np.sum(ww)
    return float(np.interp(q,c,xx))
def spline_basis(rows,knots=None,w=None):
    p=np.asarray([r["p"] for r in rows]);t=np.asarray([r["trend"] for r in rows])
    if knots is None:
        if w is None:w=np.ones(len(rows))/len(rows)
        kp=[weighted_quantile(p,w,q) for q in (.25,.5,.75)]
        kt=[weighted_quantile(t,w,q) for q in (.25,.5,.75)]
        knots=(kp,kt)
    kp,kt=knots
    # Piecewise-linear additive basis: linear term plus three fixed hinge terms per variable.
    bp=[p]+[np.maximum(p-k,0) for k in kp]
    bt=[t]+[np.maximum(t-k,0) for k in kt]
    return np.column_stack(bp+bt),knots
def mlp_fit(x,y,w,decay,seed,steps=MLP_STEPS):
    rng=np.random.default_rng(seed);n,d=x.shape;h=8
    W1=rng.normal(0,math.sqrt(2/(d+h)),(d,h));b1=np.zeros(h)
    W2=rng.normal(0,math.sqrt(2/(h+1)),(h,1));b2=np.zeros(1)
    params=[W1,b1,W2,b2];m=[np.zeros_like(q) for q in params];v=[np.zeros_like(q) for q in params]
    yy=y[:,None];ww=w[:,None];beta1=.9;beta2=.999;eps=1e-8;lr=.01
    for step in range(1,steps+1):
        H=np.tanh(x@W1+b1);logit=H@W2+b2;pred=sigmoid(logit)
        dz=ww*(pred-yy)
        gW2=H.T@dz+decay*W2;gb2=np.sum(dz,axis=0)
        dh=dz@W2.T;dh*=1-H*H
        gW1=x.T@dh+decay*W1;gb1=np.sum(dh,axis=0)
        grads=[gW1,gb1,gW2,gb2]
        for i,(par,g) in enumerate(zip(params,grads)):
            m[i]=beta1*m[i]+(1-beta1)*g;v[i]=beta2*v[i]+(1-beta2)*(g*g)
            mh=m[i]/(1-beta1**step);vh=v[i]/(1-beta2**step)
            par-=lr*mh/(np.sqrt(vh)+eps)
    return (W1,b1,W2,b2)
def mlp_predict(x,model):
    W1,b1,W2,b2=model
    return sigmoid(np.tanh(x@W1+b1)@W2+b2).ravel()
def select_linear_head(train,cal,tx,cx,head):
    w=row_weights(train);y=np.asarray([r["q"] for r in train]);candidates=[]
    for alpha in ALPHAS:
        coef=logistic_fit(tx,y,w,alpha) if head=="logistic_ridge" else fit_ridge(tx,y,w,alpha)
        raw=sigmoid(np.column_stack((np.ones(len(cx)),cx))@coef) if head=="logistic_ridge" else ridge_raw(cx,coef)
        for blend in BLENDS:
            pred=np.clip((1-blend)*np.asarray([r["p"] for r in cal])+blend*raw,0,1)
            candidates.append((macro_metrics(cal,pred)[2],alpha,blend,coef))
    return min(candidates,key=lambda z:(z[0],z[1],z[2]))
def row_design(rows,include_evo):
    base=np.column_stack(([r["p"] for r in rows],[r["trend"] for r in rows]))
    if not include_evo:return base
    return np.column_stack((base,np.vstack([r["z"] for r in rows])))
def prep_inputs(input_dir,emb_dir,projection_dim,projection_seed):
    rp=input_dir/"forecast_rows.csv";mp=input_dir/"context_map.csv";ep=emb_dir/"variant_embedding_delta.npy";ip=emb_dir/"embedded_variant_index.csv"
    for p in (rp,mp,ep,ip):
        if not p.is_file():raise FileNotFoundError(p)
    rows=[]
    for i,r in enumerate(read_csv(rp)):
        pop=r["population"].strip();cut=int(r["cutoff_generation"]);target=int(r["target_generation"]);split=r["split"].strip()
        if split not in SPLITS:raise ValueError(f"Bad split {split}")
        rows.append({"row_id":i,"population":pop,"split":split,"cutoff":cut,"target":target,"fold":(pop,cut,target),
                     "variant":r["evo2_variant_id"].strip(),"p":float(r["cutoff_frequency"]),"q":float(r["target_frequency"]),"trend":float(r["trend_per_10k"])})
    cmap={}
    for r in read_csv(mp):
        key=(r["population"].strip(),int(r["cutoff_generation"]),int(r["target_generation"]),r["evo2_variant_id"].strip())
        if key in cmap:raise ValueError(f"Duplicate context map key {key}")
        cmap[key]=[v for v in r["context_ids"].split(";") if v]
    idx=read_csv(ip);ids=[r["context_id"] for r in idx]
    if len(ids)!=len(set(ids)):raise ValueError("Duplicate embedded context IDs")
    lookup={v:i for i,v in enumerate(ids)}
    matrix=np.load(ep,mmap_mode="r")
    if matrix.ndim!=2 or matrix.shape[0]!=len(ids):raise ValueError("Embedding shape/index mismatch")
    if projection_dim>matrix.shape[1]:raise ValueError("Projection dimension exceeds embedding dimension")
    rng=np.random.default_rng(projection_seed)
    proj=rng.normal(0,1/math.sqrt(projection_dim),(matrix.shape[1],projection_dim)).astype(np.float32)
    zctx=np.asarray(matrix@proj,dtype=np.float64)
    for r in rows:
        k=(r["population"],r["cutoff"],r["target"],r["variant"])
        if k not in cmap or not cmap[k]:raise ValueError(f"No clone contexts for {k}")
        r["z"]=np.mean(zctx[[lookup[v] for v in cmap[k]]],axis=0)
    return rows,rp,mp,ep,len(ids)
def macro_population_metric(test_rows,pred,metric_i):
    vals=scores(test_rows,pred)[:,metric_i];fold=defaultdict(list)
    for r,v in zip(test_rows,vals):fold[r["fold"]].append(float(v))
    pop=defaultdict(list)
    for (p,_,_),v in fold.items():pop[p].append(float(np.mean(v)))
    return {p:float(np.mean(v)) for p,v in pop.items()}
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir",type=Path,required=True);ap.add_argument("--embeddings-dir",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--projection-dim",type=int,default=16);ap.add_argument("--projection-seed",type=int,default=20261118)
    ap.add_argument("--bootstrap-replicates",type=int,default=20000)
    a=ap.parse_args();out=a.output
    if out.exists() and any(out.iterdir()):raise ValueError(f"Output must be absent or empty: {out}")
    if a.bootstrap_replicates<100:raise ValueError("Need at least 100 bootstrap replicates")
    rows,rows_path,map_path,emb_path,n_contexts=prep_inputs(a.input_dir,a.embeddings_dir,a.projection_dim,a.projection_seed)
    populations=sorted({r["population"] for r in rows})
    model_names=("history_only","ridge_history","ridge_evo2","logistic_history","logistic_evo2","spline_history","spline_evo2","mlp_history","mlp_evo2")
    predictions=[];selections=[]
    for held in populations:
        train=[r for r in rows if r["population"]!=held and r["split"]=="TRAIN_CANDIDATE"]
        cal=[r for r in rows if r["population"]!=held and r["split"]=="CALIBRATION_CANDIDATE"]
        test=[r for r in rows if r["population"]==held and r["split"]=="CONFIRMATION_CANDIDATE"]
        if not train or not cal or not test:raise ValueError(f"Missing train/cal/test rows for {held}")
        pred_by={};sel={"heldout_population":held}
        # Current history-only linear regression + persistence blend.
        hb=fit_ridge(np.column_stack(([r["p"] for r in train],[r["trend"] for r in train])),np.asarray([r["q"] for r in train]),row_weights(train),1e-8)
        hcal_raw=ridge_raw(np.column_stack(([r["p"] for r in cal],[r["trend"] for r in cal])),hb)
        opts=[]
        for blend in BLENDS:
            pc=np.clip((1-blend)*np.asarray([r["p"] for r in cal])+blend*hcal_raw,0,1);opts.append((macro_metrics(cal,pc)[2],blend))
        hll,hblend=min(opts,key=lambda q:(q[0],q[1]))
        htest_raw=ridge_raw(np.column_stack(([r["p"] for r in test],[r["trend"] for r in test])),hb)
        pred_by["history_only"]=np.clip((1-hblend)*np.asarray([r["p"] for r in test])+hblend*htest_raw,0,1)
        sel.update(history_blend=hblend,history_calibration_log_loss=hll)
        for include_evo,tag in ((False,"history"),(True,"evo2")):
            trz=np.vstack([r["z"] for r in train]);caz=np.vstack([r["z"] for r in cal]);tez=np.vstack([r["z"] for r in test])
            trbase=row_design(train,include_evo);cabase=row_design(cal,include_evo);tebase=row_design(test,include_evo)
            # Current ridge MSE head.
            tx,cx,_,_=standardize(trbase,cabase,train);_,vx,_,_=standardize(trbase,tebase,train)
            best=select_linear_head(train,cal,tx,cx,"ridge_mse");ll,alpha,blend,coef=best
            raw=ridge_raw(vx,coef);pred_by[f"ridge_{tag}"]=np.clip((1-blend)*np.asarray([r["p"] for r in test])+blend*raw,0,1)
            sel[f"ridge_{tag}_alpha"]=alpha;sel[f"ridge_{tag}_blend"]=blend;sel[f"ridge_{tag}_cal_logloss"]=ll
            # Logistic ridge trained on fractional clone outcomes with BCE.
            best=select_linear_head(train,cal,tx,cx,"logistic_ridge");ll,alpha,blend,coef=best
            raw=sigmoid(np.column_stack((np.ones(len(vx)),vx))@coef)
            pred_by[f"logistic_{tag}"]=np.clip((1-blend)*np.asarray([r["p"] for r in test])+blend*raw,0,1)
            sel[f"logistic_{tag}_alpha"]=alpha;sel[f"logistic_{tag}_blend"]=blend;sel[f"logistic_{tag}_cal_logloss"]=ll
            # Additive low-df piecewise-linear spline for p and trend; z stays linear.
            w=row_weights(train);trsp,knots=spline_basis(train,w=w);casp,_=spline_basis(cal,knots);tesp,_=spline_basis(test,knots)
            if include_evo:
                trsp=np.column_stack((trsp,trz));casp=np.column_stack((casp,caz));tesp=np.column_stack((tesp,tez))
            txs,cxs,_,_=standardize(trsp,casp,train);_,vxs,_,_=standardize(trsp,tesp,train)
            best=select_linear_head(train,cal,txs,cxs,"ridge_mse");ll,alpha,blend,coef=best
            raw=ridge_raw(vxs,coef);pred_by[f"spline_{tag}"]=np.clip((1-blend)*np.asarray([r["p"] for r in test])+blend*raw,0,1)
            sel[f"spline_{tag}_alpha"]=alpha;sel[f"spline_{tag}_blend"]=blend;sel[f"spline_{tag}_cal_logloss"]=ll
            # Small tanh MLP, BCE objective; ensemble 3 fixed initializations.
            txm,cxm,_,_=standardize(trbase,cabase,train);_,vxm,_,_=standardize(trbase,tebase,train)
            y=np.asarray([r["q"] for r in train]);ww=row_weights(train);mlp_candidates=[]
            for decay in MLP_DECAYS:
                models=[mlp_fit(txm,y,ww,decay,seed) for seed in MLP_SEEDS]
                calraw=np.mean([mlp_predict(cxm,m) for m in models],axis=0)
                for blend in BLENDS:
                    pcal=np.clip((1-blend)*np.asarray([r["p"] for r in cal])+blend*calraw,0,1)
                    mlp_candidates.append((macro_metrics(cal,pcal)[2],decay,blend,models))
            ll,decay,blend,models=min(mlp_candidates,key=lambda v:(v[0],v[1],v[2]))
            raw=np.mean([mlp_predict(vxm,m) for m in models],axis=0)
            pred_by[f"mlp_{tag}"]=np.clip((1-blend)*np.asarray([r["p"] for r in test])+blend*raw,0,1)
            sel[f"mlp_{tag}_decay"]=decay;sel[f"mlp_{tag}_blend"]=blend;sel[f"mlp_{tag}_cal_logloss"]=ll
        for i,r in enumerate(test):
            rec={"population":held,"cutoff_generation":r["cutoff"],"target_generation":r["target"],"variant_id":r["variant"],"q":r["q"],"p":r["p"]}
            rec.update({f"pred_{name}":float(pred_by[name][i]) for name in pred_by});predictions.append(rec)
        selections.append(sel)
    # Metrics are macro-averaged over folds within populations; populations are bootstrap clusters.
    testrows=[]
    bypop=defaultdict(list)
    for r in predictions:
        row={"population":r["population"],"fold":(r["population"],r["cutoff_generation"],r["target_generation"]),"q":r["q"]}
        bypop[r["population"]].append(row);testrows.append(row)
    pop_metrics=[];all_model_metrics=[]
    for model in model_names:
        per_metric={}
        for mi,metric in enumerate(METRICS):
            popvals={}
            for pop in populations:
                rr=[r for r in predictions if r["population"]==pop]
                fake=[{"population":pop,"fold":(pop,r["cutoff_generation"],r["target_generation"]),"q":r["q"]} for r in rr]
                v=scores(fake,[r[f"pred_{model}"] for r in rr])[:,mi]
                fold=defaultdict(list)
                for fr,sv in zip(fake,v):fold[fr["fold"]].append(float(sv))
                popvals[pop]=float(np.mean([np.mean(a) for a in fold.values()]))
            per_metric[metric]=popvals
            all_model_metrics.append({"model":model,"metric":metric,"mean_over_populations":mean(list(popvals.values())),
                                      "population_cluster_bootstrap_95pct_ci":json.dumps(cluster_ci(popvals.values(),90000+len(all_model_metrics),a.bootstrap_replicates)),"n_population_clusters":len(popvals)})
        pop_metrics.append(per_metric)
    comparisons=[]
    pairs=[("ridge_evo2","history_only"),("logistic_evo2","history_only"),("spline_evo2","history_only"),("mlp_evo2","history_only"),
           ("ridge_evo2","ridge_history"),("logistic_evo2","logistic_history"),("spline_evo2","spline_history"),("mlp_evo2","mlp_history"),
           ("logistic_history","ridge_history"),("spline_history","ridge_history"),("mlp_history","ridge_history"),
           ("logistic_evo2","ridge_evo2"),("spline_evo2","ridge_evo2"),("mlp_evo2","ridge_evo2")]
    for metric in METRICS:
        for left,right in pairs:
            lm=next(x for x in all_model_metrics if x["model"]==left and x["metric"]==metric)
            # Reconstruct population values for paired deltas below.
            def get_pop(model,pop):
                rr=[r for r in predictions if r["population"]==pop]
                fake=[{"population":pop,"fold":(pop,r["cutoff_generation"],r["target_generation"]),"q":r["q"]} for r in rr]
                mi=METRICS.index(metric);v=scores(fake,[r[f"pred_{model}"] for r in rr])[:,mi]
                fold=defaultdict(list)
                for fr,sv in zip(fake,v):fold[fr["fold"]].append(float(sv))
                return float(np.mean([np.mean(a) for a in fold.values()]))
            ds=[get_pop(left,p)-get_pop(right,p) for p in populations]
            comparisons.append({"comparison":f"{left}_minus_{right}","metric":metric,"mean_paired_population_delta":mean(ds),
                                "population_cluster_bootstrap_95pct_ci":json.dumps(cluster_ci(ds,99000+len(comparisons),a.bootstrap_replicates)),
                                "n_population_clusters":len(ds),"negative_favors_left":True})
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"heldout_predictions.csv",predictions);write_csv(out/"outer_model_selections.csv",selections)
    write_csv(out/"model_metrics.csv",all_model_metrics);write_csv(out/"paired_deltas.csv",comparisons)
    report={"status":"EXPLORATORY_NESTED_LOPO_PREDICTION_HEAD_BENCHMARK","validation":"leave one population out; train/calibration on other populations; score held-out confirmation folds",
            "heads":{"ridge":"current weighted MSE linear head","logistic":"weighted fractional BCE ridge head","spline":"additive piecewise-linear hinges for p/trend; Evo2 features linear","mlp":"one hidden layer, 8 tanh units, fractional BCE, ensemble of 3 fixed seeds"},
            "feature_sets":"Every candidate head evaluated with p/trend only and p/trend plus C7X 16D Evo2 features.",
            "calibration":"Select alpha/weight decay and persistence blend on calibration population-macro target-clone log loss only.",
            "n_populations":len(populations),"n_confirmation_rows":len(predictions),"n_confirmation_folds":len({(r['population'],r['cutoff_generation'],r['target_generation']) for r in predictions}),
            "n_clone_specific_context_embeddings":n_contexts,"projection_dim":a.projection_dim,"projection_seed":a.projection_seed,
            "limitations":["Only 12 population clusters; intervals are exploratory.","Prior confirmation results were inspected, so this is development evidence, not a blind test.","Fractional BCE treats target frequency q as a fractional Bernoulli outcome; clone sampling counts are not separately modeled.","The additive spline and MLP are deliberately small to limit overfitting."],
            "sha256":{"forecast_rows":sha(rows_path),"context_map":sha(map_path),"embedding_matrix":sha(emb_path)},
            "outputs":["heldout_predictions.csv","outer_model_selections.csv","model_metrics.csv","paired_deltas.csv"]}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))
if __name__=="__main__":main()
