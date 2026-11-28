#!/usr/bin/env python3
"""Nested population-LOPO comparison for variable-horizon LTEE forecasts.

Compare persistence, a history+horizon fractional-logistic ridge head, and the
matched head augmented with frozen Nucleotide Transformer v2 variant embeddings. The forecast horizon
is variable and enters as h=(target-cutoff)/10k plus interactions with cutoff
frequency and historical trend. Evo2 is not fine-tuned and is not given time.
"""
import argparse, csv, hashlib, json, math, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

SPLITS={"TRAIN_CANDIDATE","CALIBRATION_CANDIDATE","CONFIRMATION_CANDIDATE"}
METRICS=("frequency_mae","target_clone_brier","target_clone_log_loss")
ALPHAS=(0.1,1.0,10.0,100.0)
BLENDS=(0.0,0.25,0.5,0.75,1.0)
EPS=1e-6

def read_csv(p):
    with p.open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    if not rows: p.write_text("",encoding="utf-8");return
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction="ignore");w.writeheader();w.writerows(rows)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-35,35)))
def row_weights(rows):
    folds=defaultdict(set);counts=Counter()
    for r in rows:folds[r["population"]].add(r["fold"]);counts[r["fold"]]+=1
    n_pop=len(folds)
    return np.asarray([1/n_pop/len(folds[r["population"]])/counts[r["fold"]] for r in rows],float)
def standardize(train_x,other_x,rows):
    w=row_weights(rows);mu=np.sum(train_x*w[:,None],axis=0)
    sd=np.sqrt(np.maximum(np.sum((train_x-mu)**2*w[:,None],axis=0),1e-12))
    return (train_x-mu)/sd,(other_x-mu)/sd
def fit_logistic(x,y,w,alpha,max_iter=200,tol=1e-8):
    xx=np.column_stack((np.ones(len(x)),x));b=np.zeros(xx.shape[1]);pen=np.ones(xx.shape[1]);pen[0]=0
    def objective(v):return float(np.sum(w*(np.logaddexp(0,xx@v)-y*(xx@v)))+.5*alpha*np.sum((pen*v)**2))
    old=objective(b)
    for _ in range(max_iter):
        z=xx@b;p=sigmoid(z);ww=w*p*(1-p)
        grad=xx.T@(w*(p-y))+alpha*pen*b
        hess=xx.T@(ww[:,None]*xx)+alpha*np.diag(pen)+1e-9*np.eye(xx.shape[1])
        step=np.linalg.solve(hess,grad);rate=1.0
        while rate>1e-7:
            cand=b-rate*step;val=objective(cand)
            if val<=old:break
            rate*=.5
        if rate<=1e-7:break
        b=cand
        if abs(old-val)<tol:break
        old=val
    return b
def predict(x,b):return sigmoid(np.column_stack((np.ones(len(x)),x))@b)
def scores(rows,pred):
    ans=[]
    for r,p in zip(rows,pred):
        p=float(np.clip(p,EPS,1-EPS));q=r["q"]
        ans.append((abs(p-q),q*(1-p)**2+(1-q)*p**2,-q*math.log(p)-(1-q)*math.log(1-p)))
    return np.asarray(ans)
def macro_score(rows,pred,metric_index=2):
    by_fold=defaultdict(list)
    for r,v in zip(rows,scores(rows,pred)[:,metric_index]):by_fold[r["fold"]].append(float(v))
    by_pop=defaultdict(list)
    for (p,_,_),v in by_fold.items():by_pop[p].append(float(np.mean(v)))
    return float(np.mean([np.mean(v) for v in by_pop.values()])) if by_pop else float("inf")
def population_metric(rows,pred,metric_index):
    vals=scores(rows,pred)[:,metric_index];by_fold=defaultdict(list)
    for r,v in zip(rows,vals):
        fold=(r["population"],int(r["cutoff_generation"]),int(r["target_generation"]))
        by_fold[fold].append(float(v))
    by_pop=defaultdict(list)
    for (p,_,_),v in by_fold.items():by_pop[p].append(float(np.mean(v)))
    return {p:float(np.mean(v)) for p,v in by_pop.items()}
def bootstrap_ci(vals,seed,reps):
    vals=list(vals)
    if len(vals)<2:return [None,None]
    rng=random.Random(seed);draws=sorted(np.mean([rng.choice(vals) for _ in vals]) for _ in range(reps))
    return [float(draws[int(.025*(reps-1))]),float(draws[int(.975*(reps-1))])]
def features(rows,variant_vectors,projection):
    base=[];evo=[]
    for r in rows:
        p=r["p"];t=r["trend"];h=r["horizon_generations"]/10000.0
        base.append([p,t,h,p*h,t*h])
        evo.append(variant_vectors[r["variant"]]@projection)
    return np.asarray(base,float),np.asarray(evo,float)
def choose_head(train,cal,include_evo,all_vectors,projection):
    tx0,tevo=features(train,all_vectors,projection);cx0,cevo=features(cal,all_vectors,projection)
    tx=np.column_stack((tx0,tevo)) if include_evo else tx0
    cx=np.column_stack((cx0,cevo)) if include_evo else cx0
    tx,cx=standardize(tx,cx,train)
    y=np.asarray([r["q"] for r in train]);w=row_weights(train);best=None
    for alpha in ALPHAS:
        coef=fit_logistic(tx,y,w,alpha);raw=predict(cx,coef)
        for blend in BLENDS:
            pred=np.clip((1-blend)*np.asarray([r["p"] for r in cal])+blend*raw,0,1)
            ll=macro_score(cal,pred,2)
            candidate=(ll,alpha,blend,coef)
            if best is None or candidate[:3]<best[:3]:best=candidate
    return best
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir",type=Path,required=True,help="C7M-style bundle made from variable-horizon C7K rows")
    ap.add_argument("--embeddings-dir",type=Path,required=True,help="Nucleotide Transformer v2 embedding output")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--projection-dim",type=int,default=16);ap.add_argument("--projection-seed",type=int,default=20261118)
    ap.add_argument("--bootstrap-replicates",type=int,default=10000)
    a=ap.parse_args();inp=a.input_dir;emb=a.embeddings_dir;out=a.output
    rows_path=inp/"forecast_rows.csv";index_path=emb/"embedded_variant_index.csv";matrix_path=emb/"variant_embedding_delta.npy"
    for p in (rows_path,index_path,matrix_path):
        if not p.is_file():raise FileNotFoundError(p)
    if out.exists() and any(out.iterdir()):raise ValueError(f"Output directory must be empty or absent: {out}")
    raw=read_csv(rows_path);idx=read_csv(index_path);matrix=np.load(matrix_path,mmap_mode="r")
    if not raw or not idx:raise ValueError("Empty feature rows or embedding index")
    required={"population","split","cutoff_generation","target_generation","sequence_id","position_1based","cutoff_allele","cutoff_frequency","target_frequency","trend_per_10k","evo2_variant_id"}
    missing=required-set(raw[0])
    if missing:raise ValueError(f"forecast_rows missing {sorted(missing)}")
    ids=[r["variant_id"].strip() for r in idx]
    if len(ids)!=len(set(ids)):raise ValueError("Duplicate embedding variant IDs")
    if matrix.ndim!=2 or matrix.shape[0]!=len(ids):raise ValueError("Embedding matrix/index shape mismatch")
    if a.projection_dim<1 or a.projection_dim>matrix.shape[1]:raise ValueError("Invalid projection dimension")
    vec={v:np.asarray(matrix[i],dtype=np.float64) for i,v in enumerate(ids)}
    parsed=[];seen=set()
    for line,r in enumerate(raw,2):
        pop=r["population"].strip();split=r["split"].strip();cut=int(r["cutoff_generation"]);target=int(r["target_generation"]);vid=r["evo2_variant_id"].strip()
        if split not in SPLITS:raise ValueError(f"Unknown split {split!r} at row {line}")
        if vid not in vec:raise ValueError(f"No embedding for variant {vid} at row {line}")
        key=(pop,cut,target,vid)
        if key in seen:raise ValueError(f"Duplicate forecast row {key}")
        seen.add(key);h=target-cut
        if h<=0:raise ValueError(f"Non-forward horizon at row {line}")
        q=float(r["target_frequency"]);p=float(r["cutoff_frequency"]);trend=float(r["trend_per_10k"])
        if not (0<=q<=1 and 0<=p<=1):raise ValueError(f"Frequency outside [0,1] at row {line}")
        parsed.append({"population":pop,"split":split,"cutoff_generation":cut,"target_generation":target,"horizon_generations":h,"variant":vid,"q":q,"p":p,"trend":trend,"fold":(pop,cut,target),"n_target_clones":int(r.get("n_target_clones",0) or 0)})
    if len({r["population"] for r in parsed})<4:raise ValueError("Too few populations for nested population holdout")
    rng=np.random.default_rng(a.projection_seed);projection=rng.normal(0,1/math.sqrt(a.projection_dim),(matrix.shape[1],a.projection_dim))
    populations=sorted({r["population"] for r in parsed});heldout=[];heldout_by_key={};selection=[];outer=[]
    for held in populations:
        train=[r for r in parsed if r["population"]!=held and r["split"]=="TRAIN_CANDIDATE"]
        cal=[r for r in parsed if r["population"]!=held and r["split"]=="CALIBRATION_CANDIDATE"]
        test=[r for r in parsed if r["population"]==held and r["split"]=="CONFIRMATION_CANDIDATE"]
        if not train or not cal or not test:raise ValueError(f"Missing train/cal/test data for heldout population {held}: {len(train)}/{len(cal)}/{len(test)}")
        selected={}
        for label,use_evo in (("history_horizon",False),("nt500m_history_horizon",True)):
            ll,alpha,blend,coef=choose_head(train,cal,use_evo,vec,projection);selected[label]=(alpha,blend)
            x0,ze=features(test,vec,projection);xx=np.column_stack((x0,ze)) if use_evo else x0
            tx0,zte=features(train,vec,projection);tx=np.column_stack((tx0,zte)) if use_evo else tx0
            tx,xx=standardize(tx,xx,train);raw_pred=predict(xx,coef)
            pred=np.clip((1-blend)*np.asarray([r["p"] for r in test])+blend*raw_pred,0,1)
            for r,prediction in zip(test,pred):
                # Store one shared test row once below; prediction columns are keyed by head.
                out_key=(r["population"],r["cutoff_generation"],r["target_generation"],r["variant"])
                existing=heldout_by_key.get(out_key)
                if existing is None:
                    existing={"population":r["population"],"split":r["split"],"cutoff_generation":r["cutoff_generation"],"target_generation":r["target_generation"],"horizon_generations":r["horizon_generations"],"variant_id":r["variant"],"q":r["q"],"p":r["p"],"n_target_clones":r["n_target_clones"],"pred_persistence":r["p"]};heldout.append(existing);heldout_by_key[out_key]=existing
                existing[f"pred_{label}"]=float(prediction)
            selection.append({"heldout_population":held,"model":label,"selected_alpha":alpha,"selected_persistence_blend":blend,"calibration_macro_log_loss":ll,"n_train_rows":len(train),"n_calibration_rows":len(cal),"n_test_rows":len(test)})
        # Preserve per-population score rows and horizon-bin diagnostic later.
    model_names=("persistence","history_horizon","nt500m_history_horizon")
    metric_names=METRICS;pop_scores={m:{metric:{} for metric in metric_names} for m in model_names}
    for model in model_names:
        pred_field=f"pred_{model}" if model!="persistence" else "pred_persistence"
        pred=np.asarray([r[pred_field] for r in heldout])
        for mi,metric in enumerate(metric_names):
            pm=population_metric(heldout,pred,mi)
            for pop,v in pm.items():pop_scores[model][metric][pop]=v
            outer.extend({"population":pop,"model":model,"metric":metric,"score":value} for pop,value in pm.items())
    metric_rows=[]
    for model in model_names:
        for metric in metric_names:
            vals=list(pop_scores[model][metric].values())
            metric_rows.append({"model":model,"metric":metric,"mean_over_heldout_populations":float(np.mean(vals)),"population_cluster_bootstrap_95pct_ci":json.dumps(bootstrap_ci(vals,4010+len(metric_rows),a.bootstrap_replicates)),"n_population_clusters":len(vals)})
    delta_rows=[]
    for left,right in (("history_horizon","persistence"),("nt500m_history_horizon","history_horizon"),("nt500m_history_horizon","persistence")):
        for metric in metric_names:
            lp=pop_scores[left][metric];rp=pop_scores[right][metric];common=sorted(set(lp)&set(rp));ds=[lp[p]-rp[p] for p in common]
            delta_rows.append({"comparison":f"{left}_minus_{right}","metric":metric,"mean_paired_population_delta":float(np.mean(ds)),"population_cluster_bootstrap_95pct_ci":json.dumps(bootstrap_ci(ds,7110+len(delta_rows),a.bootstrap_replicates)),"n_population_clusters":len(ds),"negative_favors_left":True})
    horizon_rows=[]
    horizons=sorted({r["horizon_generations"] for r in heldout})
    for h in horizons:
        subset=[r for r in heldout if r["horizon_generations"]==h]
        for model in model_names:
            pf=f"pred_{model}" if model!="persistence" else "pred_persistence"
            for mi,metric in enumerate(metric_names):
                pm=population_metric(subset,np.asarray([r[pf] for r in subset]),mi)
                horizon_rows.append({"horizon_generations":h,"model":model,"metric":metric,"macro_mean_over_populations_with_horizon":float(np.mean(list(pm.values()))) if pm else "","n_rows":len(subset),"n_population_clusters":len(pm)})
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"heldout_predictions.csv",heldout);write_csv(out/"outer_model_selections.csv",selection);write_csv(out/"outer_population_metrics.csv",outer);write_csv(out/"overall_model_metrics.csv",metric_rows);write_csv(out/"paired_population_deltas.csv",delta_rows);write_csv(out/"horizon_stratified_metrics.csv",horizon_rows)
    report={"status":"EXPLORATORY_VARIABLE_HORIZON_NT500M_HISTORY_COMPARISON","representation_model":"InstaDeepAI/nucleotide-transformer-v2-500m-multi-species","representation_parameters":"500M; frozen; final hidden layer; mean token pooling; alternate-minus-reference","forecast_unit":"one forecast from a sampled cutoff snapshot to the immediately next observed snapshot; variable actual horizon, not a generation-by-generation rollout","models":{"persistence":"predict q=p","history_horizon":"fractional-BCE logistic ridge using cutoff frequency, previous-to-cutoff trend, normalized horizon h, p*h, and trend*h","nt500m_history_horizon":"same features plus frozen alternate-minus-reference Nucleotide Transformer v2 variant vector, projected to 16 dimensions"},"validation":"nested leave-one-population-out; train/calibration folds from other 11 populations; only held-out population confirmation folds scored","calibration":"select ridge alpha and persistence blend using population-macro target-clone log loss on calibration folds","n_populations":len(populations),"n_forecast_rows":len(parsed),"n_confirmation_rows":len(heldout),"n_confirmation_folds":len({(r['population'],r['cutoff_generation'],r['target_generation']) for r in heldout}),"horizon_counts_all_rows":{str(h):n for h,n in sorted(Counter(r['horizon_generations'] for r in parsed).items())},"horizon_counts_confirmation_rows":{str(h):n for h,n in sorted(Counter(r['horizon_generations'] for r in heldout).items())},"projection_dim":a.projection_dim,"projection_seed":a.projection_seed,"sha256":{"forecast_rows":sha(rows_path),"embedding_index":sha(index_path),"embedding_matrix":sha(matrix_path)},"outputs":["heldout_predictions.csv","outer_model_selections.csv","outer_population_metrics.csv","overall_model_metrics.csv","paired_population_deltas.csv","horizon_stratified_metrics.csv"],"limitations":["Development evidence: earlier LTEE outcomes have been inspected; not a blind locked test.","Only 12 population clusters and a limited number of confirmation transitions.","Forecasts are at observed snapshots with actual horizons; this does not produce a fully continuous trajectory or perform iterative rollout.","Nucleotide Transformer features use focal-SNP REL606 reference context, not clone-specific local backgrounds.","q is based on a small sampled clone set; frequency resolution is coarse.","The Nucleotide Transformer remains frozen; this tests a light downstream head, not foundation-model fine-tuning."]}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))
if __name__=="__main__":main()
