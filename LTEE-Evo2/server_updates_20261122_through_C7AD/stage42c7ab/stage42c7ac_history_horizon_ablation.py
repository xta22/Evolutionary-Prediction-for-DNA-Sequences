#!/usr/bin/env python3
"""Matched nested-LOPO ablation: history features with vs without horizon.

Uses the already prepared variable-horizon forecast_rows.csv. Both arms use
the same folds, train/calibration rows, objective, alpha/blend grids, and held
out confirmation rows. No Evo2 embeddings or GPU are needed.
"""
import argparse,csv,hashlib,json,math,random
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

SPLITS={"TRAIN_CANDIDATE","CALIBRATION_CANDIDATE","CONFIRMATION_CANDIDATE"}
MODELS=("history_no_horizon","history_plus_horizon")
METRICS=("frequency_mae","target_clone_brier","target_clone_log_loss")
ALPHAS=(0.1,1.0,10.0,100.0)
BLENDS=(0.0,0.25,0.5,0.75,1.0)
EPS=1e-6

def read_csv(p):
    with p.open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    if not rows:p.write_text("",encoding="utf-8");return
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction="ignore");w.writeheader();w.writerows(rows)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-35,35)))
def weights(rows):
    pops=defaultdict(set);counts=Counter()
    for r in rows:pops[r["population"]].add(r["fold"]);counts[r["fold"]]+=1
    return np.asarray([1/len(pops)/len(pops[r["population"]])/counts[r["fold"]] for r in rows],float)
def design(rows,with_horizon):
    values=[]
    for r in rows:
        p,t=r["p"],r["trend"]
        if with_horizon:
            h=r["horizon_generations"]/10000.0
            values.append([p,t,h,p*h,t*h])
        else:values.append([p,t])
    return np.asarray(values,float)
def standardize(x,x2,rows):
    w=weights(rows);mu=np.sum(x*w[:,None],axis=0);sd=np.sqrt(np.maximum(np.sum((x-mu)**2*w[:,None],axis=0),1e-12))
    return (x-mu)/sd,(x2-mu)/sd
def fit_logistic(x,y,w,alpha,max_iter=200,tol=1e-8):
    xx=np.column_stack((np.ones(len(x)),x));b=np.zeros(xx.shape[1]);pen=np.ones(xx.shape[1]);pen[0]=0
    def obj(v):
        z=xx@v;return float(np.sum(w*(np.logaddexp(0,z)-y*z))+.5*alpha*np.sum((pen*v)**2))
    old=obj(b)
    for _ in range(max_iter):
        z=xx@b;p=sigmoid(z);ww=w*p*(1-p);grad=xx.T@(w*(p-y))+alpha*pen*b
        hess=xx.T@(ww[:,None]*xx)+alpha*np.diag(pen)+1e-9*np.eye(xx.shape[1]);step=np.linalg.solve(hess,grad);rate=1.0
        while rate>1e-7:
            candidate=b-rate*step;value=obj(candidate)
            if value<=old:break
            rate*=.5
        if rate<=1e-7:break
        b=candidate
        if abs(old-value)<tol:break
        old=value
    return b
def pred_raw(x,b):return sigmoid(np.column_stack((np.ones(len(x)),x))@b)
def score_array(rows,pred):
    ans=[]
    for r,p in zip(rows,pred):
        p=float(np.clip(p,EPS,1-EPS));q=r["q"]
        ans.append((abs(p-q),q*(1-p)**2+(1-q)*p**2,-q*math.log(p)-(1-q)*math.log(1-p)))
    return np.asarray(ans)
def macro_logloss(rows,pred):
    fold=defaultdict(list)
    for r,v in zip(rows,score_array(rows,pred)[:,2]):fold[r["fold"]].append(float(v))
    pop=defaultdict(list)
    for (p,_,_),v in fold.items():pop[p].append(float(np.mean(v)))
    return float(np.mean([np.mean(v) for v in pop.values()]))
def population_metric(rows,pred,mi):
    vals=score_array(rows,pred)[:,mi];fold=defaultdict(list)
    for r,v in zip(rows,vals):
        key=(r["population"],int(r["cutoff_generation"]),int(r["target_generation"]))
        fold[key].append(float(v))
    pop=defaultdict(list)
    for (p,_,_),v in fold.items():pop[p].append(float(np.mean(v)))
    return {p:float(np.mean(v)) for p,v in pop.items()}
def ci(vals,seed,reps):
    vals=list(vals)
    if len(vals)<2:return [None,None]
    rng=random.Random(seed);draws=sorted(float(np.mean([rng.choice(vals) for _ in vals])) for _ in range(reps))
    return [draws[int(.025*(reps-1))],draws[int(.975*(reps-1))]]
def select_fit(train,cal,with_horizon):
    tx0,cx0=design(train,with_horizon),design(cal,with_horizon);tx,cx=standardize(tx0,cx0,train)
    y=np.asarray([r["q"] for r in train]);w=weights(train);best=None
    for alpha in ALPHAS:
        coef=fit_logistic(tx,y,w,alpha);raw=pred_raw(cx,coef)
        for blend in BLENDS:
            calibration_pred=np.clip((1-blend)*np.asarray([r["p"] for r in cal])+blend*raw,0,1)
            ll=macro_logloss(cal,calibration_pred);candidate=(ll,alpha,blend,coef)
            if best is None or candidate[:3]<best[:3]:best=candidate
    return best
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir",type=Path,required=True,help="C7AB input_bundle")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--bootstrap-replicates",type=int,default=10000)
    a=ap.parse_args();source=a.input_dir/"forecast_rows.csv"
    if not source.is_file():raise FileNotFoundError(source)
    if a.output.exists() and any(a.output.iterdir()):raise ValueError(f"Output must be absent or empty: {a.output}")
    raw=read_csv(source)
    required={"population","split","cutoff_generation","target_generation","cutoff_frequency","target_frequency","trend_per_10k"}
    if not raw:raise ValueError("forecast_rows.csv is empty")
    missing=required-set(raw[0])
    if missing:raise ValueError(f"forecast_rows missing columns {sorted(missing)}")
    rows=[];seen=set()
    for line,r in enumerate(raw,2):
        pop=r["population"].strip();split=r["split"].strip();cut=int(r["cutoff_generation"]);target=int(r["target_generation"])
        if split not in SPLITS:raise ValueError(f"Unexpected split {split!r} at row {line}")
        variant_id=r.get("evo2_variant_id","").strip() or f"{r.get('sequence_id','').strip()}:{r.get('position_1based','')}:{r.get('cutoff_allele','').strip()}"
        key=(pop,cut,target,variant_id)
        if key in seen:raise ValueError(f"Duplicate forecast row key {key}")
        seen.add(key);p=float(r["cutoff_frequency"]);q=float(r["target_frequency"]);h=target-cut
        if h<=0 or not(0<=p<=1 and 0<=q<=1):raise ValueError(f"Invalid horizon/frequency at row {line}")
        rows.append({"population":pop,"split":split,"cutoff_generation":cut,"target_generation":target,"horizon_generations":h,"variant_id":variant_id,"p":p,"q":q,"trend":float(r["trend_per_10k"]),"fold":(pop,cut,target)})
    pops=sorted({r["population"] for r in rows})
    if len(pops)<4:raise ValueError("Too few populations for outer leave-one-population-out")
    heldout=[];heldout_by_key={};selections=[]
    for held in pops:
        tr=[r for r in rows if r["population"]!=held and r["split"]=="TRAIN_CANDIDATE"]
        ca=[r for r in rows if r["population"]!=held and r["split"]=="CALIBRATION_CANDIDATE"]
        te=[r for r in rows if r["population"]==held and r["split"]=="CONFIRMATION_CANDIDATE"]
        if not tr or not ca or not te:raise ValueError(f"Missing train/calibration/test rows for {held}: {len(tr)}/{len(ca)}/{len(te)}")
        for name,with_h in (("history_no_horizon",False),("history_plus_horizon",True)):
            ll,alpha,blend,coef=select_fit(tr,ca,with_h)
            tx,xx=standardize(design(tr,with_h),design(te,with_h),tr);raw_pred=pred_raw(xx,coef)
            pp=np.clip((1-blend)*np.asarray([r["p"] for r in te])+blend*raw_pred,0,1)
            for r,prediction in zip(te,pp):
                outkey=(r["population"],r["cutoff_generation"],r["target_generation"],r["variant_id"])
                rec=heldout_by_key.get(outkey)
                if rec is None:
                    rec={"population":r["population"],"cutoff_generation":r["cutoff_generation"],"target_generation":r["target_generation"],"horizon_generations":r["horizon_generations"],"variant_id":r["variant_id"],"p":r["p"],"q":r["q"],"pred_persistence":r["p"]};heldout.append(rec);heldout_by_key[outkey]=rec
                rec[f"pred_{name}"]=float(prediction)
            selections.append({"heldout_population":held,"model":name,"selected_alpha":alpha,"selected_persistence_blend":blend,"calibration_macro_log_loss":ll,"n_train_rows":len(tr),"n_calibration_rows":len(ca),"n_test_rows":len(te)})
    model_fields={"persistence":"pred_persistence","history_no_horizon":"pred_history_no_horizon","history_plus_horizon":"pred_history_plus_horizon"}
    pop_values={m:{metric:{} for metric in METRICS} for m in model_fields};population_rows=[]
    for model,pf in model_fields.items():
        pred=np.asarray([r[pf] for r in heldout])
        for mi,metric in enumerate(METRICS):
            vals=population_metric(heldout,pred,mi)
            for pop,value in vals.items():pop_values[model][metric][pop]=value
            population_rows.extend({"population":pop,"model":model,"metric":metric,"score":value} for pop,value in vals.items())
    overall=[]
    for model in model_fields:
        for metric in METRICS:
            vals=list(pop_values[model][metric].values());overall.append({"model":model,"metric":metric,"mean_over_heldout_populations":float(np.mean(vals)),"population_cluster_bootstrap_95pct_ci":json.dumps(ci(vals,2400+len(overall),a.bootstrap_replicates)),"n_population_clusters":len(vals)})
    deltas=[]
    pairs=(("history_plus_horizon","history_no_horizon"),("history_no_horizon","persistence"),("history_plus_horizon","persistence"))
    for left,right in pairs:
        for metric in METRICS:
            l,r=pop_values[left][metric],pop_values[right][metric];common=sorted(set(l)&set(r));diff=[l[p]-r[p] for p in common]
            deltas.append({"comparison":f"{left}_minus_{right}","metric":metric,"mean_paired_population_delta":float(np.mean(diff)),"population_cluster_bootstrap_95pct_ci":json.dumps(ci(diff,6400+len(deltas),a.bootstrap_replicates)),"n_population_clusters":len(diff),"negative_favors_left":True})
    horizon_rows=[]
    for h in sorted({r["horizon_generations"] for r in heldout}):
        subset=[r for r in heldout if r["horizon_generations"]==h]
        for model,pf in model_fields.items():
            for mi,metric in enumerate(METRICS):
                vals=population_metric(subset,np.asarray([r[pf] for r in subset]),mi)
                horizon_rows.append({"horizon_generations":h,"model":model,"metric":metric,"macro_mean_over_populations_with_horizon":float(np.mean(list(vals.values()))) if vals else "","n_rows":len(subset),"n_population_clusters":len(vals)})
    a.output.mkdir(parents=True,exist_ok=True)
    write_csv(a.output/"heldout_predictions.csv",heldout);write_csv(a.output/"outer_model_selections.csv",selections);write_csv(a.output/"outer_population_metrics.csv",population_rows);write_csv(a.output/"overall_model_metrics.csv",overall);write_csv(a.output/"paired_population_deltas.csv",deltas);write_csv(a.output/"horizon_stratified_metrics.csv",horizon_rows)
    report={"status":"EXPLORATORY_MATCHED_HISTORY_HORIZON_ABLATION","question":"Does providing the actual forecast interval improve the history model, on exactly the same variable-horizon rows and nested population-heldout folds?","features":{"history_no_horizon":["cutoff_frequency","trend_per_10k"],"history_plus_horizon":["cutoff_frequency","trend_per_10k","horizon/10000","cutoff_frequency*horizon","trend_per_10k*horizon"]},"head":"weighted fractional-BCE logistic ridge; alpha and persistence blend selected on calibration population-macro clone log loss","validation":"same temporal split and nested leave-one-population-out as C7AB; test only held-out population confirmation rows","n_rows":len(rows),"n_confirmation_rows":len(heldout),"n_confirmation_folds":len({(r['population'],r['cutoff_generation'],r['target_generation']) for r in heldout}),"n_populations":len(pops),"horizon_counts_confirmation_rows":{str(h):n for h,n in sorted(Counter(r['horizon_generations'] for r in heldout).items())},"input_sha256":sha(source),"outputs":["heldout_predictions.csv","outer_model_selections.csv","outer_population_metrics.csv","overall_model_metrics.csv","paired_population_deltas.csv","horizon_stratified_metrics.csv"],"limitations":["Previously inspected LTEE outcomes mean development evidence, not a blind test.","Only 12 population clusters.","Most confirmation rows are 10,000-generation forecasts; shorter-horizon strata cover very few populations.","This compares snapshot forecasts at observed endpoints; no continuous per-generation rollout."]}
    (a.output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))
if __name__=="__main__":main()
