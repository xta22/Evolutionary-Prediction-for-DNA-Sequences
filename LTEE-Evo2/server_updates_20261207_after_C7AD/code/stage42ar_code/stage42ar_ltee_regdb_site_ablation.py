#!/usr/bin/env python3
"""C7AR: LTEE ablation of broad RegulonDB TF-site overlap annotations.

Model: weighted fractional-BCE ridge logistic head on cutoff frequency, trend,
actual horizon and interactions. Conditions compare no network annotation, true
variant-level TF-site annotation summaries, and shuffled annotation summaries.
This is an exploratory feature test, not a causal mutation-rate analysis.
"""
import argparse, csv, json, os
from collections import defaultdict, Counter
import numpy as np
from scipy.optimize import minimize

NET_FIELDS = [
    'n_site_edges','n_unique_regulators','n_unique_targets',
    'n_activator_edges','n_repressor_edges',
    'n_confidence_C','n_confidence_S','n_confidence_W','n_confidence_unknown',
    'n_type_TF_promoter','n_type_TF_gene','n_type_TF_TU'
]
BASE_FIELDS=['cutoff_frequency','trend_per_10k','horizon_per_10k','cutoff_frequency_x_horizon','trend_x_horizon']
MODELS=['history_only','history_plus_regulondb_site','history_plus_shuffled_site']
EPS=1e-7


def read_csv(path):
    with open(path,newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def write_csv(path, rows, fields=None):
    if fields is None: fields=list(rows[0]) if rows else []
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def variant_id(row):
    return (row.get('evo2_variant_id') or row.get('variant_id') or '').strip()

def make_annotation_map(hit_rows):
    by=defaultdict(list)
    for r in hit_rows: by[r['variant_id'].strip()].append(r)
    out={}
    for vid,rs in by.items():
        regs={x['regulator'].strip() for x in rs if x.get('regulator','').strip()}
        targets={x['target_field'].strip() for x in rs if x.get('target_field','').strip()}
        c=Counter(x.get('confidence_level','').strip().upper() for x in rs)
        typ=Counter(x.get('type','').strip() for x in rs)
        fn=Counter(x.get('function','').strip().lower() for x in rs)
        out[vid]=np.array([
            len(rs),len(regs),len(targets),fn.get('activator',0),fn.get('repressor',0),
            c.get('C',0),c.get('S',0),c.get('W',0),sum(v for k,v in c.items() if k not in {'C','S','W'}),
            typ.get('TF-promoter',0),typ.get('TF-gene',0),typ.get('TF-TU',0)
        ],dtype=float)
    return out

def design_rows(rows, ann_map, shuffled_map):
    X={m:[] for m in MODELS}; meta=[]; y=[]; n=[]; persistence=[]
    missing_ids=set()
    for r in rows:
        vid=variant_id(r)
        if not vid: continue
        try:
            q=float(r['cutoff_frequency']); trend=float(r['trend_per_10k']); target=float(r['target_frequency'])
            h=(float(r['target_generation'])-float(r['cutoff_generation']))/10000.0
            nn=float(r['n_target_clones'])
        except (KeyError,ValueError,TypeError): continue
        if not (0<=q<=1 and 0<=target<=1 and nn>0): continue
        b=np.array([q,trend,h,q*h,trend*h],float)
        v=ann_map.get(vid,np.zeros(len(NET_FIELDS)))
        sv=shuffled_map.get(vid,np.zeros(len(NET_FIELDS)))
        X['history_only'].append(b)
        X['history_plus_regulondb_site'].append(np.r_[b,v])
        X['history_plus_shuffled_site'].append(np.r_[b,sv])
        meta.append({'population':r['population'].strip(),'split':r.get('split','').strip(),'variant_id':vid,
                     'cutoff_generation':r['cutoff_generation'],'target_generation':r['target_generation'],
                     'target_frequency':target,'cutoff_frequency':q,'n_target_clones':nn})
        y.append(target); n.append(nn); persistence.append(q)
        if vid not in ann_map: missing_ids.add(vid)
    return {k:np.asarray(v,float) for k,v in X.items()},meta,np.asarray(y),np.asarray(n),np.asarray(persistence),missing_ids

def sigmoid(z):
    z=np.clip(z,-35,35); return 1/(1+np.exp(-z))

def fit_ridge(X,y,w,alpha):
    mu=X.mean(axis=0); sd=X.std(axis=0); sd[sd<1e-8]=1.0
    Z=(X-mu)/sd
    Z=np.column_stack([np.ones(len(Z)),Z])
    def obj(b):
        p=np.clip(sigmoid(Z@b),EPS,1-EPS)
        loss=-np.sum(w*(y*np.log(p)+(1-y)*np.log(1-p)))/max(w.sum(),EPS)
        pen=0.5*alpha*np.sum(b[1:]**2)
        grad=(Z.T@(w*(p-y)))/max(w.sum(),EPS); grad[1:]+=alpha*b[1:]
        return loss+pen,grad
    res=minimize(lambda b:obj(b),np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-10})
    return (res.x,mu,sd)

def predict(model,X):
    b,mu,sd=model; return sigmoid(np.column_stack([np.ones(len(X)),(X-mu)/sd])@b)

def macro_logloss(y,p,n,meta):
    """Macro log loss over the supplied (already subsetted) calibration arrays."""
    by=defaultdict(list)
    for j in range(len(y)):
        pp=np.clip(p[j],EPS,1-EPS)
        ll=-(y[j]*np.log(pp)+(1-y[j])*np.log(1-pp))
        by[meta[j]['population']].append(ll)
    vals=[float(np.mean(v)) for v in by.values() if v]
    return float(np.mean(vals)) if vals else float('inf')

def metric_rows(y,p,n,meta,model_name,pop=None):
    """Score one already-subsetted test fold, grouped by population."""
    groups=defaultdict(list)
    for j,m in enumerate(meta):
        if pop is None or m['population']==pop: groups[m['population']].append(j)
    out=[]
    for population,idx in groups.items():
        ii=np.asarray(idx,int); pp=np.clip(p[ii],EPS,1-EPS); yy=y[ii]
        out.append({'population':population,'model':model_name,
          'frequency_mae':float(np.mean(np.abs(pp-yy))),
          'target_clone_brier':float(np.mean((pp-yy)**2)),
          'target_clone_log_loss':float(np.mean(-(yy*np.log(pp)+(1-yy)*np.log(1-pp)))),
          'n_rows':len(ii),'n_target_clones':int(np.sum(n[ii]))})
    return out

def cluster_ci(values,seed=74193,nboot=10000):
    x=np.asarray(values,float)
    if len(x)==0:return '', ''
    rng=np.random.default_rng(seed); means=np.empty(nboot)
    for i in range(nboot): means[i]=np.mean(rng.choice(x,size=len(x),replace=True))
    return float(np.quantile(means,.025)),float(np.quantile(means,.975))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--forecast-rows',required=True)
    ap.add_argument('--site-hits',default=os.path.join(os.path.dirname(__file__),'variant_regulatory_site_hits.csv'))
    ap.add_argument('--output',required=True)
    ap.add_argument('--seed',type=int,default=74193)
    a=ap.parse_args(); os.makedirs(a.output,exist_ok=True)
    frows=read_csv(a.forecast_rows); hrows=read_csv(a.site_hits); ann=make_annotation_map(hrows)
    # Shuffle complete per-variant annotation vectors, preserving their joint distribution.
    variant_ids=sorted({variant_id(r) for r in frows if variant_id(r)})
    annotated_ids=sorted(set(variant_ids)&set(ann))
    rng=np.random.default_rng(a.seed); perm=rng.permutation(annotated_ids)
    shuffled={vid:np.zeros(len(NET_FIELDS)) for vid in variant_ids}
    for dest,src in zip(annotated_ids,perm): shuffled[dest]=ann[src].copy()
    X,meta,y,n,pers,missing=design_rows(frows,ann,shuffled)
    pops=sorted({m['population'] for m in meta})
    if not pops: raise ValueError('No usable forecast rows')
    idx_by=defaultdict(list)
    for i,m in enumerate(meta): idx_by[m['split']].append(i)
    for need in ['TRAIN_CANDIDATE','CALIBRATION_CANDIDATE','CONFIRMATION_CANDIDATE']:
        if need not in idx_by: raise ValueError(f'Missing split {need}; saw {sorted(idx_by)}')
    alphas=[0.001,0.01,0.1,1.0,10.0,100.0]; blends=[0.0,0.25,0.5,0.75,1.0] # fraction persistence
    preds=[]; selections=[]; population_metrics=[]
    for held in pops:
        train=[i for i in idx_by['TRAIN_CANDIDATE'] if meta[i]['population']!=held]
        cal=[i for i in idx_by['CALIBRATION_CANDIDATE'] if meta[i]['population']!=held]
        test=[i for i in idx_by['CONFIRMATION_CANDIDATE'] if meta[i]['population']==held]
        if not train or not cal or not test: continue
        for modelname in MODELS:
            best=None
            for alpha in alphas:
                model=fit_ridge(X[modelname][train],y[train],n[train],alpha)
                pcal=predict(model,X[modelname][cal])
                for blend in blends:
                    mixed=(1-blend)*pcal+blend*pers[cal]
                    loss=macro_logloss(y[cal],mixed,n[cal],[meta[i] for i in cal])
                    if best is None or loss<best[0]: best=(loss,alpha,blend)
            loss,alpha,blend=best
            model=fit_ridge(X[modelname][train],y[train],n[train],alpha)
            ptest=predict(model,X[modelname][test]); ptest=(1-blend)*ptest+blend*pers[test]
            selections.append({'heldout_population':held,'model':modelname,'selected_alpha':alpha,
              'selected_persistence_blend':blend,'calibration_macro_log_loss':loss,
              'n_train_rows':len(train),'n_calibration_rows':len(cal),'n_test_rows':len(test)})
            population_metrics.extend(metric_rows(y[test],ptest,n[test],[meta[i] for i in test],modelname))
            for idx,pv in zip(test,ptest):
                preds.append({**meta[idx],'model':modelname,'prediction':float(pv),'persistence_prediction':float(pers[idx])})
    write_csv(os.path.join(a.output,'heldout_predictions.csv'),preds)
    write_csv(os.path.join(a.output,'model_selections.csv'),selections)
    write_csv(os.path.join(a.output,'population_metrics.csv'),population_metrics)
    overall=[]
    for modelname in MODELS:
        rr=[r for r in population_metrics if r['model']==modelname]
        for metric in ['frequency_mae','target_clone_brier','target_clone_log_loss']:
            vv=[r[metric] for r in rr]
            lo,hi=cluster_ci(vv,a.seed)
            overall.append({'model':modelname,'metric':metric,'mean_over_heldout_populations':float(np.mean(vv)) if vv else '',
              'population_cluster_bootstrap_95pct_ci':json.dumps([lo,hi]),'n_population_clusters':len(vv)})
    write_csv(os.path.join(a.output,'overall_model_metrics.csv'),overall)
    paired=[]
    for left,right in [('history_plus_regulondb_site','history_only'),('history_plus_shuffled_site','history_only'),('history_plus_regulondb_site','history_plus_shuffled_site')]:
        for metric in ['frequency_mae','target_clone_brier','target_clone_log_loss']:
            lm={r['population']:r[metric] for r in population_metrics if r['model']==left}
            rm={r['population']:r[metric] for r in population_metrics if r['model']==right}
            common=sorted(set(lm)&set(rm)); d=[lm[p]-rm[p] for p in common]; lo,hi=cluster_ci(d,a.seed)
            paired.append({'comparison':left+'_minus_'+right,'metric':metric,'mean_paired_population_delta':float(np.mean(d)) if d else '',
              'population_cluster_bootstrap_95pct_ci':json.dumps([lo,hi]),'n_population_clusters':len(d),'negative_favors_left':True})
    write_csv(os.path.join(a.output,'paired_deltas.csv'),paired)
    hit_ids=set(ann); forecast_ids=set(variant_ids)
    report={'status':'EXPLORATORY_LTEE_REGULONDB_DIRECT_SITE_FEATURE_ABLATION',
      'network_scope':'All mapped TF-RISet site-overlap records supplied in variant_regulatory_site_hits.csv; variant summaries cover 180 SNPs / 298 interaction-hit rows.',
      'models':MODELS,'network_features':NET_FIELDS,
      'validation':'Nested leave-one-population-out; fit on TRAIN_CANDIDATE rows from other populations, select alpha and persistence blend on CALIBRATION_CANDIDATE rows from other populations, score CONFIRMATION_CANDIDATE rows in held-out population.',
      'head':'Weighted fractional-BCE logistic ridge; target_clone_count weights; alpha and persistence blend selected on calibration data.',
      'n_forecast_rows_read':len(frows),'n_usable_rows':len(meta),'n_populations':len(pops),
      'n_unique_forecast_variants':len(forecast_ids),'n_unique_hit_variants':len(hit_ids),
      'n_hit_variants_present_in_forecasts':len(hit_ids&forecast_ids),'n_hit_variants_absent_from_forecasts':len(hit_ids-forecast_ids),
      'n_test_rows_with_site_hit':sum(1 for r in preds if r['model']=='history_only' and r['variant_id'] in hit_ids),
      'shuffle_seed':a.seed,
      'limitations':['A site overlap is not proof that the SNP changes TF binding or expression; no ref/alt motif-affinity delta is calculated.',
        'RegulonDB edges and coordinates are transferred from K-12 to REL606; biological activity in REL606 is not experimentally validated.',
        'Only 12 population clusters; intervals are exploratory.',
        'This predicts frequencies of forecasted variants, not de novo mutation rate.',
        'Rows without direct site hits receive zero site-feature counts; zeros mean no mapped overlap in this supplied table.'],
      'outputs':['heldout_predictions.csv','model_selections.csv','population_metrics.csv','overall_model_metrics.csv','paired_deltas.csv']}
    with open(os.path.join(a.output,'report.json'),'w',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
