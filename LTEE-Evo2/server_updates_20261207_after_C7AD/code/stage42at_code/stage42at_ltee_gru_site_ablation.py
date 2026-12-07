#!/usr/bin/env python3
"""Temporal GRU ablation for broad RegulonDB direct-site annotations in LTEE.

Conditions: history only, history + true site-summary vector, history + shuffled
site-summary vector. Uses same outer population split and calibration blend logic.
Predicts target frequency of an already represented variant, not de-novo mutation rate.
"""
import argparse,csv,json,os,random
from collections import defaultdict,Counter
import numpy as np
import torch
from torch import nn

NET_FIELDS=['n_site_edges','n_unique_regulators','n_unique_targets','n_activator_edges','n_repressor_edges',
'n_confidence_C','n_confidence_S','n_confidence_W','n_confidence_unknown','n_type_TF_promoter','n_type_TF_gene','n_type_TF_TU']
MODELS=['history_gru','history_plus_site_gru','history_plus_shuffled_site_gru']
EPS=1e-7

def read_csv(p):
 with open(p,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write_csv(p,rows):
 fields=list(rows[0]) if rows else []
 with open(p,'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def vidof(r):return (r.get('evo2_variant_id') or r.get('variant_id') or '').strip()
def ann_vectors(rows):
 by=defaultdict(list)
 for r in rows:by[r['variant_id'].strip()].append(r)
 out={}
 for vid,rs in by.items():
  conf=Counter(r.get('confidence_level','').strip().upper() for r in rs)
  typ=Counter(r.get('type','').strip() for r in rs); fn=Counter(r.get('function','').strip().lower() for r in rs)
  out[vid]=np.log1p(np.array([len(rs),len({r['regulator'].strip() for r in rs if r.get('regulator','').strip()}),
   len({r['target_field'].strip() for r in rs if r.get('target_field','').strip()}),fn['activator'],fn['repressor'],
   conf['C'],conf['S'],conf['W'],sum(v for k,v in conf.items() if k not in {'C','S','W'}),
   typ['TF-promoter'],typ['TF-gene'],typ['TF-TU']],dtype=np.float32))
 return out

class TemporalGRU(nn.Module):
 def __init__(self,hidden=32,netdim=len(NET_FIELDS)):
  super().__init__(); self.gru=nn.GRU(input_size=4,hidden_size=hidden,batch_first=True)
  self.head=nn.Sequential(nn.Linear(hidden+netdim,32),nn.ReLU(),nn.Linear(32,1))
 def forward(self,seq,site):
  _,h=self.gru(seq);return self.head(torch.cat([h[-1],site],dim=1)).squeeze(1)

def macro_ll(y,p,meta,idx):
 by=defaultdict(list)
 for j,i in enumerate(idx):
  pp=np.clip(p[j],EPS,1-EPS);by[meta[i]['population']].append(-(y[i]*np.log(pp)+(1-y[i])*np.log(1-pp)))
 return float(np.mean([np.mean(v) for v in by.values() if v]))

def train_model(seq,site,y,n,train_idx,seed,device,epochs,batch_size):
 torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
 model=TemporalGRU().to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
 ids=np.asarray(train_idx,int); s=torch.tensor(seq,dtype=torch.float32); z=torch.tensor(site,dtype=torch.float32)
 yy=torch.tensor(y,dtype=torch.float32);ww=torch.tensor(n,dtype=torch.float32)
 for ep in range(epochs):
  order=np.random.permutation(ids);model.train()
  for st in range(0,len(order),batch_size):
   b=order[st:st+batch_size]; xb=s[b].to(device);zb=z[b].to(device);yb=yy[b].to(device);wb=ww[b].to(device)
   logits=model(xb,zb);losses=nn.functional.binary_cross_entropy_with_logits(logits,yb,reduction='none')
   loss=torch.sum(losses*wb)/torch.clamp(torch.sum(wb),min=1)
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.0);opt.step()
 return model

def predict(model,seq,site,idx,device,batch_size=512):
 model.eval();out=[];s=torch.tensor(seq,dtype=torch.float32);z=torch.tensor(site,dtype=torch.float32)
 with torch.no_grad():
  for st in range(0,len(idx),batch_size):
   b=idx[st:st+batch_size];out.extend(torch.sigmoid(model(s[b].to(device),z[b].to(device))).cpu().numpy().tolist())
 return np.asarray(out)

def rows_to_metrics(y,p,n,meta,idx,modelname):
 by=defaultdict(list)
 for j,i in enumerate(idx):by[meta[i]['population']].append((y[i],p[j],n[i]))
 out=[]
 for pop,vals in by.items():
  yy=np.array([v[0] for v in vals]);pp=np.clip(np.array([v[1] for v in vals]),EPS,1-EPS)
  out.append({'population':pop,'model':modelname,'frequency_mae':float(np.mean(np.abs(pp-yy)),),
   'target_clone_brier':float(np.mean((pp-yy)**2)),
   'target_clone_log_loss':float(np.mean(-(yy*np.log(pp)+(1-yy)*np.log(1-pp)))),
   'n_rows':len(vals),'n_target_clones':int(sum(v[2] for v in vals))})
 return out

def bootstrap(vals,seed=74193,B=10000):
 x=np.asarray(vals,float)
 if not len(x):return ('','')
 rng=np.random.default_rng(seed);m=np.mean(rng.choice(x,(B,len(x)),replace=True),axis=1)
 return (float(np.quantile(m,.025)),float(np.quantile(m,.975)))

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--forecast-rows',required=True);ap.add_argument('--site-hits',required=True);ap.add_argument('--output',required=True)
 ap.add_argument('--seed',type=int,default=74193);ap.add_argument('--epochs',type=int,default=30);ap.add_argument('--batch-size',type=int,default=256)
 a=ap.parse_args();os.makedirs(a.output,exist_ok=True)
 frows=read_csv(a.forecast_rows); hits=read_csv(a.site_hits); ann=ann_vectors(hits)
 # Build the population/variant frequency timeline from previous, cutoff and target observations.
 obs=defaultdict(list); usable=[];bad=0
 for r in frows:
  vid=vidof(r);pop=(r.get('population') or '').strip()
  if not vid or not pop:continue
  try:
   for g,q in [(r['previous_generation'],r['previous_frequency']),(r['cutoff_generation'],r['cutoff_frequency']),(r['target_generation'],r['target_frequency'])]:
    if g!='' and q!='':
     q=float(q)
     if 0<=q<=1:obs[(pop,vid,int(float(g)))].append(q)
   target=float(r['target_frequency']);cut=float(r['cutoff_frequency']);n=float(r['n_target_clones'])
  except Exception:bad+=1;continue
  if 0<=target<=1 and 0<=cut<=1 and n>0:usable.append(r)
 timeline=defaultdict(dict);conflicts=0
 for (pop,v,g),qs in obs.items():
  if max(qs)-min(qs)>1e-5:conflicts+=1
  timeline[(pop,v)][g]=float(np.mean(qs))
 ids=sorted({vidof(r) for r in usable})
 # Shuffle annotation vectors only among variants with direct-site annotation, preserving hit set and vector distribution.
 hit_ids=sorted(set(ids)&set(ann));rng=np.random.default_rng(a.seed);perm=rng.permutation(hit_ids)
 ann_shuf={v:np.zeros(len(NET_FIELDS),np.float32) for v in ids}
 for dest,src in zip(hit_ids,perm):ann_shuf[dest]=ann[src].copy()
 # Create one pre-cutoff sequence per forecast row. Left padding keeps latest snapshot at the end.
 maxlen=24;seq=[];meta=[];y=[];n=[];persist=[];true_site=[];shuf_site=[];missing_hist=0
 for r in usable:
  pop=r['population'].strip();v=vidof(r);cutgen=int(float(r['cutoff_generation']))
  try:q0=float(r['cutoff_frequency']);target=float(r['target_frequency']);nn=float(r['n_target_clones'])
  except Exception:continue
  hist=sorted((g,q) for g,q in timeline[(pop,v)].items() if g<=cutgen)[-maxlen:]
  if not hist or hist[-1][0]!=cutgen:missing_hist+=1
  arr=np.zeros((maxlen,4),np.float32);start=maxlen-len(hist);prev=None
  for k,(g,q) in enumerate(hist):
   j=start+k;gap=0. if prev is None else (g-prev)/10000.
   arr[j]=[q,g/50000.,gap,1.];prev=g
  seq.append(arr);meta.append({'population':pop,'split':r.get('split','').strip(),'variant_id':v,
   'cutoff_generation':r['cutoff_generation'],'target_generation':r['target_generation'],
   'target_frequency':target,'cutoff_frequency':q0,'n_target_clones':nn})
  y.append(target);n.append(nn);persist.append(q0)
  true_site.append(ann.get(v,np.zeros(len(NET_FIELDS),np.float32)))
  shuf_site.append(ann_shuf.get(v,np.zeros(len(NET_FIELDS),np.float32)))
 seq=np.asarray(seq,np.float32);y=np.asarray(y,np.float32);n=np.asarray(n,np.float32);persist=np.asarray(persist,np.float32)
 true_site=np.asarray(true_site,np.float32);shuf_site=np.asarray(shuf_site,np.float32)
 # Standardize site summaries using training rows in each outer fold only.
 idx=defaultdict(list)
 for i,m in enumerate(meta):idx[m['split']].append(i)
 needed=['TRAIN_CANDIDATE','CALIBRATION_CANDIDATE','CONFIRMATION_CANDIDATE']
 if any(x not in idx for x in needed):raise ValueError(f'Missing split(s): {sorted(idx)}')
 pops=sorted({m['population'] for m in meta});device='cuda' if torch.cuda.is_available() else 'cpu'
 blends=[0.,.25,.5,.75,1.];allpred=[];selections=[];popmetrics=[]
 for oi,held in enumerate(pops):
  tr=[i for i in idx['TRAIN_CANDIDATE'] if meta[i]['population']!=held]
  ca=[i for i in idx['CALIBRATION_CANDIDATE'] if meta[i]['population']!=held]
  te=[i for i in idx['CONFIRMATION_CANDIDATE'] if meta[i]['population']==held]
  if not tr or not ca or not te:continue
  mu=true_site[tr].mean(axis=0);sd=true_site[tr].std(axis=0);sd[sd<1e-6]=1.
  true_std=(true_site-mu)/sd;shuf_std=(shuf_site-mu)/sd
  cond={'history_gru':np.zeros_like(true_std),'history_plus_site_gru':true_std,'history_plus_shuffled_site_gru':shuf_std}
  for mi,mname in enumerate(MODELS):
   model=train_model(seq,cond[mname],y,n,tr,a.seed+oi*100+mi,device,a.epochs,a.batch_size)
   pcal=predict(model,seq,cond[mname],ca,device)
   best=None
   for b in blends:
    pm=(1-b)*pcal+b*persist[ca]
    loss=macro_ll(y,pm,meta,ca)
    if best is None or loss<best[0]:best=(loss,b)
   cal_loss,blend=best;ptest=predict(model,seq,cond[mname],te,device)
   ptest=(1-blend)*ptest+blend*persist[te]
   selections.append({'heldout_population':held,'model':mname,'selected_persistence_blend':blend,
     'calibration_macro_log_loss':cal_loss,'n_train_rows':len(tr),'n_calibration_rows':len(ca),'n_test_rows':len(te)})
   popmetrics.extend(rows_to_metrics(y,ptest,n,meta,te,mname))
   for ii,pred in zip(te,ptest):allpred.append({**meta[ii],'model':mname,'prediction':float(pred)})
 write_csv(os.path.join(a.output,'heldout_predictions.csv'),allpred)
 write_csv(os.path.join(a.output,'model_selections.csv'),selections)
 write_csv(os.path.join(a.output,'population_metrics.csv'),popmetrics)
 overall=[]
 for m in MODELS:
  rr=[r for r in popmetrics if r['model']==m]
  for metric in ['frequency_mae','target_clone_brier','target_clone_log_loss']:
   vals=[r[metric] for r in rr];lo,hi=bootstrap(vals,a.seed)
   overall.append({'model':m,'metric':metric,'mean_over_heldout_populations':float(np.mean(vals)) if vals else '',
    'population_cluster_bootstrap_95pct_ci':json.dumps([lo,hi]),'n_population_clusters':len(vals)})
 write_csv(os.path.join(a.output,'overall_model_metrics.csv'),overall)
 paired=[]
 for left,right in [('history_plus_site_gru','history_gru'),('history_plus_shuffled_site_gru','history_gru'),('history_plus_site_gru','history_plus_shuffled_site_gru')]:
  for metric in ['frequency_mae','target_clone_brier','target_clone_log_loss']:
   lm={r['population']:r[metric] for r in popmetrics if r['model']==left};rm={r['population']:r[metric] for r in popmetrics if r['model']==right}
   common=sorted(set(lm)&set(rm));d=[lm[p]-rm[p] for p in common];lo,hi=bootstrap(d,a.seed)
   paired.append({'comparison':left+'_minus_'+right,'metric':metric,'mean_paired_population_delta':float(np.mean(d)) if d else '',
     'population_cluster_bootstrap_95pct_ci':json.dumps([lo,hi]),'n_population_clusters':len(d),'negative_favors_left':True})
 write_csv(os.path.join(a.output,'paired_deltas.csv'),paired)
 report={'status':'EXPLORATORY_LTEE_TEMPORAL_GRU_REGULONDB_SITE_ABLATION',
  'models':MODELS,'temporal_model':'Per-variant GRU over pre-cutoff observed q, generation and generation gap; static site summary concatenated to GRU state.',
  'site_features':NET_FIELDS,'network_scope':'298 TF-RISet overlap records summarized over 180 distinct SNPs.',
  'validation':'Nested leave-one-population-out with existing TRAIN_CANDIDATE / CALIBRATION_CANDIDATE / CONFIRMATION_CANDIDATE rows.',
  'target':'Target frequency of an already represented SNP, not de-novo mutation rate.',
  'n_forecast_rows_read':len(frows),'n_usable_rows':len(meta),'n_populations':len(pops),'n_unique_variants':len(set(m['variant_id'] for m in meta)),
  'n_site_hit_variants_present':len(hit_ids),'n_test_site_hit_rows':sum(1 for r in allpred if r['model']=='history_gru' and r['variant_id'] in ann),
  'device':device,'epochs':a.epochs,'batch_size':a.batch_size,'conflicting_duplicate_snapshot_frequency_keys':conflicts,
  'rows_missing_cutoff_in_reconstructed_history':missing_hist,
  'limitations':['This is a per-variant temporal GRU, not cross-variant graph message passing.',
   'Site features are aggregate counts, not regulator/target identity embeddings or 2-hop network edges.',
   'SNP overlap is not proof of motif disruption, changed expression, or causal regulatory effect.',
   'Only 12 population clusters; results remain exploratory.'],
  'outputs':['heldout_predictions.csv','model_selections.csv','population_metrics.csv','overall_model_metrics.csv','paired_deltas.csv']}
 with open(os.path.join(a.output,'report.json'),'w',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
