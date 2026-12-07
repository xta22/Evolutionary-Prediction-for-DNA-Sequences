#!/usr/bin/env python3
import csv,sys,math
from collections import defaultdict
outdir,hitfile=sys.argv[1:3]
def read(p):
 with open(p,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
hits={r['variant_id'].strip() for r in read(hitfile)}
rows=read(outdir+'/heldout_predictions.csv')
models=['history_only','history_plus_regulondb_site','history_plus_shuffled_site']
by=defaultdict(dict)
for r in rows:
 key=(r['population'],r['variant_id'],r['cutoff_generation'],r['target_generation'])
 model=r['model']; y=float(r['target_frequency']); p=float(r['prediction'])
 by[key][model]=(y,p,r['variant_id'] in hits)
metrics=defaultdict(lambda:defaultdict(list))
popmetric=defaultdict(lambda:defaultdict(dict))
for key,ms in by.items():
 if not all(m in ms for m in models):continue
 pop,vid,cut,tgt=key; hit=ms['history_only'][2]; group='site_hit' if hit else 'no_site_hit'
 for m in models:
  y,p,_=ms[m]; p=min(max(p,1e-7),1-1e-7)
  vals={'frequency_mae':abs(p-y),'brier':(p-y)**2,'log_loss':-(y*math.log(p)+(1-y)*math.log(1-p))}
  for met,val in vals.items():
   popmetric[(group,m,met)][pop].setdefault(key,[]).append(val)
for (group,m,met),pops in sorted(popmetric.items()):
 vals=[]; nrows=0
 for pop,rr in pops.items():
  vv=[v[0] for v in rr.values()]; vals.append(sum(vv)/len(vv)); nrows+=len(vv)
 print(f'{group}\t{m}\t{met}\tmacro_mean={sum(vals)/len(vals):.6f}\tn_rows={nrows}\tn_pops={len(vals)}')
print('PAIRED_DELTAS: negative favors first model; population means are paired.')
for group in ['site_hit','no_site_hit']:
 for left,right in [('history_plus_regulondb_site','history_only'),('history_plus_regulondb_site','history_plus_shuffled_site')]:
  for met in ['frequency_mae','brier','log_loss']:
   lm=popmetric.get((group,left,met),{}); rm=popmetric.get((group,right,met),{})
   common=sorted(set(lm)&set(rm)); ds=[]
   for pop in common:
    a=[v[0] for v in lm[pop].values()];b=[v[0] for v in rm[pop].values()]
    # matched prediction keys have identical observations
    ds.append(sum(a)/len(a)-sum(b)/len(b))
   print(f'{group}\t{left}_minus_{right}\t{met}\tmean_delta={sum(ds)/len(ds) if ds else float("nan"):.6f}\tn_pops={len(ds)}')
