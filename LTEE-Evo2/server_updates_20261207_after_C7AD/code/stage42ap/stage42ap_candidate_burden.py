#!/usr/bin/env python3
"""Exploratory LTEE screen: candidate regulatory SNP histories vs observed SNP burden.

This does not estimate a causal mutation rate. It sums observed variant frequencies
across the forecast table as an approximate sampled-population SNP burden and asks
whether candidate allele frequency at a cutoff co-occurs with burden change by the
next observed snapshot.
"""
import argparse, csv, json, os
from collections import defaultdict


def norm_id(row):
    for k in ('evo2_variant_id', 'variant_id'):
        v=(row.get(k) or '').strip()
        if v:
            return v
    return ''


def as_float(x, label):
    try:
        v=float(x)
    except Exception as e:
        raise ValueError(f'Invalid {label}: {x!r}') from e
    if not (0.0 <= v <= 1.0):
        raise ValueError(f'{label} outside [0,1]: {v}')
    return v


def write_csv(path, rows, fields=None):
    if fields is None:
        fields=list(rows[0]) if rows else []
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--forecast-rows',required=True,help='C7AB variable-horizon forecast_rows.csv')
    ap.add_argument('--candidates',default=os.path.join(os.path.dirname(__file__),'rel606_regulatory_11_candidate_review.csv'))
    ap.add_argument('--output',required=True)
    a=ap.parse_args(); out=os.path.abspath(a.output); os.makedirs(out,exist_ok=True)

    with open(a.candidates,newline='',encoding='utf-8-sig') as f:
        cand_rows=list(csv.DictReader(f))
    candidates={r['variant_id']:r for r in cand_rows}
    if not candidates: raise ValueError('Candidate table is empty')

    # One variant should appear once for each population/cutoff/target transition.
    values={}; split_by_transition=defaultdict(set); clone_n_by_transition=defaultdict(set)
    n_input=0; n_no_id=0
    with open(a.forecast_rows,newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            n_input+=1
            vid=norm_id(r)
            if not vid:
                n_no_id+=1; continue
            pop=(r.get('population') or '').strip()
            cut=(r.get('cutoff_generation') or '').strip()
            tgt=(r.get('target_generation') or '').strip()
            if not (pop and cut and tgt): continue
            tr=(pop,cut,tgt)
            key=tr+(vid,)
            q0=as_float(r.get('cutoff_frequency',''), 'cutoff_frequency')
            q1=as_float(r.get('target_frequency',''), 'target_frequency')
            if key in values:
                old=values[key]
                if abs(old[0]-q0)>1e-9 or abs(old[1]-q1)>1e-9:
                    raise ValueError(f'Conflicting duplicate variant/transition row: {key}: {old} vs {(q0,q1)}')
            else:
                values[key]=(q0,q1)
            split_by_transition[tr].add((r.get('split') or '').strip())
            clone_n_by_transition[tr].add((r.get('n_target_clones') or '').strip())

    burden={}
    for (pop,cut,tgt,vid),(q0,q1) in values.items():
        tr=(pop,cut,tgt)
        if tr not in burden: burden[tr]=[0.0,0.0,0]
        burden[tr][0]+=q0; burden[tr][1]+=q1; burden[tr][2]+=1

    traj=[]
    present=set()
    for vid,c in candidates.items():
        for (pop,cut,tgt) in sorted(burden,key=lambda z:(z[0],int(z[1]),int(z[2]))):
            key=(pop,cut,tgt,vid)
            if key not in values: continue
            present.add(vid)
            q0,q1=values[key]; b0,b1,nvar=burden[(pop,cut,tgt)]
            traj.append({
                'variant_id':vid,'position_1based':c.get('position_1based',''),'ref_alt':c.get('ref_alt',''),
                'regulator':c.get('regulator',''),'target_field':c.get('target_field',''),
                'edge_confidence':c.get('edge_confidence',''),'priority':c.get('review_priority',''),
                'population':pop,'cutoff_generation':cut,'target_generation':tgt,
                'cutoff_frequency':q0,'target_frequency':q1,'candidate_frequency_change':q1-q0,
                'approx_mean_observed_SNP_burden_cutoff':b0,
                'approx_mean_observed_SNP_burden_target':b1,
                'approx_burden_change_next_snapshot':b1-b0,'n_variant_rows_summed':nvar,
                'splits':';'.join(sorted(x for x in split_by_transition[(pop,cut,tgt)] if x)),
                'interpretation':'Descriptive sampled-population burden change; snapshots are not lineage-matched and this is not a mutation-rate estimate.'
            })

    summary=[]
    for vid,c in candidates.items():
        rr=[r for r in traj if r['variant_id']==vid]
        qpos=[r for r in rr if r['cutoff_frequency']>0]
        deltas=[r['approx_burden_change_next_snapshot'] for r in qpos]
        summary.append({
            'variant_id':vid,'position_1based':c.get('position_1based',''),'ref_alt':c.get('ref_alt',''),
            'regulator':c.get('regulator',''),'target_field':c.get('target_field',''),
            'edge_confidence':c.get('edge_confidence',''),'priority':c.get('review_priority',''),
            'n_population_intervals_with_record':len(rr),'n_intervals_cutoff_frequency_nonzero':len(qpos),
            'mean_cutoff_frequency_when_present':(sum(r['cutoff_frequency'] for r in qpos)/len(qpos) if qpos else ''),
            'mean_candidate_frequency_change_when_present':(sum(r['candidate_frequency_change'] for r in qpos)/len(qpos) if qpos else ''),
            'mean_next_snapshot_burden_change_when_present':(sum(deltas)/len(deltas) if deltas else ''),
            'candidate_found_in_forecast_rows':int(vid in present),
            'interpretation':'Descriptive only; no causal inference, lineage matching, or mutation-rate estimate.'
        })

    write_csv(os.path.join(out,'candidate_interval_trajectories.csv'),traj)
    write_csv(os.path.join(out,'candidate_summary.csv'),summary)
    report={
      'status':'EXPLORATORY_11_REGULATORY_CANDIDATE_TEMPORAL_BURDEN_SCREEN',
      'n_candidate_variants':len(candidates),'n_candidates_found_in_forecast_rows':len(present),
      'candidate_ids_not_found':sorted(set(candidates)-present),
      'forecast_rows_read':n_input,'rows_without_variant_id':n_no_id,
      'n_unique_population_transitions':len(burden),'n_unique_variant_transition_records':len(values),
      'burden_definition':'Sum cutoff_frequency/target_frequency once per unique variant per population transition. It approximates the expected number of observed SNP alleles per sampled clone among variants represented in forecast_rows.',
      'critical_limit':'This is not a mutation-rate estimate: clone snapshots are not lineage matched, the variant universe is the forecast bundle, and burden changes can reflect selection, drift, sampling, gains, and losses. It only screens whether candidate-site frequencies co-occur with later cross-sectional burden changes.',
      'inputs':{'forecast_rows':os.path.abspath(a.forecast_rows),'candidates':os.path.abspath(a.candidates)},
      'outputs':['candidate_interval_trajectories.csv','candidate_summary.csv','report.json']
    }
    with open(os.path.join(out,'report.json'),'w',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
