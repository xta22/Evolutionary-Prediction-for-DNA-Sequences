#!/usr/bin/env python3
"""Recover C7AG summary tables from heldout_fold_metrics.csv after writer failure.

Uses only Python's standard library. It does not retrain models or need a GPU.
"""
import argparse, csv, json, random
from collections import defaultdict
from pathlib import Path

METRICS=("base_frequency_mae","multiclass_brier","categorical_log_loss")
MODELS=("persistence","per_site_gru","site_attention_gru","history_logistic","evo2_history_logistic")
COMPARISONS=(("per_site_gru","persistence"),("site_attention_gru","per_site_gru"),
             ("evo2_history_logistic","history_logistic"),("evo2_history_logistic","per_site_gru"))

def bootstrap(values, rng, n=5000):
    if len(values)<2: return [None,None]
    means=[]
    for _ in range(n): means.append(sum(values[rng.randrange(len(values))] for _ in values)/len(values))
    means.sort()
    return [means[int(.025*(n-1))],means[int(.975*(n-1))]]

def write(path,rows):
    if not rows: Path(path).write_text(""); return
    with open(path,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True);p.add_argument("--output",required=True)
    p.add_argument("--bootstrap-replicates",type=int,default=5000);p.add_argument("--seed",type=int,default=20261130)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with open(a.input,newline="",encoding="utf-8-sig") as f: rows=list(csv.DictReader(f))
    required={"scenario","seed","population","model",*METRICS}
    if not rows: raise ValueError("Prediction CSV is empty")
    missing=required-set(rows[0])
    if missing: raise ValueError(f"Prediction CSV lacks columns: {sorted(missing)}")
    # Match the original aggregation: folds within population, populations within seed.
    grouped=defaultdict(lambda:defaultdict(list))
    for r in rows:
        for m in METRICS: grouped[(r["scenario"],int(r["seed"]),r["model"],r["population"])][m].append(float(r[m]))
    seed_scores=defaultdict(lambda:defaultdict(dict))
    for (sc,seed,model,pop),metrics in grouped.items():
        for m,vals in metrics.items():
            seed_scores[(sc,model)][seed].setdefault(pop,{})[m]=sum(vals)/len(vals)
    macro={}
    for key,seeds in seed_scores.items():
        macro[key]={}
        all_metrics=set(m for perpop in seeds.values() for pop_metrics in perpop.values() for m in pop_metrics)
        for metric in all_metrics:
            by_seed={}
            for seed,pops in seeds.items():
                vals=[pop_metrics[metric] for pop_metrics in pops.values() if metric in pop_metrics]
                if vals: by_seed[seed]=sum(vals)/len(vals)
            macro[key][metric]=by_seed
    summary=[];deltas=[];rng=random.Random(a.seed)
    scenarios=sorted({r["scenario"] for r in rows})
    for sc in scenarios:
        for model in MODELS:
            vals_by_metric=macro.get((sc,model),{})
            for metric in METRICS:
                vals=list(vals_by_metric.get(metric,{}).values())
                if not vals: continue
                summary.append({"scenario":sc,"model":model,"metric":metric,
                  "mean_over_test_seeds":sum(vals)/len(vals),
                  "test_seed_cluster_bootstrap_95pct_ci":json.dumps(bootstrap(vals,rng,a.bootstrap_replicates)),
                  "n_test_seeds":len(vals)})
        for metric in METRICS:
            for left,right in COMPARISONS:
                l=macro.get((sc,left),{}).get(metric,{});r=macro.get((sc,right),{}).get(metric,{})
                common=sorted(set(l)&set(r));d=[l[s]-r[s] for s in common]
                if not d: continue
                deltas.append({"scenario":sc,"comparison":f"{left}_minus_{right}","metric":metric,
                  "mean_paired_test_seed_delta":sum(d)/len(d),
                  "test_seed_cluster_bootstrap_95pct_ci":json.dumps(bootstrap(d,rng,a.bootstrap_replicates)),
                  "n_test_seeds":len(d),"negative_favors_left":True})
    write(out/"summary_by_scenario.csv",summary);write(out/"paired_deltas_by_scenario.csv",deltas)
    report={"status":"C7AG_RESULTS_RECOVERED_FROM_HELDOUT_PREDICTIONS","n_prediction_rows":len(rows),
      "scenarios":scenarios,"models_present":sorted({r["model"] for r in rows}),
      "aggregation":"Mean folds within population, then populations within each seed; bootstrap resamples test seeds.",
      "note":"Recovered without rerunning training. Calibration selections were written incompletely because the original CSV writer used only the first row's columns.",
      "outputs":["summary_by_scenario.csv","paired_deltas_by_scenario.csv"]}
    (out/"recovery_report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
