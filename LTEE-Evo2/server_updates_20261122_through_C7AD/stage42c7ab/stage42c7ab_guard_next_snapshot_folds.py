#!/usr/bin/env python3
"""Apply a chronological guard to C7G adjacent-snapshot fold inventory.

Train targets end by 20k generations; calibration targets end by 30k. A
confirmation target must be later than 30k and its cutoff must be >=30k.
Rows without two input snapshots or adequate clone counts are excluded.
"""
import argparse, csv, json
from collections import Counter
from pathlib import Path

def read_csv(p):
    with p.open(newline="", encoding="utf-8-sig") as f: return list(csv.DictReader(f))
def write_csv(p, rows):
    if rows:
        with p.open("w", newline="", encoding="utf-8") as f:
            w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    else: p.write_text("", encoding="utf-8")
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inventory",type=Path,required=True)
    ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--train-target-end",type=int,default=20000)
    ap.add_argument("--calibration-target-end",type=int,default=30000)
    a=ap.parse_args()
    if a.output_dir.exists() and any(a.output_dir.iterdir()): raise ValueError(f"Output must be empty or absent: {a.output_dir}")
    rows=read_csv(a.inventory); kept=[]; excluded=[]
    for r in rows:
        pop=r["population"].strip(); cut=int(r["cutoff_generation"]); target=int(r["target_generation"])
        eligible=str(r.get("eligible_by_min_clone_counts","true")).lower() in {"true","1","yes"}
        reason=""
        if not eligible: reason="below minimum endpoint clone count"
        elif not r.get("previous_generation","").strip(): reason="no earlier snapshot for history feature"
        elif not str(r.get("has_two_history_snapshots","true")).lower() in {"true","1","yes"}: reason="no earlier snapshot for history feature"
        elif not (int(r["previous_generation"]) < cut < target): reason="invalid previous/cutoff/target chronology"
        if reason:
            excluded.append({**r,"exclusion_reason":reason}); continue
        if target <= a.train_target_end: split="TRAIN_CANDIDATE"
        elif target <= a.calibration_target_end: split="CALIBRATION_CANDIDATE"
        elif cut >= a.calibration_target_end: split="CONFIRMATION_CANDIDATE"
        else:
            excluded.append({**r,"exclusion_reason":"confirmation cutoff precedes calibration endpoint"}); continue
        kept.append({**r,"split":split,"actual_horizon_generations":target-cut})
    if not kept: raise ValueError("No eligible temporally guarded transitions")
    a.output_dir.mkdir(parents=True,exist_ok=True)
    write_csv(a.output_dir/"temporally_guarded_next_snapshot_folds.csv",kept)
    write_csv(a.output_dir/"excluded_transitions.csv",excluded)
    splits=Counter(r["split"] for r in kept); by_h=Counter((r["split"],r["actual_horizon_generations"]) for r in kept)
    report={"status":"VARIABLE_HORIZON_TEMPORAL_FOLDS_FROZEN_EXPLORATORY","n_inventory_rows":len(rows),"n_kept":len(kept),"n_excluded":len(excluded),"kept_by_split":dict(splits),"kept_by_split_and_horizon":{f"{s}|{h}":n for (s,h),n in sorted(by_h.items())},"n_populations":len({r["population"] for r in kept}),"cutoffs":{"train_target_end_generation":a.train_target_end,"calibration_target_end_generation":a.calibration_target_end,"confirmation_target_generation_greater_than":a.calibration_target_end,"confirmation_cutoff_generation_at_least":a.calibration_target_end},"note":"Freeze these fold assignments before fitting. Confirmation rows are later in time and cannot serve as training/calibration rows."}
    (a.output_dir/"guard_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8"); print(json.dumps(report,indent=2))
if __name__=="__main__":main()
