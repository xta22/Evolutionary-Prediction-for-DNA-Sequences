#!/usr/bin/env python3
"""Audit tag support, observed frequency changes, and calibration blends.

Reads only public simulator forecast rows and the completed tag benchmark
outputs. It does not read truth_RESTRICTED or refit any model. Frequency-change
summaries are descriptive; they are not causal estimates or independent-row
significance tests.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


SCENARIOS = ("neutral", "context_mutation", "tag_selection", "epistasis")
TAG_FIELDS = {
    "functional_tag": "functional_tag",
    "functional_tag_shuffled": "functional_tag_shuffled",
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def q_bin(q):
    if q <= 1e-12:
        return "q=0"
    if q >= 1 - 1e-12:
        return "q=1"
    if q < 0.25:
        return "0<q<0.25"
    if q < 0.75:
        return "0.25<=q<0.75"
    return "0.75<=q<1"


class Group:
    def __init__(self):
        self.n = 0
        self.sum_cutoff = self.sum_target = self.sum_delta = 0.0
        self.sum_abs_delta = 0.0
        self.up = self.down = self.flat = 0
        self.cutoff_zero = self.cutoff_one = 0
        self.target_zero = self.target_one = 0
        self.variants = set()
        self.runs = defaultdict(lambda: [0, 0.0, 0.0, 0, 0, 0, 0.0, 0.0])

    def add(self, row, run_key):
        p = float(row["q_cutoff"])
        q = float(row["target_q"])
        d = q - p
        self.n += 1
        self.sum_cutoff += p
        self.sum_target += q
        self.sum_delta += d
        self.sum_abs_delta += abs(d)
        self.up += d > 1e-12
        self.down += d < -1e-12
        self.flat += abs(d) <= 1e-12
        self.cutoff_zero += p <= 1e-12
        self.cutoff_one += p >= 1 - 1e-12
        self.target_zero += q <= 1e-12
        self.target_one += q >= 1 - 1e-12
        self.variants.add((run_key, row["variant_id"]))
        x = self.runs[run_key]
        x[0] += 1
        x[1] += p
        x[2] += q
        x[3] += d > 1e-12
        x[4] += d < -1e-12
        x[5] += abs(d) <= 1e-12

    def summarize(self, key, qcut_bin="all_q"):
        nrun = len(self.runs)
        if not self.n:
            return None
        means = [x[1] / x[0] for x in self.runs.values()]
        target_means = [x[2] / x[0] for x in self.runs.values()]
        delta_means = [(x[2] - x[1]) / x[0] for x in self.runs.values()]
        abs_delta_means = []
        # Reconstruct macro absolute-change means from the stored row-level deltas
        # via a second collection added by the caller below.
        for run_key, vals in self.runs.items():
            abs_delta_means.append(vals[7] / vals[0])
        up_rates = [x[3] / x[0] for x in self.runs.values()]
        down_rates = [x[4] / x[0] for x in self.runs.values()]
        flat_rates = [x[5] / x[0] for x in self.runs.values()]
        return {
            **key,
            "cutoff_frequency_bin": qcut_bin,
            "n_candidate_variant_fold_rows": self.n,
            "n_unique_variant_instances": len(self.variants),
            "n_seed_population_runs": nrun,
            "mean_cutoff_q_row_weighted": self.sum_cutoff / self.n,
            "mean_target_q_row_weighted": self.sum_target / self.n,
            "mean_delta_q_row_weighted": self.sum_delta / self.n,
            "mean_delta_q_run_macro": sum(delta_means) / nrun,
            "mean_abs_delta_q_run_macro": sum(abs_delta_means) / nrun,
            "fraction_increased_run_macro": sum(up_rates) / nrun,
            "fraction_decreased_run_macro": sum(down_rates) / nrun,
            "fraction_unchanged_run_macro": sum(flat_rates) / nrun,
            "fraction_cutoff_q_zero": self.cutoff_zero / self.n,
            "fraction_cutoff_q_one": self.cutoff_one / self.n,
            "fraction_target_q_zero": self.target_zero / self.n,
            "fraction_target_q_one": self.target_one / self.n,
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True, help="expanded simulator public/ directory")
    ap.add_argument("--benchmark-dir", required=True, help="completed tagger_benchmark output directory")
    ap.add_argument("--output", required=True)
    ap.add_argument("--train-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--calibration-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--test-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    a = ap.parse_args()
    split_ids = {"train": set(a.train_seeds), "calibration": set(a.calibration_seeds), "test": set(a.test_seeds)}
    if any(split_ids[x] & split_ids[y] for i, x in enumerate(split_ids) for y in list(split_ids)[i+1:]):
        ap.error("seed splits must be disjoint")

    root, bench, out = Path(a.input_dir), Path(a.benchmark_dir), Path(a.output)
    all_groups = {}
    n_rows_by_scenario_split = defaultdict(int)
    for scenario in a.scenarios:
        for split, seeds in split_ids.items():
            for seed in sorted(seeds):
                seed_dir = root / scenario / f"seed_{seed}"
                if not seed_dir.is_dir():
                    raise FileNotFoundError(f"Missing simulator seed directory: {seed_dir}")
                for pop_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir() and p.name.startswith("P")):
                    run_key = (int(seed), pop_dir.name)
                    path = pop_dir / "forecast_rows.csv"
                    for row in read_csv(path):
                        n_rows_by_scenario_split[(scenario, split)] += 1
                        if row.get("functional_tag") is None or row.get("functional_tag_shuffled") is None:
                            raise ValueError(f"Missing tag columns in {path}")
                        p = float(row["q_cutoff"])
                        for tag_source, field in TAG_FIELDS.items():
                            tag = row[field] or "<MISSING>"
                            for strat in ("all_q", q_bin(p)):
                                key = (scenario, split, tag_source, tag, strat)
                                group = all_groups.setdefault(key, Group())
                                group.add(row, run_key)
                                # Store absolute deltas per run for macro summaries.
                                group.runs[run_key][7] = group.runs[run_key][7] + abs(float(row["target_q"]) - p)

    trajectory_rows = []
    for (scenario, split, tag_source, tag, strat), group in sorted(all_groups.items()):
        r = group.summarize({"scenario": scenario, "split": split,
                             "tag_source": tag_source, "tag": tag}, strat)
        trajectory_rows.append(r)
    write_csv(out / "tag_category_trajectories.csv", trajectory_rows)

    selection_path = bench / "model_selections.csv"
    selections = read_csv(selection_path)
    blend_rows = []
    for r in selections:
        # In example_scores, p=(1-blend)*cutoff_q + blend*gru_prediction.
        # The historical CSV column name is therefore misleading: `blend` is
        # the GRU weight, not the Persistence weight.
        blend = float(r["selected_persistence_blend"])
        blend_rows.append({**r,
                           "selected_gru_fraction": blend,
                           "selected_persistence_fraction": 1.0 - blend,
                           "interpretation": ("persistence only" if blend == 0 else
                                              "GRU only" if blend == 1 else
                                              "mixture of GRU and persistence")})
    write_csv(out / "calibration_blends.csv", blend_rows)

    report_path = bench / "report.json"
    report_in = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    report_test_n = len(a.test_seeds)
    stale_note = any("one independent test seed" in str(x).lower()
                     for x in report_in.get("limitations", [])) and report_test_n != 1
    report = {
        "status": "C7AH_TAG_SIGNAL_AND_CALIBRATION_DIAGNOSTIC",
        "purpose": "Check tag category support, descriptive frequency shifts, and calibration-selected persistence blends.",
        "inputs": {"public_simulator_dir": str(root), "benchmark_dir": str(bench)},
        "seed_split_counts": {k: len(v) for k, v in split_ids.items()},
        "scenarios": a.scenarios,
        "forecast_rows_by_scenario_split": {f"{k[0]}__{k[1]}": v for k, v in sorted(n_rows_by_scenario_split.items())},
        "trajectory_summary": "Per-tag metrics are shown both row-weighted and macro-averaged over seed-population runs; cutoff-frequency strata help separate tag composition from starting-frequency differences.",
        "calibration_blend_definition": "selected_persistence_blend=1 means persistence only; 0 means GRU only.",
        "stale_one_test_seed_note_in_benchmark_report": stale_note,
        "limitations": [
            "Frequency-change summaries are descriptive and include sampled outcomes; they are not causal fitness estimates.",
            "Rows within a seed-population trajectory are correlated; do not treat candidate rows as independent replicates.",
            "Only public forecast rows are read; truth_RESTRICTED is never opened.",
            "No model is refit and no calibration choices are changed.",
        ],
        "outputs": ["tag_category_trajectories.csv", "calibration_blends.csv"],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
