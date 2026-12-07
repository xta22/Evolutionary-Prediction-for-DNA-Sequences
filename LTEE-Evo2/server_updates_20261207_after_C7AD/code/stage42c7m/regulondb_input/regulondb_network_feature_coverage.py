#!/usr/bin/env python3
"""Summarize cutoff-time coverage of RegulonDB regulator features."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def split_ids(value):
    return [x.strip() for x in (value or "").split(";") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "stage42c7m"))
    ap.add_argument("--run-id", default="9110885")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    run = Path(args.root) / "runs" / args.run_id
    forecast_path = run / "input_bundle" / "forecast_rows.csv"
    edge_path = run / "regulondb_tf_gene_coverage" / "tf_gene_edges_rel606.csv"
    out = Path(args.output) if args.output else run / "regulondb_network_feature_coverage"
    rows, edges = read_csv(forecast_path), read_csv(edge_path)
    if not rows:
        raise ValueError("forecast_rows.csv is empty")

    labels = {r.get("split", "").strip().upper() for r in rows}
    test_split = "CONFIRMATION" if "CONFIRMATION" in labels else "CONFIRMATION_CANDIDATE"
    test_rows = [r for r in rows if r.get("split", "").strip().upper() == test_split]
    if not test_rows:
        raise ValueError(f"No rows for {test_split}; found split labels {sorted(labels)}")

    # Same population and cutoff only: no future target frequencies are consulted.
    q_cutoff = {}
    for r in rows:
        q_cutoff[(r["population"], str(r["cutoff_generation"]), r["evo2_variant_id"])] = float(r["cutoff_frequency"])

    links = defaultdict(list)
    for edge in edges:
        regulators = split_ids(edge.get("regulator_variant_ids"))
        sign = (edge.get("function") or "").strip().lower()
        for target in split_ids(edge.get("target_variant_ids")):
            links[target].append((regulators, sign))

    stats = defaultdict(lambda: {
        "n_rows": 0, "target_variants": set(), "with_edge": 0,
        "with_record": 0, "with_nonzero_q": 0, "with_activator_record": 0,
        "with_repressor_record": 0, "q_values": [], "row_max_q": [],
    })
    for row in test_rows:
        pop = row["population"]
        s = stats[pop]
        s["n_rows"] += 1
        target = row["evo2_variant_id"]
        s["target_variants"].add(target)
        target_links = links.get(target, [])
        if target_links:
            s["with_edge"] += 1
        observed, activator, repressor = [], [], []
        for regulator_ids, sign in target_links:
            for regulator in regulator_ids:
                key = (pop, str(row["cutoff_generation"]), regulator)
                if key not in q_cutoff:
                    continue
                q = q_cutoff[key]
                observed.append(q)
                if "activator" in sign:
                    activator.append(q)
                elif "repressor" in sign:
                    repressor.append(q)
        if observed:
            s["with_record"] += 1
            s["q_values"].extend(observed)
            s["row_max_q"].append(max(observed))
            if any(q > 0 for q in observed):
                s["with_nonzero_q"] += 1
        if activator:
            s["with_activator_record"] += 1
        if repressor:
            s["with_repressor_record"] += 1

    def summary(name, s):
        n = s["n_rows"]
        return {
            "population": name,
            "n_rows": n,
            "n_target_variants": len(s["target_variants"]),
            "rows_with_network_edge": s["with_edge"],
            "fraction_with_network_edge": s["with_edge"] / n if n else 0,
            "rows_with_cutoff_regulator_record": s["with_record"],
            "fraction_with_cutoff_regulator_record": s["with_record"] / n if n else 0,
            "rows_with_nonzero_regulator_q": s["with_nonzero_q"],
            "fraction_with_nonzero_regulator_q": s["with_nonzero_q"] / n if n else 0,
            "rows_with_activator_record": s["with_activator_record"],
            "rows_with_repressor_record": s["with_repressor_record"],
            "n_regulator_q_records": len(s["q_values"]),
            "mean_q_when_recorded": sum(s["q_values"]) / len(s["q_values"]) if s["q_values"] else "",
            "mean_row_max_q_when_recorded": sum(s["row_max_q"]) / len(s["row_max_q"]) if s["row_max_q"] else "",
        }

    out_rows = [summary(pop, stats[pop]) for pop in sorted(stats)]
    total = {
        "n_rows": 0, "target_variants": set(), "with_edge": 0, "with_record": 0,
        "with_nonzero_q": 0, "with_activator_record": 0, "with_repressor_record": 0,
        "q_values": [], "row_max_q": [],
    }
    for s in stats.values():
        for key in ("n_rows", "with_edge", "with_record", "with_nonzero_q", "with_activator_record", "with_repressor_record"):
            total[key] += s[key]
        total["target_variants"].update(s["target_variants"])
        total["q_values"].extend(s["q_values"])
        total["row_max_q"].extend(s["row_max_q"])
    out_rows.append(summary("ALL", total))

    out.mkdir(parents=True, exist_ok=True)
    csv_out = out / "feature_coverage_by_population.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    report = {
        "status": "CUTOFF_REGULATOR_FEATURE_COVERAGE_SUMMARY",
        "selected_test_split": test_split,
        "n_test_rows": len(test_rows),
        "n_populations": len(stats),
        "n_network_edge_records": len(edges),
        "definition": "A regulator frequency is covered only if its variant has a forecast row at the same population and cutoff. Nonzero means observed cutoff_frequency > 0.",
        "output": str(csv_out),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    for r in out_rows:
        print(f"{r['population']}: rows={r['n_rows']}, edge={r['fraction_with_network_edge']:.1%}, cutoff_record={r['fraction_with_cutoff_regulator_record']:.1%}, nonzero_q={r['fraction_with_nonzero_regulator_q']:.1%}")


if __name__ == "__main__":
    main()
