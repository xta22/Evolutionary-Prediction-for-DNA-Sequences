#!/usr/bin/env python3
"""Create a draft leakage-aware LTEE next-observed-snapshot fold inventory.

Uses only the Stage 4.2C.7F population_snapshots.csv. For each population it
creates adjacent sampled-snapshot forecasts, treats the later snapshot as a
population-level target, and assigns provisional chronological bands by target
generation. It does not infer clone ancestry, inspect sequence data, or fit a
model. Review the resulting counts and horizon distribution before locking a
protocol.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot-csv", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-target-end", type=int, default=20000)
    p.add_argument("--calibration-target-end", type=int, default=30000)
    p.add_argument("--min-input-clones", type=int, default=2)
    p.add_argument("--min-target-clones", type=int, default=2)
    a = p.parse_args()

    source = a.snapshot_csv.expanduser().resolve()
    output = a.output.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if a.calibration_target_end <= a.train_target_end:
        raise ValueError("calibration target end must exceed train target end")
    if a.min_input_clones < 1 or a.min_target_clones < 1:
        raise ValueError("minimum clone counts must be >= 1")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty or absent: {output}")

    raw = read_csv(source)
    if not raw:
        raise ValueError(f"No rows in snapshot file: {source}")
    required = {"population", "generation", "n_clones", "clone_ids"}
    if not required.issubset(raw[0]):
        raise ValueError(
            f"Snapshot CSV missing {sorted(required - set(raw[0]))}; "
            f"available={list(raw[0])}"
        )

    by_population = defaultdict(list)
    for row in raw:
        pop = row["population"].strip()
        generation = int(row["generation"])
        n_clones = int(row["n_clones"])
        clone_ids = [x for x in row["clone_ids"].split(";") if x]
        if len(clone_ids) != n_clones:
            raise ValueError(
                f"Clone count mismatch for {pop}/{generation}: "
                f"n_clones={n_clones}, IDs={len(clone_ids)}"
            )
        by_population[pop].append({
            "population": pop,
            "generation": generation,
            "n_clones": n_clones,
            "clone_ids": clone_ids,
        })

    all_rows = []
    population_summary = []
    for pop in sorted(by_population):
        snaps = sorted(by_population[pop], key=lambda r: r["generation"])
        if len({s["generation"] for s in snaps}) != len(snaps):
            raise ValueError(f"Duplicate population-generation snapshots for {pop}")
        pop_rows = []
        for i in range(len(snaps) - 1):
            cutoff = snaps[i]
            target = snaps[i + 1]
            gap = target["generation"] - cutoff["generation"]
            if gap <= 0:
                raise ValueError(f"Nonpositive next-snapshot gap for {pop}")
            previous = snaps[i - 1] if i > 0 else None

            if target["generation"] <= a.train_target_end:
                band = "TRAIN_CANDIDATE"
            elif target["generation"] <= a.calibration_target_end:
                band = "CALIBRATION_CANDIDATE"
            else:
                band = "CONFIRMATION_CANDIDATE"
            eligible = (
                cutoff["n_clones"] >= a.min_input_clones
                and target["n_clones"] >= a.min_target_clones
            )
            record = {
                "population": pop,
                "cutoff_generation": cutoff["generation"],
                "previous_generation": previous["generation"] if previous else "",
                "n_previous_snapshot_clones": previous["n_clones"] if previous else 0,
                "cutoff_n_clones": cutoff["n_clones"],
                "cutoff_clone_ids": ";".join(cutoff["clone_ids"]),
                "target_generation": target["generation"],
                "actual_horizon_generations": gap,
                "target_n_clones": target["n_clones"],
                "target_clone_ids": ";".join(target["clone_ids"]),
                "provisional_split": band,
                "eligible_by_min_clone_counts": eligible,
                "has_two_input_snapshots": previous is not None,
            }
            all_rows.append(record)
            pop_rows.append(record)

        population_summary.append({
            "population": pop,
            "n_snapshots": len(snaps),
            "n_adjacent_transitions": len(pop_rows),
            "n_eligible_transitions": sum(r["eligible_by_min_clone_counts"] for r in pop_rows),
            "n_transitions_without_two_history_snapshots": sum(not r["has_two_input_snapshots"] for r in pop_rows),
        })

    eligible_rows = [r for r in all_rows if r["eligible_by_min_clone_counts"]]
    counts_all = Counter(r["provisional_split"] for r in all_rows)
    counts_eligible = Counter(r["provisional_split"] for r in eligible_rows)
    horizons_by_split = defaultdict(Counter)
    eligible_by_split_pop = defaultdict(Counter)
    for row in eligible_rows:
        horizons_by_split[row["provisional_split"]][str(row["actual_horizon_generations"])] += 1
        eligible_by_split_pop[row["provisional_split"]][row["population"]] += 1

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "next_snapshot_forecast_rows.csv", all_rows)
    write_csv(output / "next_snapshot_population_summary.csv", population_summary)
    report = {
        "status": "NEXT_SNAPSHOT_FOLD_INVENTORY_DRAFT_NOT_LOCKED",
        "source_snapshot_csv": str(source),
        "n_populations": len(by_population),
        "n_population_generation_snapshots": len(raw),
        "n_adjacent_transition_rows": len(all_rows),
        "n_rows_meeting_min_clone_counts": len(eligible_rows),
        "minimum_input_clones": a.min_input_clones,
        "minimum_target_clones": a.min_target_clones,
        "provisional_target_time_bands": {
            "train_target_end_generation": a.train_target_end,
            "calibration_target_end_generation": a.calibration_target_end,
            "confirmation_target_generation_greater_than": a.calibration_target_end,
        },
        "all_transition_rows_by_band": dict(counts_all),
        "eligible_transition_rows_by_band": dict(counts_eligible),
        "eligible_actual_horizon_counts_by_band": {
            band: dict(sorted(counts.items(), key=lambda x: int(x[0])))
            for band, counts in sorted(horizons_by_split.items())
        },
        "eligible_transition_rows_by_band_and_population": {
            band: dict(sorted(counts.items()))
            for band, counts in sorted(eligible_by_split_pop.items())
        },
        "population_summary": population_summary,
        "outputs": [
            "next_snapshot_forecast_rows.csv",
            "next_snapshot_population_summary.csv",
            "fold_inventory_report.json",
        ],
        "design_notes": [
            "Each row maps one population snapshot to the immediately next observed snapshot in that population.",
            "No clone is treated as an ancestor or descendant of another sampled clone.",
            "Actual generation gap is variable and must be included in the forecast design and reported by horizon.",
            "Target-time bands are provisional inventory bins; they must be frozen before model fitting.",
            "Rows overlap in time within population; uncertainty must cluster at population, not row/clone level.",
            "Only population-time fold inventory is created; no sequences, model inputs, or scores are generated.",
        ],
    }
    (output / "fold_inventory_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
