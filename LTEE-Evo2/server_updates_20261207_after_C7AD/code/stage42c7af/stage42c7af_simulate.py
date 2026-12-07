#!/usr/bin/env python3
"""Generate expanded V3A-style 96-site, four-base forward simulations.

This is a scaled, configurable adaptation of the repository's v3_simulate.py.
Rows are sampled clone genomes at observed generations; each forecast has a
history through cutoff and a separate target snapshot. Seeds are independent
simulation replicates and must be split as groups during model evaluation.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

DNA = np.array(list("ACGT"))
SCENARIOS = ("neutral", "heterogeneous", "context", "regime_shift", "recombination", "selection_only", "epistasis")


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def context_rates(founder):
    left, right = np.roll(founder, 1), np.roll(founder, -1)
    raw = np.exp(0.7 * (left == 2) + 0.5 * (right == 1) - 0.35 * (founder == 0))
    return raw / raw.mean()


def fitness(haps, scenario, site_a, site_b):
    if scenario not in ("selection_only", "epistasis"):
        return np.full(len(haps), 1.0 / len(haps), dtype=float)
    a = (haps[:, site_a] == 1).astype(float)
    b = (haps[:, site_b] == 2).astype(float)
    logw = 0.35 * a
    if scenario == "epistasis":
        logw = logw + 0.15 * b + 0.9 * a * b
    w = np.exp(logw - np.max(logw))
    return w / w.sum()


def simulate_population(rng, founder, scenario, population, n_individuals,
                        sample_size, generations, rate, observe_at, recombination_probability):
    sites = len(founder)
    haps = np.tile(founder, (n_individuals, 1)).copy()
    ctx = context_rates(founder)
    rate_mult = float(np.exp(rng.normal(0, 0.65))) if scenario == "heterogeneous" else 1.0
    site_a, site_b = sites // 3, 2 * sites // 3
    observations, stats = [], []

    def observe(t):
        indices = rng.choice(n_individuals, size=min(sample_size, n_individuals), replace=False)
        for j, idx in enumerate(indices):
            observations.append({
                "population": population, "generation": t,
                "clone_id": f"{population}_g{t}_c{j}",
                "sequence": "".join(DNA[haps[idx]]), "scenario": scenario,
            })
        stats.append({
            "population": population, "generation": t,
            "mutant_carrier_fraction": float(np.mean(np.any(haps != founder, axis=1))),
            "mean_differences_from_founder": float(np.mean(np.sum(haps != founder, axis=1))),
        })

    observe(0)
    for t in range(1, generations + 1):
        parents = rng.choice(n_individuals, size=n_individuals, replace=True,
                             p=fitness(haps, scenario, site_a, site_b))
        haps = haps[parents].copy()
        if scenario == "recombination":
            do_recombine = rng.random(n_individuals) < recombination_probability
            for child in np.flatnonzero(do_recombine):
                mate = rng.integers(n_individuals)
                breakpoint = int(rng.integers(1, sites))
                haps[child, breakpoint:] = haps[mate, breakpoint:]
        mut_rate = rate * rate_mult
        if scenario == "regime_shift" and t > generations // 2:
            mut_rate *= 5.0
        site_weights = ctx if scenario == "context" else np.ones(sites)
        events = rng.random((n_individuals, sites)) < np.minimum(mut_rate * site_weights, 0.95)
        rr, cc = np.nonzero(events)
        if len(rr):
            haps[rr, cc] = (haps[rr, cc] + rng.integers(1, 4, size=len(rr))) % 4
        if t in observe_at:
            observe(t)
    truth = {
        "population": population, "scenario": scenario,
        "selection_site_a": site_a if scenario in ("selection_only", "epistasis") else None,
        "selection_site_b": site_b if scenario == "epistasis" else None,
        "epistasis_log_fitness": 0.9 if scenario == "epistasis" else 0.0,
        "recombination_probability": recombination_probability if scenario == "recombination" else 0.0,
        "rate_multiplier": rate_mult,
        "founder_sequence": "".join(DNA[founder]),
    }
    return observations, stats, truth


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    ap.add_argument("--populations", type=int, default=6)
    ap.add_argument("--individuals", type=int, default=240)
    ap.add_argument("--sample-size", type=int, default=32)
    ap.add_argument("--sites", type=int, default=96)
    ap.add_argument("--generations", type=int, default=80)
    ap.add_argument("--observe-step", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--rate", type=float, default=0.002)
    ap.add_argument("--recombination-probability", type=float, default=0.25)
    a = ap.parse_args()
    if a.sites < 6 or a.individuals < 8 or not 1 <= a.sample_size <= a.individuals:
        ap.error("require sites>=6, individuals>=8, and 1<=sample-size<=individuals")
    if (a.generations < 4 or a.observe_step < 1 or a.horizon < 1 or not 0 < a.rate < 0.1
            or not 0 <= a.recombination_probability <= 1):
        ap.error("invalid generations, observe-step, horizon, or mutation rate")
    if len(set(a.seeds)) != len(a.seeds):
        ap.error("seed values must be unique")

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    observe_at = sorted(set([0] + list(range(a.observe_step, a.generations + 1, a.observe_step)) + [a.generations]))
    cutoffs = [t for t in observe_at if t >= a.observe_step and t + a.horizon in observe_at]
    if not cutoffs:
        ap.error("No compatible cutoff/target pairs; use a horizon divisible by observe-step")

    summary = []
    for scenario in a.scenarios:
        for seed in a.seeds:
            rng = np.random.default_rng(seed)
            founder = rng.integers(0, 4, size=a.sites, dtype=np.uint8)
            for p in range(a.populations):
                pop = f"P{p:02d}"
                obs, stats, truth = simulate_population(
                    rng, founder, scenario, pop, a.individuals, a.sample_size,
                    a.generations, a.rate, observe_at, a.recombination_probability
                )
                by_generation = {}
                for row in obs:
                    by_generation.setdefault(int(row["generation"]), []).append(row)
                folds, history, targets = [], [], []
                for cutoff in cutoffs:
                    target_gen = cutoff + a.horizon
                    fold = f"{pop}_T{cutoff}_H{a.horizon}"
                    past = [r for t in observe_at if t <= cutoff for r in by_generation.get(t, [])]
                    future = by_generation.get(target_gen, [])
                    if not past or not future:
                        continue
                    folds.append({"fold_id": fold, "population": pop, "cutoff": cutoff,
                                  "target_generation": target_gen, "horizon": a.horizon,
                                  "historical_clone_count": len(past), "target_clone_count": len(future)})
                    history.extend({"fold_id": fold, "clone_id": r["clone_id"], "generation": r["generation"]} for r in past)
                    targets.extend({"fold_id": fold, "clone_id": r["clone_id"], "generation": r["generation"]} for r in future)

                folder = out / scenario / f"seed_{seed}" / pop
                folder.mkdir(parents=True, exist_ok=True)
                write_csv(folder / "observed_genomes.csv", obs,
                          ["population", "generation", "clone_id", "sequence", "scenario"])
                write_csv(folder / "folds.csv", folds,
                          ["fold_id", "population", "cutoff", "target_generation", "horizon", "historical_clone_count", "target_clone_count"])
                # Link tables contain no sequence or future-genotype data themselves.
                write_csv(folder / "historical_inputs.csv", history, ["fold_id", "clone_id", "generation"])
                write_csv(folder / "evaluation_targets_RESTRICTED.csv", targets, ["fold_id", "clone_id", "generation"])
                write_csv(folder / "population_statistics.csv", stats,
                          ["population", "generation", "mutant_carrier_fraction", "mean_differences_from_founder"])
                (folder / "simulation_truth_RESTRICTED.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
                summary.append({"scenario": scenario, "seed": seed, "population": pop,
                                "observed_clones": len(obs), "folds": len(folds)})
            print(f"scenario={scenario} seed={seed} complete", flush=True)

    write_csv(out / "run_summary.csv", summary, ["scenario", "seed", "population", "observed_clones", "folds"])
    config = vars(a)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps({"status": "V3A_EXPANDED_SIMULATION_COMPLETE", **config,
                      "n_scenario_seed_population_runs": len(summary),
                      "cutoffs": cutoffs}, indent=2))


if __name__ == "__main__":
    main()
