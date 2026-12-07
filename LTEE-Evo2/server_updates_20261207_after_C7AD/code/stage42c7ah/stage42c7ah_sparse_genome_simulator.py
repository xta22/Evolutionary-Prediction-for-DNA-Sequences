#!/usr/bin/env python3
"""Sparse, reference-scale Wright-Fisher simulator with optional genomic tags.

Each clone is represented as a set of mutation IDs over one shared reference.
The simulator samples clones at snapshots and writes candidate forecasts only
for mutations seen by the cutoff, so future mutations cannot enter the feature
set. NumPy is the only required dependency.
"""
import argparse
import bisect
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

DNA = "ACGT"
SCENARIOS = ("neutral", "context_mutation", "tag_selection", "epistasis")


def read_fasta(path):
    if not path:
        return None, None
    header, chunks = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is None: header = line[1:].split()[0]
                else: raise ValueError("reference FASTA must contain one record")
            else:
                chunks.append(line.upper())
    seq = "".join(chunks)
    if not seq or set(seq) - set(DNA):
        raise ValueError("FASTA must be one non-empty A/C/G/T sequence")
    return header, seq


def read_tags(path, genome_length):
    intervals = []
    if path:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            needed = {"start0", "end0", "gene_tag", "functional_tag", "region_type"}
            if not needed.issubset(reader.fieldnames or []):
                raise ValueError(f"tag TSV needs columns: {sorted(needed)}")
            for r in reader:
                s, e = int(r["start0"]), int(r["end0"])
                if 0 <= s < e <= genome_length:
                    intervals.append((s, e, r["gene_tag"], r["functional_tag"], r["region_type"], int(r.get("strand") or 0)))
    intervals.sort()
    starts = [r[0] for r in intervals]
    return intervals, starts


def tag_at(pos, intervals, starts):
    i = bisect.bisect_right(starts, pos) - 1
    best = None
    while i >= 0 and intervals[i][1] > pos:
        r = intervals[i]
        if best is None or (r[1] - r[0]) < (best[1] - best[0]):
            best = r
        i -= 1
    if best is None:
        return ("intergenic", "intergenic", "intergenic", 0)
    return best[2], best[3], best[4], best[5]


def site_sampling_cdf(seq, intervals, genome_length, weighted):
    """Normalized site weights; only context_mutation enables nonuniform weights."""
    if not weighted:
        return np.linspace(1.0 / genome_length, 1.0, genome_length, dtype=np.float64)
    code = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    # A/C/G/T ASCII codes; local GC content gives a transparent synthetic spectrum.
    is_gc = np.isin(code, np.array([ord("G"), ord("C")], dtype=np.uint8)).astype(np.float32)
    left = np.roll(is_gc, 1); right = np.roll(is_gc, -1)
    center_gc = is_gc
    weights = 1.0 + 0.20 * center_gc + 0.10 * left + 0.10 * right
    # Mild strand-symmetric trinucleotide motif effect (explicitly a simulator assumption).
    if genome_length >= 3:
        cpg = ((code == ord("C")) & (np.roll(code, -1) == ord("G")))
        weights[cpg] *= 1.5
    # Coding/RNA regions get a distinct but modest mutation input multiplier.
    for s, e, _, _, typ, _ in intervals:
        weights[s:e] *= 0.9 if typ == "coding" else 1.05
    weights = np.maximum(weights, 1e-6)
    cdf = np.cumsum(weights, dtype=np.float64)
    cdf /= cdf[-1]
    cdf[-1] = 1.0
    return cdf


def mutation_tag(pos, seq, intervals, starts):
    gene, fun, region, strand = tag_at(pos, intervals, starts)
    left = seq[pos - 1] if pos > 0 else "N"
    right = seq[pos + 1] if pos + 1 < len(seq) else "N"
    return gene, fun, region, strand, left + seq[pos] + right


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def pick_causal_tags(tags, seed, n=2):
    eligible = sorted(t for t in set(tags) if t not in {"intergenic", "other_coding", "rna", "trna", "rrna", "ncrna"})
    if len(eligible) < n:
        eligible = sorted(set(tags) - {"intergenic"})
    if not eligible:
        return []
    rng = np.random.default_rng(seed)
    return [eligible[i] for i in sorted(rng.choice(len(eligible), size=min(n, len(eligible)), replace=False))]


def make_shuffled_tag_map(intervals, seed):
    gene_to_fun = {}
    for _, _, gene, fun, region, _ in intervals:
        if gene != "intergenic": gene_to_fun.setdefault(gene, fun)
    genes = sorted(gene_to_fun)
    labels = [gene_to_fun[g] for g in genes]
    rng = np.random.default_rng(seed)
    shuffled = list(np.array(labels, dtype=object)[rng.permutation(len(labels))]) if labels else []
    return {g: str(shuffled[i]) for i, g in enumerate(genes)}


def simulate_one(rng, seq, cdf, intervals, starts, scenario, n_individuals,
                 sample_size, generations, observe_step, horizon, U,
                 beneficial_rate, mean_benefit, causal_tags, tag_pair, shuffled_tag_map):
    L = len(seq)
    genomes = [set() for _ in range(n_individuals)]
    variants = {}
    effects = {}
    used_positions = set()
    observations = []
    freq_by_gen = {}
    sample_sizes = {}
    gen_points = list(range(0, generations + 1, observe_step))
    if gen_points[-1] != generations: gen_points.append(generations)

    def observe(g):
        ix = rng.choice(n_individuals, size=min(sample_size, n_individuals), replace=False)
        sampled = [genomes[int(j)] for j in ix]
        counts = {}
        for h in sampled:
            for mid in h: counts[mid] = counts.get(mid, 0) + 1
        freq_by_gen[g] = counts
        sample_sizes[g] = len(sampled)
        for j, h in enumerate(sampled):
            observations.append({"generation": g, "clone_id": f"g{g}_c{j}",
                                 "mutation_ids": ";".join(map(str, sorted(h)))})

    observe(0)
    observation_set = set(gen_points)
    for generation in range(1, generations + 1):
        logw = np.zeros(n_individuals, dtype=np.float64)
        if scenario in ("tag_selection", "epistasis"):
            has_a = np.zeros(n_individuals, dtype=bool)
            has_b = np.zeros(n_individuals, dtype=bool)
            for i, h in enumerate(genomes):
                if h:
                    logw[i] = sum(effects[mid] for mid in h)
                    if scenario == "epistasis":
                        has_a[i] = any(variants[mid]["functional_tag"] == tag_pair[0] for mid in h)
                        has_b[i] = any(variants[mid]["functional_tag"] == tag_pair[1] for mid in h)
            if scenario == "epistasis": logw += 1.0 * (has_a & has_b)
        logw -= np.max(logw)
        fitness = np.exp(logw)
        fitness /= fitness.sum()
        parent_ix = rng.choice(n_individuals, size=n_individuals, replace=True, p=fitness)
        next_gen = [set(genomes[int(p)]) for p in parent_ix]
        n_events = int(rng.poisson(n_individuals * U))
        if n_events:
            child_ix = rng.integers(0, n_individuals, size=n_events)
            positions = np.searchsorted(cdf, rng.random(n_events), side="right")
            for ci, pos in zip(child_ix, positions):
                pos = int(pos)
                # Infinite-sites approximation. At LTEE-scale genome lengths collisions are rare.
                tries = 0
                while pos in used_positions and tries < 20:
                    pos = int(np.searchsorted(cdf, rng.random(), side="right")); tries += 1
                if pos in used_positions: continue
                used_positions.add(pos)
                ref = seq[pos]
                alts = [b for b in DNA if b != ref]
                alt = alts[int(rng.integers(3))]
                mid = len(variants)
                gene, fun, region, strand, tri = mutation_tag(pos, seq, intervals, starts)
                shuffled_fun = shuffled_tag_map.get(gene, fun)
                effect = 0.0
                if scenario == "tag_selection":
                    p_ben = min(1.0, beneficial_rate * (8.0 if fun in causal_tags else 0.15))
                    if rng.random() < p_ben:
                        effect = float(rng.exponential(mean_benefit))
                elif scenario == "epistasis":
                    if rng.random() < beneficial_rate:
                        effect = float(rng.exponential(mean_benefit))
                variants[mid] = {"variant_id": f"m{mid:08d}", "position_1based": pos + 1,
                                 "ref": ref, "alt": alt, "gene_tag": gene,
                                 "functional_tag": fun, "region_type": region,
                                 "functional_tag_shuffled": shuffled_fun,
                                 "strand": strand, "trinucleotide": tri,
                                 "generation_origin": generation}
                effects[mid] = effect
                next_gen[int(ci)].add(mid)
        genomes = next_gen
        if generation in observation_set: observe(generation)

    # Build forecast rows using only candidates observed at or before each cutoff.
    forecasts = []
    all_gens = sorted(freq_by_gen)
    for cutoff in all_gens[:-1]:
        target = min(g for g in all_gens if g > cutoff)
        prior_gens = [g for g in all_gens if g <= cutoff]
        candidate_ids = sorted({mid for g in prior_gens for mid in freq_by_gen[g]})
        fold_id = f"{cutoff}_to_{target}"
        for mid in candidate_ids:
            hist_q = [freq_by_gen[g].get(mid, 0) / sample_sizes[g] for g in prior_gens]
            meta = variants[mid]
            k = freq_by_gen[target].get(mid, 0)
            forecasts.append({
                "fold_id": fold_id, "cutoff_generation": cutoff,
                "target_generation": target, "horizon": target - cutoff,
                "variant_id": meta["variant_id"], "position_1based": meta["position_1based"],
                "ref": meta["ref"], "alt": meta["alt"], "gene_tag": meta["gene_tag"],
                "functional_tag": meta["functional_tag"], "region_type": meta["region_type"],
                "functional_tag_shuffled": meta["functional_tag_shuffled"],
                "trinucleotide": meta["trinucleotide"],
                "history_generations": ";".join(map(str, prior_gens)),
                "history_q": ";".join(f"{x:.8g}" for x in hist_q),
                "history_n": ";".join(str(sample_sizes[g]) for g in prior_gens),
                "q_previous": hist_q[-2] if len(hist_q) > 1 else hist_q[-1],
                "q_cutoff": hist_q[-1], "target_count": k,
                "target_sample_size": sample_sizes[target],
                "target_q": k / sample_sizes[target],
            })
    return observations, forecasts, variants, effects, sample_sizes, freq_by_gen


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True)
    ap.add_argument("--reference-fasta", help="single-record A/C/G/T FASTA; omit for seeded synthetic sequence")
    ap.add_argument("--tags-tsv", help="TSV from stage42c7ah_make_tags.py")
    ap.add_argument("--genome-length", type=int, default=4629812)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    ap.add_argument("--populations", type=int, default=6)
    ap.add_argument("--individuals", type=int, default=1000)
    ap.add_argument("--sample-size", type=int, default=64)
    ap.add_argument("--generations", type=int, default=1000)
    ap.add_argument("--observe-step", type=int, default=50)
    ap.add_argument("--horizon", type=int, default=50, help="forecast to the next snapshot; must equal observe-step for regular snapshots")
    ap.add_argument("--mutation-rate", type=float, default=0.0005, help="U: expected new point mutations per genome per generation")
    ap.add_argument("--beneficial-rate", type=float, default=0.01)
    ap.add_argument("--mean-benefit", type=float, default=0.02)
    ap.add_argument("--tag-selection-seed", type=int, default=7729, help="fixes hidden selected tag classes across train/test seeds")
    ap.add_argument("--tag-shuffle-seed", type=int, default=34871, help="fixed mapping used for the shuffled-tag negative control")
    a = ap.parse_args()
    if len(set(a.seeds)) != len(a.seeds): ap.error("seed values must be unique")
    if a.populations < 1 or a.individuals < 10 or not 1 <= a.sample_size <= a.individuals: ap.error("invalid population/sample sizes")
    if a.generations < 1 or a.observe_step < 1 or a.horizon < 1 or a.mutation_rate < 0: ap.error("invalid time or mutation settings")
    if a.horizon != a.observe_step: ap.error("v1 forecasts to the next regular snapshot; set horizon equal to observe-step")
    out = Path(a.output); public = out / "public"; truth_dir = out / "truth_RESTRICTED"
    public.mkdir(parents=True, exist_ok=True); truth_dir.mkdir(parents=True, exist_ok=True)
    ref_id, seq = read_fasta(a.reference_fasta)
    if seq is None:
        if a.genome_length < 100: ap.error("synthetic genome length must be >=100")
        base_rng = np.random.default_rng(20261130)
        seq = "".join(base_rng.choice(np.array(list(DNA)), size=a.genome_length))
        ref_id = "synthetic_reference"
    L = len(seq)
    intervals, starts = read_tags(a.tags_tsv, L)
    if not intervals:
        # Coarse synthetic tags permit tag-model plumbing when no annotation is provided.
        intervals = [(s, min(s + 100_000, L), f"block_{s//100000:03d}",
                      f"class_{(s//100000)%6}", "coding", 1)
                     for s in range(0, L, 100_000)]
        starts = [r[0] for r in intervals]
    cdfs = {s: site_sampling_cdf(seq, intervals, L, s == "context_mutation") for s in a.scenarios}
    functional_tags = [r[3] for r in intervals]
    causal_tags = pick_causal_tags(functional_tags, a.tag_selection_seed, 2)
    tag_pair = causal_tags[:2] if len(causal_tags) >= 2 else (causal_tags + ["other_coding"] * 2)[:2]
    shuffled_tag_map = make_shuffled_tag_map(intervals, a.tag_shuffle_seed)
    tag_map = [{"functional_tag": t} for t in sorted(set(functional_tags))]
    write_csv(public / "tag_vocabulary.csv", tag_map, ["functional_tag"])
    (public / "reference_info.json").write_text(json.dumps({
        "reference_id": ref_id, "length": L,
        "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest(),
        "tag_interval_count": len(intervals),
        "tag_source": a.tags_tsv or "synthetic 100kb blocks",
        "mutation_weighting": "fixed relative weights from trinucleotide GC content, CpG-like motif, and region type; normalized so expected per-genome total is U",
    }, indent=2), encoding="utf-8")
    summaries = []
    for scenario in a.scenarios:
        for seed in a.seeds:
            for pop_i in range(a.populations):
                run_seed = int(seed * 1_000_003 + pop_i * 97 + SCENARIOS.index(scenario) * 17_171)
                rng = np.random.default_rng(run_seed)
                obs, forecasts, variants, effects, sizes, freqs = simulate_one(
                    rng, seq, cdfs[scenario], intervals, starts, scenario, a.individuals,
                    a.sample_size, a.generations, a.observe_step, a.horizon,
                    a.mutation_rate, a.beneficial_rate, a.mean_benefit,
                    causal_tags, tag_pair, shuffled_tag_map)
                run_name = f"{scenario}/seed_{seed}/P{pop_i:02d}"
                pdir = public / run_name; tdir = truth_dir / run_name
                for r in forecasts:
                    r.update({"scenario": scenario, "seed": seed, "population": f"P{pop_i:02d}"})
                for r in obs:
                    r.update({"scenario": scenario, "seed": seed, "population": f"P{pop_i:02d}"})
                    mids = [int(x) for x in r["mutation_ids"].split(";") if x]
                    r["mutation_ids"] = ";".join(variants[mid]["variant_id"] for mid in mids)
                write_csv(pdir / "forecast_rows.csv", forecasts, [
                    "scenario","seed","population","fold_id","cutoff_generation","target_generation","horizon",
                    "variant_id","position_1based","ref","alt","gene_tag","functional_tag","region_type","trinucleotide",
                    "functional_tag_shuffled","history_generations","history_q","history_n","q_previous","q_cutoff","target_count","target_sample_size","target_q"])
                write_csv(pdir / "sampled_clone_mutations.csv", obs,
                          ["scenario","seed","population","generation","clone_id","mutation_ids"])
                forecast_ids = {r["variant_id"] for r in forecasts}
                ann = [{k: v for k, v in m.items() if k != "generation_origin"}
                       for m in variants.values() if m["variant_id"] in forecast_ids]
                for r in ann: r.update({"scenario": scenario, "seed": seed, "population": f"P{pop_i:02d}"})
                write_csv(pdir / "variant_annotations.csv", ann,
                          ["scenario","seed","population","variant_id","position_1based","ref","alt","gene_tag","functional_tag","functional_tag_shuffled","region_type","strand","trinucleotide"])
                hidden = [{"variant_id": variants[mid]["variant_id"], "generation_origin": variants[mid]["generation_origin"], "fitness_effect": effects[mid]} for mid in variants]
                write_csv(tdir / "fitness_effects.csv", hidden, ["variant_id","generation_origin","fitness_effect"])
                summary = {"scenario": scenario, "seed": seed, "population": f"P{pop_i:02d}",
                           "observed_snapshots": len(sizes), "sampled_clone_rows": len(obs),
                           "variants_created": len(variants), "forecast_rows": len(forecasts)}
                summaries.append(summary)
                (tdir / "mechanism.json").write_text(json.dumps({
                    "scenario": scenario, "run_seed": run_seed, "causal_functional_tags": causal_tags,
                    "epistasis_tag_pair": tag_pair if scenario == "epistasis" else None,
                    "epistasis_log_fitness_bonus": 1.0 if scenario == "epistasis" else 0.0,
                    "note": "Synthetic hidden selection rule; do not use truth_RESTRICTED during fitting or model selection.",
                }, indent=2), encoding="utf-8")
            print(f"scenario={scenario} seed={seed} complete", flush=True)
    write_csv(public / "run_summary.csv", summaries,
              ["scenario","seed","population","observed_snapshots","sampled_clone_rows","variants_created","forecast_rows"])
    cfg = {k: v for k, v in vars(a).items() if k != "tag_selection_seed"}
    cfg.update({"reference_id": ref_id, "actual_genome_length": L,
                               "fitness_effects_and_mechanism": "truth_RESTRICTED/ only"})
    (public / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(json.dumps({"status":"SPARSE_REFERENCE_SCALE_SIMULATION_COMPLETE",
                      "genome_length":L,"scenarios":a.scenarios,"seeds":a.seeds,
                      "populations_per_scenario_seed":a.populations,
                      "n_individuals":a.individuals,"sample_size":a.sample_size,
                      "generations":a.generations,"snapshots":len(range(0,a.generations+1,a.observe_step)),
                      "mutation_rate_U":a.mutation_rate,
                      "public_output":str(public),"restricted_truth_output":str(truth_dir)}, indent=2))
    (truth_dir / "global_tag_mechanism.json").write_text(json.dumps({
        "tag_selection_seed": a.tag_selection_seed,
        "hidden_causal_functional_tags": causal_tags,
        "note": "Restricted simulator mechanism; never include in model features."
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
