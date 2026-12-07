#!/usr/bin/env python3
import argparse, csv, json, re
from collections import defaultdict
from pathlib import Path

def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def get(row, names):
    lower = {k.lower(): k for k in row}
    for name in names:
        if name.lower() in lower and row[lower[name.lower()]].strip():
            return row[lower[name.lower()]].strip()
    raise ValueError(f"Need one of columns {names}; found {list(row)}")

def canonical_clone(s):
    return re.sub(r"_30K(?=_|$)", "", s.strip(), flags=re.I)

def parse_gd(path):
    """Read cumulative breseq SNP records as (1-based position, alternate base)."""
    variants = set()
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            x = line.rstrip("\n").split("\t")
            if len(x) < 5 or x[0].upper() != "SNP":
                continue
            try:
                pos = int(x[2])
            except ValueError:
                continue
            alt = x[4].upper()
            if pos > 0 and alt in "ACGT":
                variants.add((pos, alt))
    return variants

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--gd-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--clone-column")
    ap.add_argument("--population-column")
    ap.add_argument("--generation-column")
    a = ap.parse_args()

    inp = Path(a.input_dir)
    forecasts = read_csv(inp / "forecast_rows.csv")
    variants = read_csv(inp / "variant_index.csv")
    manifest = read_csv(a.manifest)
    if not forecasts or not variants or not manifest:
        raise ValueError("An input table is empty")

    variant_locus = {}
    for r in variants:
        vid = get(r, ["variant_id", "evo2_variant_id"])
        pos = int(get(r, ["position_1based", "position"]))
        alt = get(r, ["alternate_allele", "alternate", "alt"]).upper()
        variant_locus[vid] = (pos, alt)

    m = manifest[0]
    clone_cols = [a.clone_column] if a.clone_column else [
        "clone_id", "clone", "sample_id", "sample", "strain", "id"
    ]
    pop_cols = [a.population_column] if a.population_column else [
        "population", "pop", "population_id"
    ]
    gen_cols = [a.generation_column] if a.generation_column else [
        "generation", "generations", "time", "generation_number", "gen"
    ]

    gd_files = {}
    for p in Path(a.gd_dir).rglob("*.gd"):
        gd_files[p.stem] = p
        gd_files[canonical_clone(p.stem)] = p

    # Restrict genotype parsing to snapshots no later than the largest cutoff
    # used for that population. Each forecast row will still get only <= its cutoff.
    max_cutoff = defaultdict(int)
    needed = defaultdict(set)
    for r in forecasts:
        pop = get(r, ["population"])
        vid = get(r, ["evo2_variant_id", "variant_id"])
        if vid not in variant_locus:
            raise ValueError(f"{vid} missing from variant_index.csv")
        needed[pop].add(vid)
        max_cutoff[pop] = max(max_cutoff[pop], int(r["cutoff_generation"]))

    snapshots = defaultdict(list)
    missing = []
    for r in manifest:
        clone = get(r, clone_cols)
        pop = get(r, pop_cols)
        generation = int(float(get(r, gen_cols)))
        if generation > max_cutoff.get(pop, -1):
            continue
        path = gd_files.get(clone) or gd_files.get(canonical_clone(clone))
        if path is None:
            missing.append(clone)
        else:
            snapshots[(pop, generation)].append(path)
    if missing:
        raise FileNotFoundError(f"Missing GD files for {len(missing)} manifest clones; examples: {missing[:8]}")

    # Count each forecasted alternate allele among the sampled clones at each snapshot.
    counts_by_snapshot = {}
    for (pop, generation), paths in sorted(snapshots.items()):
        locus_to_ids = defaultdict(list)
        for vid in needed[pop]:
            locus_to_ids[variant_locus[vid]].append(vid)
        counts = defaultdict(int)
        for path in paths:
            for locus in parse_gd(path):
                for vid in locus_to_ids.get(locus, []):
                    counts[vid] += 1
        counts_by_snapshot[(pop, generation)] = (len(paths), counts)

    outdir = Path(a.output)
    outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / "temporal_forecast_rows.jsonl"
    mismatches = 0
    with open(outpath, "w", encoding="utf-8") as out:
        for r in forecasts:
            pop = get(r, ["population"])
            vid = get(r, ["evo2_variant_id", "variant_id"])
            cutoff = int(r["cutoff_generation"])
            history = []
            for (spop, gen), (n, counts) in sorted(counts_by_snapshot.items()):
                if spop == pop and gen <= cutoff:
                    history.append([gen, counts.get(vid, 0), n])
            cutoff_rows = [x for x in history if x[0] == cutoff]
            if not cutoff_rows:
                raise ValueError(f"No snapshot at cutoff: {pop}, generation {cutoff}")
            reconstructed = cutoff_rows[-1][1] / cutoff_rows[-1][2]
            observed = float(r["cutoff_frequency"])
            if abs(reconstructed - observed) > 1e-8:
                mismatches += 1
            record = dict(r)
            record["history"] = history
            out.write(json.dumps(record, separators=(",", ":")) + "\n")

    report = {
        "status": "PRE_CUTOFF_FREQUENCY_HISTORIES_PREPARED",
        "forecast_rows": len(forecasts),
        "population_generation_snapshots": len(counts_by_snapshot),
        "cutoff_frequency_mismatches": mismatches,
        "max_history_length": max(
            len(json.loads(line)["history"])
            for line in open(outpath, encoding="utf-8")
        ),
        "output": str(outpath),
        "note": "Each forecast row uses only same-population snapshots at or before its cutoff."
    }
    (outdir / "prepare_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if mismatches:
        raise SystemExit("Cutoff frequencies do not match the genotype reconstruction; check manifest IDs and GD coordinates.")

if __name__ == "__main__":
    main()
