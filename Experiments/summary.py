"""Summarize BER/BLER across independent experiment rngRuns into CSV tables.

Uses equal weight per rngRun and sample standard deviation (ddof=1). Existing
per-rngRun tables are collected only when this module is run separately.
Processed CSV columns include ber_mean, ber_std, bler_mean, bler_std and
n_rngRuns, grouped by code, model/profile, Eb/N0 and BP iteration count.
Pass the resulting *_summary.csv to Experiments.plots to draw mean/SD curves.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def AsBool(value):
    """Parse a boolean from an in-memory record or CSV cell.

    Input:
        value (bool or str): Boolean or its CSV representation.
    Returns:
        bool: Parsed value; rejects unrecognized text.
    """
    if value is True or str(value).lower() == "true":
        return True
    if value is False or str(value).lower() == "false":
        return False
    raise ValueError(f"Invalid boolean: {value}")


def RankRecords(rows):
    """Convert wide rank-comparison records into initial/optimized records.

    Input:
        rows (list[dict]): Records from rank_comparison.csv.
    Returns:
        list[dict]: One record per rngRun/profile/model/SNR/BP point.
    """
    records = []
    for row in rows:
        for model, prefix in (("initial", "initial"), ("optimized", "optimized")):
            records.append(dict(code=row["code"], profile=row["profile"], model=model,
                                rngRun=row["rngRun"], ebn0_db=row["ebn0_db"],
                                bp_iterations=row["bp_iterations"],
                                k=row["initial_k"] if model == "initial" else row["final_k"],
                                rate=row["initial_rate"] if model == "initial" else row["final_rate"],
                                matched_rate=True if model == "initial" else row["ranks_equal"],
                                complete=row["complete"], ber=row[prefix + "_ber"],
                                bler=row[prefix + "_bler"]))
    return records


def SaveRunSummary(rows, path, rngRuns, group_fields):
    """Write equal-weight means and sample standard deviations across rngRuns.

    Input:
        rows (list[dict]): Long records with rngRun, ber, bler, complete, k, rate,
            matched_rate and all group_fields. At most one record per rngRun/group.
        path (Path): Summary CSV destination.
        rngRuns (sequence[int]): Expected independent run rngRuns.
        group_fields (sequence[str]): Group columns, e.g. code/profile/model/SNR/BP.
    Returns:
        list[dict]: Written summaries. One-rngRun standard deviations are blank.
        Incomplete evaluations remain included and are explicitly counted.
    """
    expected = set(rngRuns)
    if not expected or len(expected) != len(rngRuns):
        raise ValueError("Expected rngRuns must be nonempty and unique")
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        rngRun = int(row["rngRun"])
        if rngRun not in expected or rngRun in groups[key]:
            raise ValueError("Unexpected or duplicate rngRun within summary group")
        for metric in ("ber", "bler"):
            value = float(row[metric])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {metric}: {value}")
        groups[key][rngRun] = row
    summaries = []
    for key, records in groups.items():
        values = list(records.values())
        rates = [float(row["rate"]) for row in values]
        dimensions = [int(row["k"]) for row in values]
        summary = dict(zip(group_fields, key))
        summary.update(n_rngRuns=len(values), expected_rngRuns=len(expected),
                       rngRuns=";".join(map(str, sorted(records))),
                       missing_rngRuns=";".join(map(str, sorted(expected - records.keys()))),
                       all_rngRuns_present=set(records) == expected,
                       complete_rngRuns=sum(AsBool(row["complete"]) for row in values),
                       all_evaluations_complete=all(AsBool(row["complete"]) for row in values),
                       matched_rate_rngRuns=sum(AsBool(row["matched_rate"]) for row in values),
                       all_matched_rate=all(AsBool(row["matched_rate"]) for row in values),
                       k_min=min(dimensions), k_max=max(dimensions),
                       rate_min=min(rates), rate_max=max(rates),
                       same_rate_across_rngRuns=min(rates) == max(rates))
        for metric in ("ber", "bler"):
            samples = [float(row[metric]) for row in values]
            summary[metric + "_mean"] = mean(samples)
            summary[metric + "_std"] = stdev(samples) if len(samples) > 1 else None
        summaries.append(summary)
    if summaries:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
    return summaries


def main():
    """Summarize saved per-rngRun tables without rerunning training.

    Input:
        CLI: input root directory or CSV, --kind rank/variable, --rngRuns,
            and optional --output. Default expected rngRuns: 1–10.
    Returns:
        None. Writes the summary; directory input also creates a combined raw
        CSV. Missing rngRun files are reported and missing rngRuns remain flagged.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--kind", choices=("rank", "variable"), required=True)
    parser.add_argument("--rngRuns", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stem = "rank_comparison" if args.kind == "rank" else "variable_rates_lengths"
    rows = []
    if args.input.is_dir():
        for rngRun in args.rngRuns:
            source = args.input / f"rngRun_{rngRun}" / f"{stem}.csv"
            if not source.exists():
                print("Missing rngRun table:", source)
                continue
            with source.open(newline="") as stream:
                records = list(csv.DictReader(stream))
            if any(int(row["rngRun"]) != rngRun for row in records):
                raise ValueError(f"Run mismatch in {source}")
            rows.extend(records)
        path = args.output or args.input / f"{stem}_summary.csv"
    else:
        with args.input.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        path = args.output or args.input.with_name(args.input.stem + "_summary.csv")
    if not rows:
        raise ValueError("No per-rngRun result rows found")
    fields = ["code", "model", "ebn0_db", "bp_iterations"]
    if args.kind == "rank":
        fields.insert(1, "profile")
    records = rows
    if args.kind == "rank":
        records = RankRecords(rows)
    SaveRunSummary(records, path, args.rngRuns, fields)
    if args.input.is_dir():
        combined = args.input / f"{stem}.csv"
        with combined.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("Saved combined raw table:", combined)
    print("Saved:", path)


if __name__ == "__main__":
    main()
