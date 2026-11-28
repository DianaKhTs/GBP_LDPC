"""Compare initial and rank-preserving Array/MacKay designs across lengths/rates.

Uses the paper tensor BP for both training and evaluation. Saves CSV tables,
JSON scenarios and optimized matrices. Plots are constructed separately.
"""
import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch

from Experiments.common import ROOT, LoadCode, RunCode as RunExperiment, SelectDevice, WriteJson, WriteTable


def SaveComparison(directory):
    """Rebuild one run's table from every saved per-code comparison CSV.

    Input:
        directory (Path): One rngRun output folder, containing code subfolders.
    Returns:
        Path: Combined raw CSV path. Previously completed codes are retained.
    """
    rows = []
    for source in sorted(directory.glob("*/comparison.csv")):
        with source.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    path = directory / "variable_rates_lengths.csv"
    if rows:
        WriteTable(rows, path)
    return path


def RunCase(name, config, rngRun, device, directory, baseline_only=False):
    """Use the shared runner and format variable-rate results.

    Input:
        name (str): Prepared code identifier.
        config (dict): Variable-rate configuration, with rank_profiles=[True].
        rngRun (int): Random initialization for this run.
        device (torch.device): CPU/CUDA device.
        directory (Path): Fresh output folder for this code.
        baseline_only (bool): Evaluate the initial code without optimization.
    Returns:
        list[dict]: Variable-rate comparison rows. Saves the scenario and
        H_rank_true.npy while training/loading/evaluation use common.py.
    """
    if config["rank_profiles"] != [True]:
        raise ValueError("This experiment requires rank_profiles=[true]")
    settings = copy.deepcopy(config)
    settings["rngRun"] = rngRun
    settings["training"]["preserve_rank"] = True
    result = RunExperiment(name, settings, device, directory, baseline_only=baseline_only)
    entry = result["provenance"]
    evaluation = {"initial": result["evaluation"]["initial"]}
    histories, ranks = {}, {"initial": result["initial_rank"]}
    if not baseline_only:
        evaluation["rank_true"] = result["evaluation"]["optimized"]
        histories["rank_true"] = result["history"]
        ranks["rank_true"] = result["final_rank"]
        np.save(directory / "H_rank_true.npy", np.asarray(result["H_optimized"], dtype=np.uint8))
    rows = []
    for model, records in evaluation.items():
        for record in records:
            record["matched_rate"] = record["k"] == entry["k"]
            rows.append(dict(code=name, family=entry["family"], rngRun=rngRun, model=model,
                             initial_rank=entry["rank"], final_rank=ranks[model],
                             initial_k=entry["k"], initial_rate=entry["rate"],
                             training_seconds=sum(r.get("elapsed_seconds", 0) for r in histories.get(model, [])),
                             optimization_steps=len(histories.get(model, [])), **record))
    WriteJson(dict(code=entry, rngRun=rngRun, settings=settings, evaluation=evaluation,
                   training_histories=histories, ranks=ranks), directory / "scenario.json")
    WriteTable(rows, directory / "comparison.csv")
    return rows


def main():
    """Launch selected length/rate cases for one experiment rngRun.

    Input:
        CLI: --config, --code, --device, --rngRun, --output-dir, --smoke,
        --baseline-only. Plots are constructed separately.
    Returns:
        None. Writes one rngRun's per-code results and raw CSV; no averaging.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/variable_rates_lengths.json")
    parser.add_argument("--code", default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--rngRun", type=int)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/variable_rates_lengths")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    config = copy.deepcopy(json.loads(args.config.read_text()))
    rngRun = args.rngRun if args.rngRun is not None else config["rngRun"]
    codes = config["codes"] if args.code == "all" else [args.code]
    if not codes or len(set(codes)) != len(codes) or any(code not in config["codes"] for code in codes):
        raise ValueError("Choose unique configured codes")
    if config["rank_profiles"] != [True]:
        raise ValueError("This experiment requires rank_profiles=[true]")
    t, e = config["training"], config["evaluation"]
    if min(t["max_steps"], t["samples_per_step"], t["batch_size"], t["bp_iterations"], t["max_candidates"]) < 1 or not t["snrs"]:
        raise ValueError("Training counts and SNRs must be positive/nonempty")
    if not e["snrs"] or not e["bp_iterations"] or min(e["bp_iterations"]) < 1 or e["progress_batches"] < 1:
        raise ValueError("Invalid evaluation SNRs or iteration counts")
    if min(e["batch_size"], e["min_frames"], e["min_frame_errors"]) < 1 or e["max_frames"] < e["min_frames"]:
        raise ValueError("Invalid evaluation counts or frame cap")
    if args.smoke:
        t.update(max_steps=1, samples_per_step=8, batch_size=4, max_candidates=2, snrs=[2])
        e.update(snrs=[2], batch_size=4, min_frames=8, min_frame_errors=1, max_frames=16)
        args.output_dir = args.output_dir / "smoke"
    device = SelectDevice(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    # Preflight all sources/destinations before starting expensive work.
    for code in codes:
        LoadCode(code, config["manifest"])
        path = args.output_dir / f"rngRun_{rngRun}" / code
        if path.exists():
            raise FileExistsError(f"{path} exists; choose a fresh --output-dir")
    rngRun_dir = args.output_dir / f"rngRun_{rngRun}"
    rngRun_dir.mkdir(parents=True, exist_ok=True)
    for code in codes:
        RunCase(code, config, rngRun, device, rngRun_dir / code, args.baseline_only)
        SaveComparison(rngRun_dir)


if __name__ == "__main__":
    main()
