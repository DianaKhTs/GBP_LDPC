"""Run paired LDPC experiments with preserve_rank=False and preserve_rank=True.

Both profiles inherit the shared rank-experiment configuration and use matching rngRuns/budgets.
Each profile has its own final outputs. A CSV compares ranks, code
rates, BER and BLER. The rank-preserving profile is an extension to the paper.
"""
import argparse
import copy
import csv
import json
import os
from pathlib import Path

import torch

from GradientBP.bp_optimization import CalculateRank
from Experiments.common import ROOT, RunCode, SelectDevice, WriteJson


def MakeProfile(base, experiment, rngRun, smoke=False):
    """Build one rank experiment from shared settings.

    Input:
        base (dict): Shared rank-experiment configuration.
        experiment (dict): Profile name and preserve_rank boolean.
        rngRun (int): Training/evaluation rngRun shared by the paired profiles.
        smoke (bool): If True, use small training/evaluation budgets.

    Returns:
        dict: Independent configuration with the selected rank constraint.
    """
    config = copy.deepcopy(base)
    config.setdefault("manifest", "data/paper/manifest.json")
    config["rngRun"] = rngRun
    config["training"]["preserve_rank"] = experiment["preserve_rank"]
    config["description"] = experiment["name"] + ": " + base["description"]
    config["implementation_choices"] = [
        choice for choice in config.get("implementation_choices", [])
        if not choice.startswith("No rank, degree or density constraint")
    ]
    config["implementation_choices"].append(
        "Reject candidates whose GF(2) rank differs from initial H"
        if experiment["preserve_rank"] else "No rank constraint (paper-style search)"
    )
    if smoke:
        config["training"].update(max_steps=2, samples_per_step=64, batch_size=32, max_candidates=3)
        config["evaluation"].update(min_frames=64, min_frame_errors=2, max_frames=128,
                                    batch_size=32, progress_batches=2, snrs=[3, 4])
        config["appendix_search"]["trials"] = 2
        config["appendix_search"]["selection_snrs"] = [3, 4]
    return config


def SaveComparison(output_dir, profiles, rngRun):
    """Rebuild one run's table from every saved code/profile scenario.

    Input:
        output_dir (Path): Root containing rngRun/profile/code output folders.
        profiles (list[dict]): Experiment names and preserve_rank flags.
        rngRun (int): Single experiment rngRun.

    Returns:
        Path: CSV path. Each row records one optimized-code SNR/BP result,
        initial/final rank, k/rate, profile flag, counts and completion status.
    """
    rows = []
    for profile in profiles:
        folder = output_dir / f"rngRun_{rngRun}" / profile["name"]
        for path in sorted(folder.glob("*/scenario.json")):
            code = path.parent.name
            result = json.loads(path.read_text())
            initial = torch.tensor(result["H_initial"])
            final = torch.tensor(result["H_optimized"])
            initial_rank, final_rank = CalculateRank(initial), CalculateRank(final)
            if profile["preserve_rank"] and initial_rank != final_rank:
                raise RuntimeError(f"Rank preservation failed for {path}")
            baseline = {(r["ebn0_db"], r["bp_iterations"]): r
                        for r in result["evaluation"]["initial"]}
            for row in result["evaluation"]["optimized"]:
                original = baseline[(row["ebn0_db"], row["bp_iterations"])]
                rows.append(dict(rngRun=rngRun, profile=profile["name"], code=code,
                                 preserve_rank=profile["preserve_rank"],
                                 initial_rank=initial_rank, final_rank=final_rank,
                                 ranks_equal=initial_rank == final_rank,
                                 initial_k=initial.shape[1] - initial_rank,
                                 final_k=row["k"], initial_rate=original["rate"],
                                 final_rate=row["rate"],
                                 training_seconds=sum(r.get("elapsed_seconds", 0) for r in result["history"]),
                                 optimization_steps=len(result["history"]),
                                 ebn0_db=row["ebn0_db"], bp_iterations=row["bp_iterations"],
                                 initial_ber=original["ber"], initial_bler=original["bler"],
                                 optimized_ber=row["ber"], optimized_bler=row["bler"],
                                 frames=row["frames"], frame_errors=row["frame_errors"],
                                 complete=row["complete"] and original["complete"]))
    path = output_dir / f"rngRun_{rngRun}" / "rank_comparison.csv"
    if rows:
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    return path
    
    
def main(preserve_rank=None):
    """Launch selected rank profiles for one rngRun and save raw comparisons.

    preserve_rank selects one fixed profile when called by a standalone
    experiment. None retains the paired launcher for existing commands.

    Input:
        CLI: --config, --code, --device, --rngRun, --output-dir,
        --smoke and --appendix-search. The shell launcher repeats this per rngRun.

    Returns:
        None. Writes one rngRun's results and rank_comparison.csv; no averaging.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/rank_comparison.json")
    parser.add_argument("--code", default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--rngRun", "--seed", dest="rngRun", type=int,
                        help="Run seed, shared with paper_reproduction --seed (default 42)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/rank_comparison")
    parser.add_argument("--smoke", action="store_true")
    search_group = parser.add_mutually_exclusive_group()
    search_group.add_argument("--appendix-search", dest="appendix_search", action="store_true",
                              help="Run the 15-trial paper search (default)")
    search_group.add_argument("--single-trial", dest="appendix_search", action="store_false",
                              help="Disable search for both profiles")
    parser.set_defaults(appendix_search=True)
    parser.add_argument("--selection-snrs", type=float, nargs="+",
                        help="SNRs used to select the winning trial; same option as paper_reproduction")
    args = parser.parse_args()
    
    comparison = json.loads(args.config.read_text())
    base = json.loads((ROOT / comparison["base_config"]).read_text())
    if args.selection_snrs is not None:
        base["appendix_search"]["selection_snrs"] = args.selection_snrs
    profiles = comparison["experiments"]
    if len(profiles) != 2 or {p["preserve_rank"] for p in profiles} != {True, False}:
        raise ValueError("Configure exactly two profiles: preserve_rank true and false")
    if len({p["name"] for p in profiles}) != 2 or any(
        Path(p["name"]).name != p["name"] or p["name"] in ("", ".", "..") for p in profiles
    ):
        raise ValueError("Profile names must be distinct folder names")
    selected_profiles = profiles if preserve_rank is None else [
        profile for profile in profiles if profile["preserve_rank"] == preserve_rank
    ]
    rngRun = args.rngRun if args.rngRun is not None else comparison["rngRun"]
    codes = base["codes"] if args.code == "all" else [args.code]
    if any(code not in base["codes"] for code in codes):
        raise ValueError("Unknown code")
    print(f"Rank experiment: seed={rngRun}, " + (
        f"{base['appendix_search']['trials']} trials per code/profile"
        if args.appendix_search and not args.smoke else
        "2 smoke trials per code/profile" if args.appendix_search else
        "single trial per code/profile"), flush=True)
    device = SelectDevice(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        
    output_dir = args.output_dir / "smoke" if args.smoke else args.output_dir
    for profile in selected_profiles:
        for code in codes:
            path = output_dir / f"rngRun_{rngRun}" / profile["name"] / code
            if path.exists():
                raise FileExistsError(f"{path} exists; choose a fresh --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    for profile in selected_profiles:
        config = MakeProfile(base, profile, rngRun, args.smoke)
        directory = output_dir / f"rngRun_{rngRun}" / profile["name"]
        directory.mkdir(parents=True, exist_ok=True)
        WriteJson(config, directory / "config.json")
        for code in codes:
            RunCode(code, config, device, directory / code, search=args.appendix_search)
        SaveComparison(output_dir, profiles, rngRun)


if __name__ == "__main__":
    main()
