"""Reproduce the reported AWGN protocol for five LDPC rows of Tables 1/2.

The default launch includes the 15-trial Appendix A search. Author matrices,
exact trial seeds/settings and numerical conventions are not fully specified;
this independent implementation cannot guarantee the published BER values.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path

import torch

from Experiments.common import ROOT, Evaluate, LoadCode, SelectDevice, WriteJson, WriteTable
from Experiments.common import RunCode as RunMeasuredCode, TrialSettings


def RunCode(code, config, device, output_dir, search=True, baseline_only=False):
    """Run measured experiments and attach optional published BER references.

    Input:
        code (str): Code identifier.
        config (dict): Standalone article reproduction settings.
        device (torch.device): CPU/CUDA device.
        output_dir (Path): Root for per-code outputs.
        search (bool): Run the configured hyperparameter search when True.
        baseline_only (bool): Skip optimization when True.
    Returns:
        dict: Measured scenario. The standalone comparison CSV also contains
        published -ln(BER), blank for SNRs/iterations without reference scores.
    """
    settings = copy.deepcopy(config)
    settings["rngRun"] = config.get("rngRun", config.get("seed", 42))
    settings.setdefault("manifest", "data/paper/manifest.json")
    if settings["training"].get("preserve_rank", False):
        raise ValueError("The paper benchmark is unconstrained; use rank_preserved for the extension")
    settings["source_files"] = list(dict.fromkeys([
        *settings.get("source_files", ()), "Experiments/paper_reproduction.py"]))
    trials = [] if baseline_only else [
        dict(trial=index, seed=seed, training=training)
        for index, seed, training in TrialSettings(settings, search)]
    result = RunMeasuredCode(code, settings, device, Path(output_dir) / code,
                             search=search, baseline_only=baseline_only)
    references = json.loads((ROOT / "configs/paper_awgn_reference.json").read_text())
    reference_code = "ldpc_96_48" if code.startswith("ldpc_96_48_") else code
    rows = []
    for model, records in result["evaluation"].items():
        values_by_iteration = references["codes"].get(reference_code, {}).get(model, {})
        for record in records:
            reference = None
            values = values_by_iteration.get(str(record["bp_iterations"]))
            if values is not None and record["ebn0_db"] in references["snrs"]:
                reference = values[references["snrs"].index(record["ebn0_db"])]
            paper_ber = math.exp(-reference) if reference is not None else None
            measured_score = record["negative_log_ber"]
            rows.append(dict(code=code, model=model, **record,
                             paper_negative_log_ber=reference,
                             paper_ber=paper_ber,
                             delta_negative_log_ber=(measured_score - reference)
                             if measured_score is not None and reference is not None else None,
                             ber_ratio_to_paper=record["ber"] / paper_ber
                             if paper_ber is not None else None))
    directory = Path(output_dir) / code
    WriteTable(rows, directory / "comparison.csv")
    WriteJson(trials, directory / "trial_schedule.json")
    WriteJson(dict(
        paper="https://arxiv.org/html/2406.12900v2",
        scope="Five configured LDPC rows, BPSK/AWGN, Tables 1 and 2",
        exact_reproduction_verified=False,
        search_enabled=search and not baseline_only,
        trial_count=len(trials),
        selection=result.get("selection"),
        initial_rank=result["initial_rank"], final_rank=result.get("final_rank"),
        matrix_identification=result["provenance"].get("identification", "unverified"),
        all_evaluation_points_complete=all(row["complete"] for row in rows),
        unresolved=[
            "Exact author parity-check files are not uniquely identified by the paper",
            "The authors' exact 15 trial settings and random seeds are not disclosed",
            "Batch size, numerical guards, zero ties and convergence tolerance are not fully specified",
            "Paper reports eight GPUs; this runner uses one device per experiment",
            "Rank-changing training-rate normalization is not specified by the paper",
        ],
        choices=settings.get("implementation_choices", []),
    ), directory / "reproduction_report.json")
    return result


def main():
    """What it does: Read command-line options and launch the selected experiments.

    Input:
        Command-line arguments: --config, --code, --device, --output-dir,
        --smoke, --baseline-only and --appendix-search.

    Returns:
        None. Runs the selected codes and writes their experiment outputs.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper_awgn.json")
    parser.add_argument("--code", default="all")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/paper_awgn")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    search_group = parser.add_mutually_exclusive_group()
    search_group.add_argument("--appendix-search", dest="appendix_search", action="store_true",
                              help="Run the Appendix A search (default)")
    search_group.add_argument("--single-trial", dest="appendix_search", action="store_false",
                              help="Run only the main profile; differs from the tuned paper benchmark")
    parser.set_defaults(appendix_search=True)
    parser.add_argument("--seed", type=int, help="Independent run seed; authors' seeds are undisclosed")
    parser.add_argument("--selection-snrs", type=float, nargs="+",
                        help="SNRs for trial selection; default is the configured evaluation range")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.seed is not None:
        config["rngRun"] = args.seed
    if args.selection_snrs is not None:
        config["appendix_search"]["selection_snrs"] = args.selection_snrs
    if config["channel"] != "awgn":
        raise ValueError("This runner currently implements the AWGN benchmark only")
    if args.smoke:
        config["training"].update(max_steps=2, samples_per_step=64, batch_size=32, max_candidates=3)
        config["evaluation"].update(min_frames=64, min_frame_errors=2, max_frames=128,
                                    batch_size=32, progress_batches=2, snrs=[3, 4])
        config["appendix_search"]["trials"] = 2
        config["appendix_search"]["selection_snrs"] = [3, 4]
        args.output_dir = args.output_dir / "smoke"
    codes = config["codes"] if args.code == "all" else [args.code]
    if any(code not in config["codes"] and code not in ("ldpc_96_48_gf256", "ldpc_96_48_gf64") for code in codes):
        raise ValueError("Unknown code name")
    if config["training"].get("preserve_rank", False):
        raise ValueError("The paper benchmark requires preserve_rank=false")
    print("AWGN LDPC reproduction: " + (
        "baseline only" if args.baseline_only else
        f"{config['appendix_search']['trials']} training trials per code"
        if args.appendix_search else "single trial per code (no Appendix A search)"), flush=True)
    print("Independent implementation; exact published scores are not guaranteed.", flush=True)
    device = SelectDevice(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for code in codes:
        path = args.output_dir / code
        if path.exists():
            raise FileExistsError(f"{path} exists; choose a fresh --output-dir")
    for code in codes:
        RunCode(code, config, device, args.output_dir,
                search=args.appendix_search, baseline_only=args.baseline_only)
    if device.type == "cuda":
        print("Peak allocated GPU bytes:", torch.cuda.max_memory_allocated(device))


if __name__ == "__main__":
    main()
