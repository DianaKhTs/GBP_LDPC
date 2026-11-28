"""Optional standalone comparison against the article's published AWGN scores.

The active rank and variable-rate experiments use common.py directly and
do not depend on this module.
"""
import argparse
import copy
import json
import os
from pathlib import Path

import torch

from Experiments.common import ROOT, Evaluate, LoadCode, SelectDevice, WriteJson, WriteTable
from Experiments.common import RunCode as RunMeasuredCode


def RunCode(code, config, device, output_dir, search=False, baseline_only=False):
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
            rows.append(dict(code=code, model=model, **record,
                             paper_negative_log_ber=reference))
    WriteTable(rows, Path(output_dir) / code / "comparison.csv")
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
    parser.add_argument("--appendix-search", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config["channel"] != "awgn":
        raise ValueError("This runner currently implements the AWGN benchmark only")
    if args.smoke:
        config["training"].update(max_steps=2, samples_per_step=64, batch_size=32, max_candidates=3)
        config["evaluation"].update(min_frames=64, min_frame_errors=2, max_frames=128,
                                    batch_size=32, progress_batches=2, snrs=[3, 4])
        config["appendix_search"]["trials"] = 2
        args.output_dir = args.output_dir / "smoke"
    codes = config["codes"] if args.code == "all" else [args.code]
    if any(code not in config["codes"] and code not in ("ldpc_96_48_gf256", "ldpc_96_48_gf64") for code in codes):
        raise ValueError("Unknown code name")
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
