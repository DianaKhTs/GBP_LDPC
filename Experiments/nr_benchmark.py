"""Compare NR BG2 with projected-code optimization at matched low rates.

All evaluation graphs use the same sparse flooding sum-product decoder, channel,
numerical safeguards and stopping criteria. Rank-changing codes are explicitly marked as
unmatched comparisons.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import galois
import numpy as np
import torch

from GradientBP.bp_optimization import CalculateRank, OptimizeH
from Experiments.common import ROOT, ImplementationHashes, SelectDevice, WriteJson
from GradientBP.sparse_bp import SparseBP, RecoverLLR

GF2 = galois.GF(2)


def SourceHashes():
    """Record source implementation hashes in experiment metadata.

    Returns:
        dict: Source filenames mapped to SHA-256 hashes.
    """
    hashes = ImplementationHashes()
    for name in ("Experiments/nr_benchmark.py", "GradientBP/sparse_bp.py", "PrepareCodes/prepare_nr_codes.py"):
        hashes[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def LoadCase(case):
    """Load and verify one prepared BG2 code.

    Input:
        case (dict): Case name, input/transmitted lengths, lifting and RV.
    Returns:
        tuple: (arrays, metadata) from data/nr; rejects stale configurations
        or files whose checksum differs from the manifest.
    """
    manifest = json.loads((ROOT / "data/nr/manifest.json").read_text())
    meta = manifest["cases"][case["name"]]
    if any(meta[key] != value for key, value in case.items()):
        raise ValueError("NR configuration changed; rerun python -m PrepareCodes.prepare_nr_codes")
    path = ROOT / meta["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Prepared NR matrix checksum differs")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return arrays, meta


def DirectModel(H):
    """Derive an encoder for a directly transmitted binary code.

    Input:
        H (array or tensor): Parity-check matrix with E columns.
    Returns:
        dict: H, independent generator G, and identity transmission indices.
        Its actual information dimension follows GF(2) rank, not a label.
    """
    if isinstance(H, torch.Tensor):
        H = H.detach().cpu().numpy()
    H = np.asarray(H, dtype=np.uint8)
    G = np.asarray(GF2(H).null_space(), dtype=np.uint8)
    if not 0 < len(G) < H.shape[1] or np.any((G @ H.T) % 2):
        raise ValueError("Optimized code is trivial or its encoder is invalid")
    return dict(H=H, G=G, tx=np.arange(H.shape[1]), filler=np.array([], dtype=int))


@torch.no_grad()
def EvaluateModel(model, meta, settings, seed, device):
    """Measure transmitted-codeword BER/BLER under common decoding.

    Input:
        model (dict): H, G, tx (full-graph transmission indices), filler indices.
        meta (dict): Requested input/transmitted dimensions for rate matching.
        settings (dict): SNRs, iterations, batch size, filler prior and stopping limits.
        seed (int): Separate reproducible message/noise streams per SNR.
        device (torch.device): CPU/CUDA device.
    Returns:
        list[dict]: Error counts/rates, actual dimensions/rate, matched_rate,
        graph complexity and completion status for each SNR/iteration curve.
        BLER counts frames with any erroneous transmitted coded bit.
    """
    H, G, tx, filler = (model[key] for key in ("H", "G", "tx", "filler"))
    k, n = G.shape
    E = len(tx)
    rate = k / E
    if E != meta["transmitted_bits"] or not 0 < rate < 1:
        raise ValueError("Invalid model transmitted length/rate")
    graph = SparseBP(H, device, filler_llr=settings["filler_llr"])
    generator_matrix = torch.tensor(G.astype(np.float32), device=device)
    tx_device = torch.tensor(tx, dtype=torch.long, device=device)
    rows = []
    for index, snr in enumerate(settings["snrs"]):
        messages_rng = torch.Generator(device=device).manual_seed(seed + 2 * index)
        noise_rng    = torch.Generator(device=device).manual_seed(seed + 2 * index + 1)
        counters = {str(t): dict(frames=0, bit_errors=0, frame_errors=0)
                    for t in settings["bp_iterations"]}
        variance = 1 / (2 * rate * 10 ** (snr / 10))
        while True:
            pending = [t for t in settings["bp_iterations"] if
                       (counters[str(t)]["frames"] < settings["min_frames"] or
                        counters[str(t)]["frame_errors"] < settings["min_frame_errors"])
                       and counters[str(t)]["frames"] < settings["max_frames"]]
            if not pending:
                break
            batch    = min(settings["batch_size"], min(settings["max_frames"] - counters[str(t)]["frames"] for t in pending))
            messages = torch.randint(2, (batch, k), generator=messages_rng, device=device).float()
            full_bits = (messages @ generator_matrix).remainder(2)
            bits = full_bits[:, tx_device]
            noise = torch.randn((batch, E), generator=noise_rng, device=device)
            # Common sign-aligned Gaussian noise: valid AWGN conditional on
            # every codeword, with a reproducible coupling across encoders.
            symbols = 1 - 2 * bits
            channel_llr = 2 * symbols * (1 + variance ** .5 * noise) / variance
            recovered, known = RecoverLLR(channel_llr, tx, n, filler, settings["filler_llr"])
            outputs = graph.Decode(recovered, pending, known_zero=known)
            for t in pending:
                errors = (outputs[t][:, tx_device] < 0) != bits.bool()
                counters[str(t)]["frames"] += batch
                counters[str(t)]["bit_errors"] += int(errors.sum())
                counters[str(t)]["frame_errors"] += int(errors.any(dim=1).sum())
        print("  evaluation", snr, counters, flush=True)
        for t in settings["bp_iterations"]:
            c = counters[str(t)]
            ber = c["bit_errors"] / (c["frames"] * E)
            rows.append(dict(ebn0_db=float(snr), bp_iterations=t, n=E, k=k,
                                      rate=rate, requested_rate=meta["rate"],
                                      matched_rate=k == meta["k_prime"],
                                      decoder_variables=n, decoder_checks=H.shape[0],
                                      decoder_edges=graph.edges, edges_times_iterations=graph.edges*t,
                                      **c, bits=c["frames"]*E, ber=ber, bler=c["frame_errors"]/c["frames"],
                                      negative_log_ber=-np.log(ber).item() if ber else None,
                                      complete=c["frames"] >= settings["min_frames"] and
                                               c["frame_errors"] >= settings["min_frame_errors"]))
    return rows


def RunCase(case, config, device, directory, baseline_only=False):
    """Compare NR and projected-code optimization for one rate/length.

    Input:
        case/config (dict): Selected case and shared training/evaluation settings.
        device (torch.device): Compute device.
        directory (Path): Root output location; a case subfolder is created.
        baseline_only (bool): Skip optimization; evaluate NR and projected initial.
    Returns:
        dict: Scenario with all comparison curves and rank-specific histories.
        Writes metadata, matrices, per-profile scenarios and CSV.
    """
    arrays, meta = LoadCase(case)
    directory = directory / case["name"]
    directory.mkdir(parents=True, exist_ok=False)
    WriteJson(dict(case=meta, config=config, device=str(device),
                   torch_version=str(torch.__version__), numpy_version=np.__version__,
                   platform=platform.platform(), sources=SourceHashes()), directory / "metadata.json")
    H_initial = torch.tensor(arrays["H_projected"], dtype=torch.float32)
    initial_rank = CalculateRank(H_initial)
    #print(case["name"], "E", meta["transmitted_bits"], "rate", meta["rate"], flush=True)
    models = {
        "nr_bg2": dict(H=arrays["H_mother"], G=arrays["G_mother"],
                       tx=arrays["tx_indices"], filler=arrays["filler_indices"]),
        "projected_initial": dict(H=arrays["H_projected"], G=arrays["G_tx"],
                                  tx=np.arange(meta["transmitted_bits"]), filler=np.array([], dtype=int))
    }
    evaluation, histories, ranks = {}, {}, {}
    for name, model in models.items():
        evaluation[name] = EvaluateModel(model, meta, config["evaluation"], config["seed"] + 100000,
                                         device)
    if not baseline_only:
        for preserve_rank in config["rank_profiles"]:
            name = "rank_true" if preserve_rank else "rank_false"
            folder = directory / name
            folder.mkdir(parents=True, exist_ok=True)
            settings = dict(config["training"], preserve_rank=preserve_rank)
            optimized, _, history = OptimizeH(
                H_initial, max_steps=settings["max_steps"], samples_per_step=settings["samples_per_step"],
                batchSz=settings["batch_size"], bp_iterations=settings["bp_iterations"],
                max_candidates=settings["max_candidates"], snrVec=settings["snrs"],
                seed=config["seed"], preserve_rank=preserve_rank, device=device,
                nonzero_syndrome=settings["nonzero_syndrome"], zero_perturbation=settings["zero_perturbation"],
                sample_cache=settings["sample_cache"])
            final_rank = CalculateRank(optimized)
            if preserve_rank and final_rank != initial_rank:
                raise RuntimeError("Rank preservation failed")
            np.save(folder / "H_optimized.npy", optimized.cpu().numpy().astype(np.uint8))
            model = DirectModel(optimized)
            evaluation[name] = EvaluateModel(model, meta, config["evaluation"], config["seed"] + 100000,
                                             device)
            histories[name] = history
            ranks[name] = dict(initial=initial_rank, final=final_rank, preserve_rank=preserve_rank)
            WriteJson(dict(H_initial=H_initial.tolist(), H_optimized=optimized.cpu().tolist(),
                           evaluation={"nr_bg2": evaluation["nr_bg2"],
                                       "projected_initial": evaluation["projected_initial"],
                                       name: evaluation[name]},
                           history=history, settings=settings, case=meta, ranks=ranks[name]), folder / "scenario.json")
    result = dict(case=meta, evaluation=evaluation, training_histories=histories,
                  ranks=ranks, history=[], settings=config)
    WriteJson(result, directory / "scenario.json")
    rows = [dict(model=name, **row) for name, records in evaluation.items() for row in records]
    with (directory / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


def main():
    """Run configured low-rate cases on CPU or CUDA.

    Input:
        CLI --config, --case, --device, --output-dir, --smoke,
        --baseline-only.
    Returns:
        None. Saves each case's comparison tables, JSON results and matrices.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/nr_low_rate.json")
    parser.add_argument("--case", default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/nr_low_rate")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    cases = [case for case in config["cases"] if args.case == "all" or case["name"] == args.case]
    if not cases:
        raise ValueError("Unknown NR case")
    if config["comparison"]["channel"] != "AWGN":
        raise ValueError("Only AWGN is implemented")
    if set(config["rank_profiles"]) != {True, False}:
        raise ValueError("Configure both rank-preserving and unconstrained profiles")
    evaluation = config["evaluation"]
    if min(evaluation["min_frames"], evaluation["min_frame_errors"], evaluation["batch_size"]) < 1:
        raise ValueError("Evaluation counts must be positive")
    if evaluation["max_frames"] < evaluation["min_frames"]:
        raise ValueError("Evaluation cap is below minimum frame count")
    if args.smoke:
        config["training"].update(max_steps=1, samples_per_step=4, batch_size=2, max_candidates=2, snrs=[0])
        config["evaluation"].update(snrs=[0], batch_size=4, min_frames=8, min_frame_errors=1,
                                    max_frames=16)
        args.output_dir = args.output_dir / "smoke"
    device = SelectDevice(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    for case in cases:
        RunCase(case, config, device, args.output_dir, baseline_only=args.baseline_only)


if __name__ == "__main__":
    main()
