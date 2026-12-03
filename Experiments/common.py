"""Shared LDPC matrix loading, training, search, evaluation and result I/O.

Supports the active experiments independently of published-score comparison.
"""
import copy
import csv
import itertools
import hashlib
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from GradientBP.bp_optimization import CalculateRank, OptimizeH
from GradientBP.bp_tensor import TensorBackPropagation
from GradientBP.encoder import ConstructGeneratorMatrix
from GradientBP.randomness import DeriveSeed

ROOT = Path(__file__).resolve().parents[1]


def WriteJson(value, path):
    """What it does: Write formatted JSON via a temporary file.

    Input:
        value: JSON-serializable data without NaN or infinity.
        path (str or Path): Destination JSON path.

    Returns:
        None. Creates parent directories and replaces the destination file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(temporary, path)


def WriteTable(rows, path):
    """Write evaluation records as a CSV table.

    Input:
        rows (list[dict]): Nonempty records with identical columns.
        path (Path): Destination CSV filename.
    Returns:
        None. Writes the table to disk.
    """
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def ImplementationHashes(extra_files=()):
    """Record the shared experiment and decoder source versions.

    Input:
        extra_files (sequence[str]): Additional experiment source paths under ROOT.
    Returns:
        dict[str, str]: Source filenames mapped to SHA-256 digests.
    """
    names = ("Experiments/common.py",
             "GradientBP/bp_optimization.py", "GradientBP/bp_tensor.py",
             "GradientBP/binarization.py", "GradientBP/encoder.py",
             "GradientBP/randomness.py")
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in dict.fromkeys((*names, *extra_files))}


def SelectDevice(name):
    """Select CPU/CUDA and disable reduced-precision TF32.

    Input:
        name (str): 'auto', 'cpu', 'cuda' or an indexed device such as 'cuda:1'.
            'auto' selects CUDA when available, otherwise CPU.

    Returns:
        torch.device: Selected device, with an explicit index for CUDA.
        Also sets the current CUDA device when applicable.
    """
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("This runner supports CPU and NVIDIA CUDA; MPS is not validated")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; install CUDA-enabled PyTorch or use --device cpu")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    # Avoid reduced-precision TF32/AMP changing binary decisions or gradients.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def LoadCode(code, manifest_path="data/paper/manifest.json"):
    """Load a matrix and check its checksum, shape and dimension.

    Input:
        code (str): Identifier listed in the selected matrix manifest.
        manifest_path (str or Path): Manifest path, relative to ROOT or absolute.

    Returns:
        tuple: (H, entry), where H is a CPU float32 tensor of shape (m, n)
        and entry is the matrix's source/checksum metadata dictionary.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest = json.loads(manifest_path.read_text())
    entry = manifest[code]
    H = np.load(ROOT / entry["npy"], allow_pickle=False)
    if hashlib.sha256(H.tobytes()).hexdigest() != entry["sha256_matrix"]:
        raise ValueError(f"Matrix checksum differs for {code}")
    rank = CalculateRank(torch.as_tensor(H))
    if H.shape != tuple(entry["shape"]) or rank != entry["rank"] or H.shape[1] - rank != entry["k"]:
        raise ValueError(f"Invalid matrix dimensions or rank for {code}")
    return torch.tensor(H, dtype=torch.float32), entry


@torch.no_grad()
def Evaluate(H, settings, rngRun, device):
    """Measure BER/BLER on random encoded messages over AWGN.

    Input:
        H (torch.Tensor): Binary parity-check matrix of shape (m, n).
        settings (dict): Evaluation SNRs, BP iteration counts, batch size,
            min_frames, min_frame_errors, max_frames and progress_batches.
            Both minimum targets must be reached unless the cap is hit.
        rngRun (int): Seed for message and unfiltered noise generation.
        device (torch.device): CPU or CUDA device for encoding and BP.

    Returns:
        list[dict]: One record per SNR/BP-iteration pair, containing code
        dimensions/rate, bit/frame counts, BER, BLER, negative_log_ber and
        complete (whether both stopping targets were reached).
    """
    if settings["min_frames"] < 1 or settings["min_frame_errors"] < 1:
        raise ValueError("Evaluation stopping targets must be positive")
    if settings["max_frames"] < settings["min_frames"] or settings["batch_size"] < 1:
        raise ValueError("Invalid evaluation cap/batch size")
    if not settings["snrs"] or not settings["bp_iterations"] or min(settings["bp_iterations"]) < 1:
        raise ValueError("Provide SNRs and positive BP iteration counts")
    if settings.get("progress_batches", 100) < 1:
        raise ValueError("Progress interval must be positive")
    G = ConstructGeneratorMatrix(H.cpu().numpy().astype(np.int64))
    k, n = G.shape
    if not 0 < k < n:
        raise ValueError("Evaluation requires a positive-dimensional, nontrivial code")
    rate = k / n
    matrix = torch.tensor(np.asarray(G), dtype=torch.float32, device=device)
    H_device = H.to(device)
    rows = []
    for snr in settings["snrs"]:
        iterations = settings["bp_iterations"]
        generator = torch.Generator(device=device).manual_seed(DeriveSeed(rngRun, "evaluation", float(snr)))
        counters = {str(t): dict(frames=0, bit_errors=0, frame_errors=0) for t in iterations}
        variance = 1 / (2 * rate * 10 ** (snr / 10))
        batch_index = 0
        while True:
            pending = [t for t in iterations if
                       (counters[str(t)]["frames"] < settings["min_frames"] or
                        counters[str(t)]["frame_errors"] < settings["min_frame_errors"])
                       and counters[str(t)]["frames"] < settings["max_frames"]]
            if not pending:
                break
            remaining = min(settings["max_frames"] - counters[str(t)]["frames"] for t in pending)
            batch = min(settings["batch_size"], remaining)
            messages = torch.randint(2, (batch, k), generator=generator, device=device).float()
            bits = (messages @ matrix).remainder(2)
            noise = torch.randn((batch, n), generator=generator, device=device)
            llr = 2 * (2 * bits - 1 + variance ** 0.5 * noise) / variance
            for t in pending:
                output = -TensorBackPropagation(-llr, H_device, t)
                if not torch.isfinite(output).all():
                    raise RuntimeError("Nonfinite evaluation BP output")
                errors = (output > 0) != bits.bool()
                c = counters[str(t)]
                c["frames"] += batch
                c["bit_errors"] += int(errors.sum())
                c["frame_errors"] += int(errors.any(dim=1).sum())
            batch_index += 1
            if batch_index % settings.get("progress_batches", 100) == 0:
                print(f"  evaluation {snr:g} dB: {counters}", flush=True)
        for t in iterations:
            c = counters[str(t)]
            ber = c["bit_errors"] / (c["frames"] * n)
            rows.append(dict(ebn0_db=float(snr), bp_iterations=t, n=n, k=k, rate=rate,
                                      **c, bits=c["frames"] * n, ber=ber,
                                      bler=c["frame_errors"] / c["frames"],
                                      negative_log_ber=-math.log(ber) if ber else None,
                                      complete=c["frames"] >= settings["min_frames"] and
                                               c["frame_errors"] >= settings["min_frame_errors"]))
        print(f"  finished evaluation at {snr:g} dB", flush=True)
    return rows


def WriteComparison(code, result, path):
    """Save measured initial/optimized decoding results as a CSV table.

    Input:
        code (str): Code identifier.
        result (dict): Scenario containing evaluation records by model.
        path (Path): Destination CSV filename.
    Returns:
        None. Writes measured BER/BLER and counts without article-score columns.
    """
    rows = [dict(code=code, model=model, **record)
            for model, records in result["evaluation"].items() for record in records]
    WriteTable(rows, path)


def TrialSettings(config, search):
    """Generate a main trial and optional hyperparameter-search variants.

    Input:
        config (dict): Configuration with rngRun, training and appendix_search
            settings, including the search factors and trial count.
        search (bool): If False, generate only the main training trial.

    Returns:
        iterator[tuple]: Yields (trial_index, data_seed, training_settings).
        Each settings dictionary is an independent copy.
    """
    base = config["training"]
    yield 0, DeriveSeed(config["rngRun"], "trial", 0), copy.deepcopy(base)
    if not search:
        return
    search_config = config["appendix_search"]
    upper = search_config.get("upper_snr", 7)
    choices = list(itertools.product(search_config["lower_snr"],
                                    search_config["nonzero_syndrome"],
                                    search_config["zero_perturbation"]))
    rng = random.Random(DeriveSeed(config["rngRun"], "search"))
    rng.shuffle(choices)
    for trial in range(1, search_config["trials"]):
        lower, conditioned, perturbed = choices[(trial - 1) % len(choices)]
        settings = copy.deepcopy(base)
        settings.update(snrs=list(range(lower, upper + 1)), nonzero_syndrome=conditioned,
                        zero_perturbation=perturbed)
        yield trial, DeriveSeed(config["rngRun"], "trial", trial), settings


def RunCode(code, config, device, directory, search=False, baseline_only=False):
    """Run baseline evaluation, training and comparison for one code.

    Input:
        code (str): Matrix identifier in the source manifest.
        config (dict): Full training, evaluation and trial-selection settings.
        device (torch.device): CPU or CUDA computation device.
        directory (Path): Exact fresh output directory for this code.
        search (bool): Include the configured hyperparameter trials.
        baseline_only (bool): Evaluate the initial H without training.
    Returns:
        dict: Selected measured scenario; also writes per-trial matrices,
        histories, metadata and initial/optimized BER/BLER CSV records.
    """
    if config.get("channel", "awgn") != "awgn":
        raise ValueError("This experiment supports AWGN only")
    selection_iterations = config.get("appendix_search", {}).get(
        "selection_bp_iterations", config["training"]["bp_iterations"])
    if not baseline_only and selection_iterations not in config["evaluation"]["bp_iterations"]:
        raise ValueError("Trial-selection BP count must be included in evaluation.bp_iterations")
    selection_snrs = config.get("appendix_search", {}).get(
        "selection_snrs", config["evaluation"]["snrs"])
    if not selection_snrs or len(set(selection_snrs)) != len(selection_snrs) or any(
        snr not in config["evaluation"]["snrs"] for snr in selection_snrs
    ):
        raise ValueError("Selection SNRs must be distinct evaluated SNRs")
    H, provenance = LoadCode(code, config["manifest"])
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=False)
    WriteJson(dict(config=config, matrix=provenance, device=str(device),
                   torch_version=str(torch.__version__), numpy_version=np.__version__,
                   platform=platform.platform(),
                   implementation=ImplementationHashes(config.get("source_files", ())),
                   gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None),
              output_dir / "metadata.json")
    evaluation_rng = DeriveSeed(config["rngRun"], "evaluation")
    baseline_rng = evaluation_rng if config.get("paired_evaluation", False) else DeriveSeed(config["rngRun"], "baseline")
    if not baseline_only:
        WriteJson([dict(trial=index, seed=seed, training=training)
                   for index, seed, training in TrialSettings(config, search)],
                  output_dir / "trial_schedule.json")
    baseline = Evaluate(H, config["evaluation"], baseline_rng, device)
    WriteJson(dict(evaluation={"initial": baseline}, history=[], H_initial=H.tolist()),
              output_dir / "baseline.json")
    if baseline_only:
        result = dict(H_initial=H.tolist(), initial_rank=provenance["rank"], history=[], evaluation={"initial": baseline},
                      rngRun=config["rngRun"], provenance=provenance)
        WriteJson(result, output_dir / "scenario.json")
        WriteComparison(code, result, output_dir / "comparison.csv")
        return result
    best_score, selected = math.inf, None
    rejected_trials = []
    for trial, seed, settings in TrialSettings(config, search):
        directory = output_dir / f"trial_{trial:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        optimized, _, history = OptimizeH(
            H, max_steps=settings["max_steps"], samples_per_step=settings["samples_per_step"],
            batchSz=settings["batch_size"], bp_iterations=settings["bp_iterations"],
            max_candidates=settings["max_candidates"], snrVec=settings["snrs"], seed=seed,
            preserve_rank=settings["preserve_rank"], device=device,
            nonzero_syndrome=settings["nonzero_syndrome"], zero_perturbation=settings["zero_perturbation"],
            sample_cache=settings["sample_cache"])
        final_rank = CalculateRank(optimized)
        if settings.get("preserve_rank", False) and final_rank != provenance["rank"]:
            raise RuntimeError("Rank preservation failed")
        WriteJson(history, directory / "history.json")
        np.save(directory / "H_optimized.npy", optimized.cpu().numpy().astype(np.uint8))
        training_call_seconds = time.perf_counter() - started
        evaluation = Evaluate(optimized.cpu(), config["evaluation"], evaluation_rng, device)
        result = dict(H_initial=H.tolist(), H_optimized=optimized.cpu().tolist(), history=history,
                      evaluation={"initial": baseline, "optimized": evaluation},
                      settings=settings, trial=trial, rngRun=config["rngRun"], training_rng=seed,
                      training_call_seconds=training_call_seconds,
                      provenance=provenance, initial_rank=provenance["rank"], final_rank=final_rank)
        selection_points = [r for r in evaluation
                            if r["bp_iterations"] == selection_iterations
                            and r["ebn0_db"] in selection_snrs]
        eligible = (len(selection_points) == len(selection_snrs)
                    and {r["ebn0_db"] for r in selection_points} == set(selection_snrs)
                    and all(r["complete"] for r in selection_points))
        score = sum(r["ber"] for r in selection_points) / len(selection_snrs) if eligible else None
        result["selection_eligibility"] = dict(
            eligible=eligible, mean_ber=score, snrs=selection_snrs,
            bp_iterations=selection_iterations)
        WriteJson(result, directory / "scenario.json")
        if not eligible:
            rejected_trials.append(trial)
            continue
        if score < best_score:
            best_score, selected = score, result
    if selected is None:
        WriteJson(dict(status="no_complete_trial", rejected_trials=rejected_trials,
                       snrs=selection_snrs, bp_iterations=selection_iterations),
                  output_dir / "selection_status.json")
        raise RuntimeError(
            f"No trial completed every model-selection point for {code}; "
            f"per-trial results are saved in {output_dir}. "
            "Increase the evaluation frame cap or narrow the selection SNR range.")
    selected["selection"] = dict(mean_ber=best_score, search=search,
                                  snrs=selection_snrs, bp_iterations=selection_iterations,
                                  rejected_incomplete_trials=rejected_trials,
                                  complete=all(r["complete"] for r in selected["evaluation"]["optimized"]),
                                  note="Selection uses evaluated BER; not an independent unbiased test score")
    WriteJson(selected, output_dir / "scenario.json")
    WriteComparison(code, selected, output_dir / "comparison.csv")
    return selected
