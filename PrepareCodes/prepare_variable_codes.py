"""Download and validate Array/MacKay LDPC matrices for length/rate experiments.

Retains all original check rows and records sources, checksums and GF(2) ranks
in data/variable_codes. Run with --offline to verify bundled files.
"""
import argparse
import hashlib
import json
from urllib.request import urlopen

import numpy as np
import torch

from GradientBP.bp_optimization import CalculateRank
from PrepareCodes.prepare_paper_codes import ROOT, RPTU, ReadAlist

SOURCES = {
    "array_121_60": (121, 60, "alists_array/ArrayCode_N121_K60_r0.50.alist"),
    "array_121_70": (121, 70, "alists_array/ArrayCode_N121_K70_r0.58.alist"),
    "array_121_80": (121, 80, "alists_array/ArrayCode_N121_K80_r0.66.alist"),
    "array_121_90": (121, 90, "alists_array/ArrayCode_N121_K90_r0.74.alist"),
    "array_169_96": (169, 96, "alists_array/ArrayCode_N169_K96_r0.57.alist"),
    "array_169_108": (169, 108, "alists_array/ArrayCode_N169_K108_r0.64.alist"),
    "array_169_120": (169, 120, "alists_array/ArrayCode_N169_K120_r0.71.alist"),
    "mackay_204_102": (204, 102, "alists_misc/MacKay_204.33.484.alist"),
    "mackay_408_204": (408, 204, "alists_misc/MacKay_408.33.844.alist"),
}


def PrepareCodes(offline=False):
    """Download missing ALISTs and validate each code's actual dimension.

    Input:
        offline (bool): Require existing local ALIST files when True.
    Returns:
        dict: Manifest entries; also saves raw ALISTs, matrices and manifest.
    """
    directory = ROOT / "data/variable_codes"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    manifest = {}
    for name, (n, k, relative_url) in SOURCES.items():
        url = RPTU + relative_url
        raw_path = directory / relative_url.rsplit("/", 1)[-1]
        if raw_path.exists():
            raw = raw_path.read_bytes()
        elif offline:
            raise FileNotFoundError(raw_path)
        else:
            with urlopen(url, timeout=60) as response:
                raw = response.read()
        digest = hashlib.sha256(raw).hexdigest()
        if name in previous and previous[name]["sha256_alist"] != digest:
            raise ValueError(f"Source checksum changed for {name}")
        H = ReadAlist(raw.decode("utf-8-sig"))
        rank = CalculateRank(torch.as_tensor(H.astype(np.int64)))
        if H.shape[1] != n or n - rank != k:
            raise ValueError(f"{name}: expected ({n},{k}), got shape {H.shape}, rank {rank}")
        raw_path.write_bytes(raw)
        matrix_path = directory / f"{name}.npy"
        np.save(matrix_path, H)
        manifest[name] = dict(n=n, k=k, rate=k/n, rank=rank, shape=list(H.shape),
                              edges=int(H.sum()), family=name.split("_")[0], url=url,
                              alist=str(raw_path.relative_to(ROOT)), sha256_alist=digest,
                              npy=str(matrix_path.relative_to(ROOT)),
                              sha256_matrix=hashlib.sha256(H.tobytes()).hexdigest())
        print(name, H.shape, "rank", rank, "rate", k/n, flush=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    PrepareCodes(parser.parse_args().offline)
