"""Prepare the LDPC matrices used by the paper-reproduction experiments.

Download missing ALIST files, validate their adjacency lists and GF(2) ranks,
and save NumPy matrices plus a source/checksum manifest in data/paper.
Original check rows, including dependent rows, are retained for BP.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from GradientBP.bp_optimization import CalculateRank
import torch

ROOT = Path(__file__).resolve().parents[1]
RPTU = "https://rptu.de/fileadmin/chaco/public/"
ECCT = "https://raw.githubusercontent.com/yoniLc/ECCT/main/Codes_DB/"
SOURCES = {
    "ldpc_32_16": (32, 16, RPTU + "alists_ccsds/CCSDS_ldpc_n32_k16.alist"),
    "ldpc_96_48": (96, 48, RPTU + "alists_misc/LDPC_N96_K48_P8_set0_dmin10.txt"),
    "ldpc_121_60": (121, 60, ECCT + "LDPC_N121_K60.alist"),
    "ldpc_121_80": (121, 80, ECCT + "LDPC_N121_K80.alist"),
    "ldpc_128_64": (128, 64, RPTU + "alists_nonbinary/LDPC_N128_K64_GF256_bi.alist"),
    # Additional candidate for baseline identification; not silently substituted.
    "ldpc_96_48_gf256": (96, 48, RPTU + "alists_nonbinary/LDPC_N96_K48_GF256_d1_bi.alist"),
    "ldpc_96_48_gf64": (96, 48, RPTU + "alists_nonbinary/LDPC_N96_K48_GF64_BI.alist"),
}


def ReadAlist(text):
    """What it does: Convert and validate a binary ALIST representation.

    Input:
        text (str): ALIST contents with headers, column and row adjacency lists.

    Returns:
        numpy.ndarray: Binary uint8 parity-check matrix H, shape (m, n),
        where m is the number of checks and n is the codeword length.
    """
    lines = [list(map(int, line.split())) for line in text.splitlines() if line.strip()]
    n, m = lines[0]
    if len(lines) < 4 + n + m:
        raise ValueError("ALIST must contain both column and row adjacency lists")
    H = np.zeros((m, n), dtype=np.uint8)
    for col, entries in enumerate(lines[4:4+n]):
        indices = [x for x in entries if x]
        if len(indices) != len(set(indices)) or any(x < 1 or x > m for x in indices):
            raise ValueError("Invalid column adjacency list")
        H[np.array(indices, dtype=int) - 1, col] = 1
    other = np.zeros_like(H)
    for row, entries in enumerate(lines[4+n:4+n+m]):
        indices = [x for x in entries if x]
        if len(indices) != len(set(indices)) or any(x < 1 or x > n for x in indices):
            raise ValueError("Invalid row adjacency list")
        other[row, np.array(indices, dtype=int) - 1] = 1
    if not np.array_equal(H, other):
        raise ValueError("ALIST row and column lists disagree")
    if not np.array_equal(H.sum(0), lines[2]) or not np.array_equal(H.sum(1), lines[3]):
        raise ValueError("ALIST degree metadata disagrees with matrix")
    return H


def PrepareCodes(offline=False):
    """Prepare all source matrices and write their manifest.

    Input:
        offline (bool): If True, require local ALISTs; otherwise download
            missing files from SOURCES. Existing source checksums are checked.

    Returns:
        dict: Code names mapped to source URLs, checksums, file paths, shapes,
        dimensions, GF(2) ranks and edge counts. Also writes ALISTs, .npy files
        and manifest.json under data/paper.
    """
    directory = ROOT / "data/paper"
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest = {}
    for name, (n, k, url) in SOURCES.items():
        # Keep the source filename so different candidate sources cannot collide.
        raw_path = directory / url.rsplit("/", 1)[-1]
        if not raw_path.exists():
            if offline:
                raise FileNotFoundError(raw_path)
            with urlopen(url, timeout=60) as response:
                raw = response.read()
        else:
            raw = raw_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if name in previous and previous[name]["url"] == url and previous[name]["sha256_alist"] != digest:
            raise ValueError(f"Source checksum changed for {name}")
        H = ReadAlist(raw.decode("utf-8-sig"))
        rank = CalculateRank(torch.as_tensor(H.astype(np.int64)))
        if H.shape[1] != n or n - rank != k:
            raise ValueError(f"{name}: expected ({n},{k}); got H={H.shape}, rank={rank}")
        if not raw_path.exists():
            raw_path.write_bytes(raw)
        np.save(directory / f"{name}.npy", H)
        manifest[name] = dict(url=url, sha256_alist=digest,
                              alist=str(raw_path.relative_to(ROOT)),
                              sha256_matrix=hashlib.sha256(H.tobytes()).hexdigest(),
                              shape=list(H.shape), n=n, k=k, rank=rank, edges=int(H.sum()),
                              identification="candidate; verify original-code BER against paper",
                              npy=f"data/paper/{name}.npy")
        print(name, H.shape, "rank", rank, flush=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    PrepareCodes(parser.parse_args().offline)
