"""Prepare NR BG2 lifted graphs and their transmitted-code representations.

Downloads the standard shift table as distributed by NVIDIA Sionna, retains
source/license hashes, and builds the configured shortened/rate-matched codes.
This is a CRC-free LDPC-layer benchmark, not a complete NR transport stack.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import galois
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GF2 = galois.GF(2)
TABLE_URL = "https://raw.githubusercontent.com/NVlabs/sionna/main/src/sionna/phy/fec/ldpc/codes/5G_bg2.csv"
LICENSE_URL = "https://raw.githubusercontent.com/NVlabs/sionna/main/LICENSE"
LIFTING_SETS = (
    (2, 4, 8, 16, 32, 64, 128, 256), (3, 6, 12, 24, 48, 96, 192, 384),
    (5, 10, 20, 40, 80, 160, 320), (7, 14, 28, 56, 112, 224),
    (9, 18, 36, 72, 144, 288), (11, 22, 44, 88, 176, 352),
    (13, 26, 52, 104, 208), (15, 30, 60, 120, 240),
)


def LoadBaseGraph(path, z):
    """What it does: Read the BG2 shift table for a lifting size.

    Input:
        path (Path): Semicolon-separated Sionna/3GPP BG2 table.
        z (int): Allowed 3GPP lifting size.
    Returns:
        numpy.ndarray: (42, 52) shifts; -1 denotes a zero block.
    """
    sets = [i for i, values in enumerate(LIFTING_SETS) if z in values]
    if not sets:
        raise ValueError("Unsupported lifting size")
    base = np.full((42, 52), -1, dtype=int)
    with Path(path).open() as stream:
        rows = list(csv.reader(stream, delimiter=";"))[2:]
    row = 0
    for fields in rows:
        if not fields or not any(fields):
            continue
        if fields[0].strip():
            row = int(fields[0])
        col = int(fields[1])
        if not 0 <= row < 42 or not 0 <= col < 52 or base[row, col] != -1:
            raise ValueError("Invalid or duplicate BG2 table coordinate")
        base[row, col] = int(fields[2 + sets[0]])
    if np.count_nonzero(base >= 0) != 197:
        raise ValueError("Unexpected number of BG2 edges")
    return base


def LiftGraph(base, z):
    """What it does: Expand shifts into circulant permutation blocks.

    Input:
        base (numpy.ndarray): (42, 52) shift matrix.
        z (int): Circulant size; row i connects to column (i+shift) mod z.
    Returns:
        numpy.ndarray: Binary uint8 H of shape (42*z, 52*z).
    """
    H = np.zeros((42 * z, 52 * z), dtype=np.uint8)
    index = np.arange(z)
    for row, col in zip(*np.nonzero(base >= 0)):
        H[row * z + index, col * z + (index + base[row, col]) % z] = 1
    return H


def RateMatchIndices(k_prime, z, transmitted):
    """What it does: Select RV0 bits, omitting the first 2Z and filler bits.

    Input:
        k_prime (int): Independent LDPC input bits before filler insertion.
        z (int): Lifting size; padded systematic length is 10*z.
        transmitted (int): E, the actual number of channel bits.
    Returns:
        tuple: (tx_indices, filler_indices) in full 52*z graph coordinates.
        Circular selection supports repetition; no limited-buffer restriction.
    """
    if not 2 * z <= k_prime <= 10 * z or transmitted < 1:
        raise ValueError("Require 2Z <= Kprime <= 10Z and E > 0")
    filler = np.arange(k_prime, 10 * z)
    eligible = np.concatenate((np.arange(2 * z, k_prime), np.arange(10 * z, 52 * z)))
    return np.resize(eligible, transmitted), filler


def ProjectChecks(H, tx, filler, G_tx):
    """What it does: Eliminate hidden variables while limiting check fill-in.

    Input:
        H (array): Full binary NR checks; tx/filler (arrays): position maps.
        G_tx (array): Generator of transmitted codewords for validation.
    Returns:
        numpy.ndarray: Independent checks on transmitted variables only.
        Minimum-weight pivots retain more sparsity than a systematic null-space
        basis. Repeated transmissions use a generic null-space fallback.
    """
    if len(np.unique(tx)) != len(tx):
        return np.asarray(GF2(G_tx).null_space(), dtype=np.uint8)
    hidden = np.setdiff1d(np.arange(H.shape[1]), np.r_[tx, filler])
    A = np.concatenate((H[:, hidden], H[:, tx]), axis=1).copy()
    rank = 0
    for column in range(len(hidden)):
        candidates = rank + np.flatnonzero(A[rank:, column])
        if not len(candidates):
            raise ValueError("Hidden variables are not uniquely determined by transmitted bits")
        pivot = candidates[np.argmin(A[candidates, column:].sum(1))]
        A[[rank, pivot]] = A[[pivot, rank]]
        eliminate = rank + 1 + np.flatnonzero(A[rank+1:, column])
        A[eliminate] ^= A[rank]
        rank += 1
    return A[rank:, len(hidden):]


def BuildCode(case, table):
    """Build systematic NR encoding and a projected competitor.

    Input:
        case (dict): name, k_prime, transmitted_bits, lifting, rv=0, crc='none'.
        table (Path): BG2 CSV path.
    Returns:
        tuple: (arrays, metadata). Arrays contain H_mother, G_mother, G_tx,
        H_projected, tx_indices and filler_indices. The projected code has
        exactly the same transmitted codewords; its BP graph is different.
    """
    k, z, E = case["k_prime"], case["lifting"], case["transmitted_bits"]
    if case.get("rv", 0) != 0 or case.get("crc", "none") != "none":
        raise ValueError("Only RV0 and CRC-free code-layer experiments are implemented")
    kb = 10 if k > 640 else 9 if k > 560 else 8 if k > 192 else 6
    allowed = sorted(v for group in LIFTING_SETS for v in group)
    if z != next(v for v in allowed if kb * v >= k):
        raise ValueError("Configured lifting does not match BG2 selection rule")
    H = LiftGraph(LoadBaseGraph(table, z), z)
    # Solve the parity equations for every free input basis vector at once.
    parity = np.linalg.solve(GF2(H[:, 10*z:]), GF2(H[:, :k]))
    G = np.zeros((k, 52 * z), dtype=np.uint8)
    G[:, :k] = np.eye(k, dtype=np.uint8)
    G[:, 10*z:] = np.asarray(parity.T)
    if np.any((G @ H.T) % 2):
        raise ValueError("NR generator fails parity checks")
    tx, filler = RateMatchIndices(k, z, E)
    G_tx = G[:, tx]
    if np.linalg.matrix_rank(GF2(G_tx)) != k:
        raise ValueError("Rate matching is not injective for the selected input dimension")
    projected = ProjectChecks(H, tx, filler, G_tx)
    if (projected.shape != (E - k, E) or np.any((G_tx @ projected.T) % 2)
            or np.linalg.matrix_rank(GF2(projected)) != E-k):
        raise ValueError("Invalid projected transmitted code")
    arrays = dict(H_mother=H, G_mother=G, G_tx=G_tx, H_projected=projected,
                  tx_indices=tx, filler_indices=filler)
    unique_tx = np.unique(tx).size
    meta = dict(**case, base_graph=2, mother_bits=52*z, mother_checks=42*z,
                padded_input_bits=10*z, filler_bits=len(filler),
                punctured_prefix_bits=2*z, encoder_output_bits=50*z,
                additional_punctured_bits=52*z-len(filler)-unique_tx-2*z,
                total_punctured_bits=52*z-len(filler)-unique_tx,
                repeated_channel_bits=E-unique_tx, rate=k/E,
                eligible_bits=50*z-len(filler), limited_buffer=False,
                projected_edges=int(projected.sum()), mother_edges=int(H.sum()),
                projection_method="hidden-variable GF(2) elimination with minimum-weight pivots",
                scope="CRC-free LDPC-layer comparison; no scheduler or transport-block CRC")
    return arrays, meta


def PrepareNR(config_path, offline=False):
    """What it does: Download sources and prepare every configured NR case.

    Input:
        config_path (Path): NR experiment JSON containing a cases list.
        offline (bool): Require existing downloaded table/license if True.
    Returns:
        dict: Manifest with source hashes, case metadata and .npz hashes.
        Writes source files, code arrays and manifest.json under data/nr.
    """
    directory = ROOT / "data/nr"
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    sources = {}
    for name, url in (("5G_bg2.csv", TABLE_URL), ("LICENSE.sionna", LICENSE_URL)):
        path = directory / name
        if not path.exists():
            if offline:
                raise FileNotFoundError(path)
            with urlopen(url, timeout=60) as response:
                raw = response.read()
        else:
            raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        old = previous.get("sources", {}).get(name)
        if old and old["sha256"] != digest:
            raise ValueError("NR source checksum changed")
        if not path.exists():
            path.write_bytes(raw)
        sources[name] = dict(url=url, sha256=digest)
    manifest = dict(sources=sources, cases={})
    config = json.loads(Path(config_path).read_text())
    for case in config["cases"]:
        arrays, meta = BuildCode(case, directory / "5G_bg2.csv")
        path = directory / (case["name"] + ".npz")
        np.savez_compressed(path, **arrays)
        meta.update(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        manifest["cases"][case["name"]] = meta
        print(case["name"], "E", meta["transmitted_bits"], "rate", meta["rate"], flush=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/nr_low_rate.json")
    parser.add_argument("--offline", action="store_true")
    arguments = parser.parse_args()
    PrepareNR(arguments.config, arguments.offline)
