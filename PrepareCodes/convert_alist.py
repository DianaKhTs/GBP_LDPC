"""Convert a validated binary ALIST file to a NumPy parity-check matrix."""
import argparse
from pathlib import Path
import numpy as np
from PrepareCodes.prepare_paper_codes import ReadAlist

ROOT = Path(__file__).resolve().parents[1]


def ConvertAlist(source, destination):
    """What it does: Validate an ALIST and save its binary matrix.

    Input:
        source (Path): ALIST file; destination (Path): output .npy file.
    Returns:
        numpy.ndarray: Parity-check matrix H with shape (checks, bits).
        Also writes the matrix to destination.
    """
    H = ReadAlist(Path(source).read_text())
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, H)
    return H


def main():
    """What it does: Convert the selected ALIST from the command line.

    Input:
        CLI --input and --output; defaults to the original 32/16 example.
    Returns:
        None. Saves the matrix and prints its shape.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "CCSDS_ldpc_n32_k16.alist")
    parser.add_argument("--output", type=Path, default=ROOT / "data/H_32_16.npy")
    args = parser.parse_args()
    print("Saved matrix:", ConvertAlist(args.input, args.output).shape)


if __name__ == "__main__":
    main()
