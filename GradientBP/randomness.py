"""Derive reproducible RNG initializations from run, phase and step identities."""
import hashlib
import json


def DeriveSeed(rngRun, *components):
    """Mix a run initialization with its trial/phase/iteration identifiers.

    Input:
        rngRun (int): Root RNG initialization for one independent run.
        components: JSON-compatible identifiers, such as "training" and step.
    Returns:
        int: Stable nonnegative 63-bit seed for torch/Python generators.
        Hashing the full tuple avoids additive run/iteration collisions.
    """
    payload = json.dumps([int(rngRun), *components], separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)
