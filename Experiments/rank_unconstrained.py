"""Run the paper AWGN LDPC protocol without GF(2) rank preservation.

Defaults: all five LDPC codes, 15 search trials, seed 42. The paired scripts
share configs/paper_awgn.json and differ only in the rank constraint.
Launch: python -m Experiments.rank_unconstrained --device cuda --seed 42
"""
from Experiments.rank_comparison import main as _run


def main():
    _run(preserve_rank=False)


if __name__ == "__main__":
    main()
