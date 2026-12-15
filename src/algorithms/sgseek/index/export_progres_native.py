#!/usr/bin/env python3
"""Progres's weights for sgseek's segment search (run.py --segment-engine=native): segment_index.export_native
into <weights>.native beside the weights, once per weights file."""
import sys
from pathlib import Path

from algorithms.sgseek import segment_index  # noqa: E402
from algorithms.sgseek.run import native_weights  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        raise SystemExit(__doc__)
    print(segment_index.export_native(argv[0], native_weights(argv[0])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
