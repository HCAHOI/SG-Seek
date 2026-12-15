#!/usr/bin/env python3
"""frame_seeds with the bands from min-TM 0.3: the same subcommands and options.

    python -m algorithms.sgseek.train.gaps fit-gaps ...   (frame_seeds' subcommands and arguments)
"""
import sys
from pathlib import Path

from algorithms.sgseek.train import frame_seeds as fs

fs.BANDS = ((0.3, 0.4), (0.4, 0.5), (0.5, 0.7), (0.7, 1.01))

if __name__ == "__main__":
    sys.exit(fs.main())
