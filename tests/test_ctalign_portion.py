"""sgseek's per-position buffer offsets are 64-bit, so device memory sizes the reference portion."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "method/sgseek/src"


def test_the_portion_is_not_capped_by_a_32_bit_index() -> None:
    # The per-position buffer limits are 64-bit, so device memory sizes the reference portion.
    memory = (SOURCE / "libmympbase/mplayout/CuMemoryBase.h").read_text()
    assert "LLONG_MAX / (maxnqrsperportion * maxnsteps * (nTDPAlignedPoss))" in memory
    assert "INT_MAX / (maxnqrsperportion * maxnsteps * (nTDPAlignedPoss))" not in memory
    assert "LLONG_MAX / totqrsposs" in memory
    # and the kernels form those offsets in that width
    assert "typedef long long int gtoff_t;" in (SOURCE / "libutil/mytype.h").read_text()
    writer = (SOURCE / "libmycu/cudp/btck2match.cu").read_text()
    assert "gtoff_t yofff = ((gtoff_t)qryndx * b.maxnsteps" in writer
    # and the DP forms its diagonal and bottom offsets in that width; an int here truncated them once a
    # portion passed ~80.5k reference positions
    dp = (SOURCE / "libmycu/cudp/tile_dp.cu").read_text()
    assert "const gtoff_t yofff = ((gtoff_t)q * a.ysteps + c) * dblen;" in dp
    assert "const gtoff_t doffs = nTDPDiagScoreSections * yofff, boffs = nTDPBottomScoreSections * yofff;" in dp
