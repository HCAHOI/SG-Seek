"""alphabet_eval: CA angles, local classes, partner search, token strings and matrices, database I/O."""
import sys
from pathlib import Path

from algorithms.sgseek.index.alphabet_eval import ALPHABETS, selftest  # noqa: E402


def test_selftest_scenario():
    selftest()


def test_every_alphabet_is_symmetric_and_fits_its_letters():
    for name, (_tok, make, letters) in ALPHABETS.items():
        m = make()
        assert m.shape == (len(letters), len(letters)), name
        assert (m == m.T).all(), name
        assert len(letters) <= 20, name


def test_batched_delta_decoder_is_byte_identical_including_int32_overflow():
    import struct
    import numpy as np
    from algorithms.sgseek.index.alphabet_eval import decode_ca, decode_ca_fast
    rng = np.random.default_rng(13)
    for length in (2, 3, 7, 40, 701, 4096):
        starts = [-2147483648, 2147483647, 0]
        for limits in ((-32768, 32768), (32767, 32768), (-32768, -32767)):
            deltas = rng.integers(*limits, size=(3, length - 1), dtype=np.int16)
            encoded = b''.join(struct.pack('<i', start) + row.astype('<i2').tobytes()
                               for start, row in zip(starts, deltas)) + b'\0'
            original, fast = decode_ca(encoded, length), decode_ca_fast(encoded, length)
            assert original.dtype == fast.dtype and original.shape == fast.shape
            assert original.tobytes() == fast.tobytes()
    for length in (0, 1, 2, 40):
        encoded = rng.normal(size=3 * length).astype(np.float32).tobytes() + b'\0'
        assert decode_ca(encoded, length).tobytes() == decode_ca_fast(encoded, length).tobytes()
