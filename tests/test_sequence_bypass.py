"""The sequence bypass's padded AA target: its provenance is checked before the prefilter reads it."""
from pathlib import Path

import pytest

from algorithms.sgseek.sequence_bypass import validate_target


def test_padding_contract(tmp_path):
    target = str(tmp_path / 'target')
    with pytest.raises(ValueError, match='separately built'):
        validate_target(target)
    Path(target + '.dbtype').write_bytes(b'a')
    Path(target + '.ready').write_text('structural padding')
    with pytest.raises(ValueError, match='provenance'):
        validate_target(target)
    Path(target + '.ready').write_text('BLOSUM62; mask=1; mask-prob=0.9\n')
    validate_target(target)
