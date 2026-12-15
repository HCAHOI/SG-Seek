"""The state of the pairset a sgseek launcher has in flight (structure fields' addresses, pair tables, packed field
table) is one table per launcher (cuconstant.cuh DevPairset, dc_pairset_[buffer]), so launchers in one process run their
pairsets at once. A process-wide __constant__ for any of it would let one launcher's pairset
overwrite another's while its kernels run, with no error: this checks the source."""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "method/sgseek/src/libmycu"
SINGLETONS = ("dc_pm2dvfields_", "dc_pairq_", "dc_pairr_", "dc_packedqry_", "dc_packedalnqlen_")


def strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", text, flags=re.S))


def sources():
    return {p: strip_comments(p.read_text()) for p in SRC.rglob("*") if p.suffix in (".cu", ".cuh", ".h", ".cpp")}


def test_no_process_wide_pairset_state():
    bad = [(p.name, name) for p, text in sources().items() for name in SINGLETONS
           if re.search(r"\b" + name + r"(?!\w)", text)]
    assert not bad, bad


def test_pairset_state_written_only_through_its_buffer():
    bad = [p.name for p, text in sources().items()
           if re.search(r"cudaMemcpyToSymbol(?:Async)?\(\s*dc_pairset_", text) and p.name != "CuDeviceMemory.cu"]
    assert not bad, bad
    assert re.search(r"__constant__\s+DevPairset\s+dc_pairset_\[kPairsetBuffers\]", (SRC / "culayout/CuDeviceMemory.cu").read_text())
