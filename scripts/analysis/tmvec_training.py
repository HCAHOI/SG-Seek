"""Read only the selected Swiss-large training member from the authors' public ZIP.

Size before launch: 320M pair rows, ~3 min download/decompression projection, one streaming
CPU worker under full-node locks, 5,477 MB parquet output plus small receipts. No CRC/hash checks.
"""
from pathlib import Path
import argparse
import json
import os
import struct
import subprocess
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

from benchmark import analysis as t
from benchmark.config import path  # noqa: E402

W = t.W
B = path("tmvec")
ROOT = B / "training"
MEMBER = "swiss_under_1000_320M.parquet"
COMPRESSED = 3896437204
UNCOMPRESSED = 5476855609
URL = "https://zenodo.org/records/8038377/files/Archive.zip?download=1"


def selected_member(path):
    """Parallel byte-range transfer of the first ZIP member, then one streaming inflate."""
    total, parts = 3896437339, 16
    directory = ROOT / "compressed-parts"
    directory.mkdir(exist_ok=True)
    spans = [(total * i // parts, total * (i + 1) // parts) for i in range(parts)]
    def transfer(i):
        lo, hi = spans[i]
        out = directory / f"part-{i:02d}"
        if out.exists() and out.stat().st_size == hi - lo:
            return
        request = urllib.request.Request(URL + f"&tmvec_part={i}", headers={"Range": f"bytes={lo}-{hi - 1}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=120) as response, out.open("wb") as f:
                    if response.status != 206:
                        raise ValueError("server did not honor selected-member range")
                    while block := response.read(1 << 20):
                        f.write(block)
                if out.stat().st_size != hi - lo:
                    raise ValueError("incomplete selected-member range")
                t.log(f"TRAINING RANGE {i + 1}/{parts} bytes={hi - lo}")
                return
            except Exception:
                if attempt == 2:
                    raise
    with ThreadPoolExecutor(parts) as pool:
        list(pool.map(transfer, range(parts)))
    if path.exists():
        path.rename(path.with_suffix(".parquet.partial-stream"))
    decoder = zlib.decompressobj(-15)
    remaining = COMPRESSED
    with path.open("wb") as out:
        for i in range(parts):
            with (directory / f"part-{i:02d}").open("rb") as f:
                if i == 0:
                    header = f.read(30)
                    signature, _, flags, method, _, _, _, _, _, n, e = struct.unpack("<4s5H3I2H", header)
                    filename, extra = f.read(n).decode(), f.read(e)
                    if signature != b"PK\x03\x04" or method != 8 or filename != MEMBER:
                        raise ValueError("unexpected selected ZIP member")
                while remaining and (block := f.read(min(1 << 23, remaining))):
                    remaining -= len(block)
                    out.write(decoder.decompress(block))
        out.write(decoder.flush())
    if remaining or path.stat().st_size != UNCOMPRESSED:
        raise ValueError("selected training-member output byte count mismatch")


def main():
    t.R = B
    ROOT.mkdir(exist_ok=True)
    with t.exclusive():
        while True:
            foreign = t.foreign_load(10)
            if os.getloadavg()[0] < 2 and foreign < 2 and not t.gpu_apps() and not t.own_busy():
                break
            t.log(f"WAIT training-download load={os.getloadavg()} foreign={foreign:.2f}")
            time.sleep(30)
        uv = "uv"
        py = B / "env/bin/python"
        subprocess.run([str(uv), "pip", "install", "--python", str(py), "pyarrow==17.0.0"], check=True)
        path = ROOT / MEMBER
        began = time.monotonic()
        if not path.exists() or path.stat().st_size != UNCOMPRESSED:
            selected_member(path)
        import pyarrow.parquet as pq
        file = pq.ParquetFile(path)
        info = dict(source=URL, selected_member=MEMBER, local_path=str(path),
             compressed_bytes=COMPRESSED, output_bytes=path.stat().st_size,
             download_and_decompression_seconds=time.monotonic() - began,
             rows=file.metadata.num_rows, row_groups=file.metadata.num_row_groups,
             schema=str(file.schema_arrow), column_names=file.schema_arrow.names,
             first_rows=file.read_row_group(0).slice(0, 3).to_pylist(),
             hash_checks=False, unrelated_members_downloaded=False)
        t.save(ROOT / "manifest.json", info)
        t.log("TRAINING MEMBER READY " + json.dumps(info, default=str))


if __name__ == "__main__":
    main()
