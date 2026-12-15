"""afdb_stream keeps the chosen keys' records from a streamed archive, keys and bytes as they were."""
import io
import subprocess
import sys
import tarfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "src/algorithms/sgseek/train/afdb_stream.py"


def _archive(tmp_path: Path) -> bytes:
    records = {0: b"AAA\n\0", 3: b"CC\n\0", 5: b"GGGG\n\0", 9: b"T\n\0"}
    files = {}
    for suffix in ("", "_ss", "_ca", "_h"):
        data, index, at = b"", "", 0
        for k, r in records.items():
            body = r if suffix != "_ca" else r.upper()
            index += f"{k}\t{at}\t{len(body)}\n"
            data += body
            at += len(body)
        files[f"afdb50{suffix}"] = data
        files[f"afdb50{suffix}.index"] = index.encode()
        files[f"afdb50{suffix}.dbtype"] = b"\0\0\0\0"
    files["afdb50.lookup"] = b"".join(f"{k}\tAF-{k}\t{k}\n".encode() for k in records)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name in sorted(files, key=lambda n: (not n.endswith((".index", ".dbtype", ".lookup")), n)):
            info = tarfile.TarInfo(name)
            info.size = len(files[name])
            tar.addfile(info, io.BytesIO(files[name]))
    return buf.getvalue()


def test_two_passes_keep_the_chosen_records(tmp_path):
    archive = _archive(tmp_path)
    run = lambda *a: subprocess.run([sys.executable, str(SCRIPT), *a], input=archive, capture_output=True, check=True)
    run("indexes", str(tmp_path / "idx"))
    assert (tmp_path / "idx" / "afdb50_ca.index").read_text().startswith("0\t0\t5\n")
    (tmp_path / "keys").write_text("3\n9\n")
    run("subset", str(tmp_path / "idx"), str(tmp_path / "keys"), str(tmp_path / "sub"))
    assert (tmp_path / "sub").read_bytes() == b"CC\n\0T\n\0"
    assert (tmp_path / "sub.index").read_text() == "3\t0\t4\n9\t4\t3\n"
    assert (tmp_path / "sub_ca").read_bytes() == b"CC\n\0T\n\0".upper()
    assert (tmp_path / "sub.lookup").read_text() == "3\tAF-3\t3\n9\tAF-9\t9\n"
