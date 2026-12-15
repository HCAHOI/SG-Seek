"""Explicit preservation mode retains the exact temporary bytes."""
from pathlib import Path
from algorithms.sgseek.index.retention import remove,temporary_directory
def test_retained_file_and_temporary_directory(tmp_path,monkeypatch):
 monkeypatch.setenv('SGSEEK_RETAIN_BUILD_ARTIFACTS','1')
 source=tmp_path/'raw.bin';source.write_bytes(b'raw data');remove(source)
 assert not source.exists()
 kept,=(tmp_path/'retained-build').iterdir();assert kept.read_bytes()==b'raw data'
 with temporary_directory(dir=tmp_path) as name:
  p=Path(name)/'index.npy';p.write_bytes(b'index')
 assert p.read_bytes()==b'index'
