"""The official PDB entries of the SCOP140 targets (RCSB), cached in <raw>/rcsb_pdb; reruns reuse completed downloads."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import time
from urllib.request import urlopen

def download(code: str, cache: Path) -> None:
    path = cache / f"{code}.pdb.gz"
    if path.exists():
        return
    for attempt in range(3):
        try:
            with urlopen(f"https://files.rcsb.org/download/{code.upper()}.pdb.gz", timeout=45) as response:
                raw = response.read()
            if b"ATOM  " not in gzip.decompress(raw):
                raise ValueError(f"{code}: no ATOM records")
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(raw)
            temporary.replace(path)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def download_all(source: Path) -> None:
    cache = source / "rcsb_pdb"
    cache.mkdir(parents=True, exist_ok=True)
    ids = next(source.rglob("pdb70_and_scope.list")).read_text().split()
    codes = sorted({identifier[:4] for identifier in ids})
    failures = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(download, code, cache): code for code in codes}
        for completed, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except (OSError, ValueError) as error:
                failures[futures[future]] = str(error)
                print(f"FAILED {futures[future]}: {error}", flush=True)
            if completed % 100 == 0:
                print(f"PDB sources {completed}/{len(codes)}; failures={len(failures)}", flush=True)
    report = {"total": len(codes), "downloaded": len(codes) - len(failures), "failures": failures}
    (cache / "downloads.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} PDB entries failed; rerun to retry them")
