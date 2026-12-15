"""Build DaliLite v5 locally with the SG-Seek benchmark patch. Do not redistribute the installation."""
from hashlib import file_digest, sha256
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

URL = "http://ekhidna2.biocenter.helsinki.fi/dali/DaliLite.v5.tar.gz"
SHA256 = "888869cdd536dea6591bcde32ea5b01f262beee2b4fcb0b5bafeaed151d63526"
PATCH = Path(__file__).with_suffix(".patch").resolve()


def install(destination: Path) -> None:
    stamp = ".sgseek-source"
    source = f"{SHA256} {sha256(PATCH.read_bytes()).hexdigest()}\n"
    if destination.exists():
        marker = destination / stamp
        if not marker.is_file() or marker.read_text() != source:
            raise FileExistsError(f"Refusing to overwrite {destination}; set SGSEEK_PATH_DALILITE to a new path")
        subprocess.run(["make", "-C", destination / "bin"], check=True)
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        archive = Path(tmp) / "DaliLite.v5.tar.gz"
        with urlopen(URL, timeout=60) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
        with archive.open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != SHA256:
                raise ValueError(f"DaliLite archive failed SHA-256 verification: {URL}")
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        tree = Path(tmp) / "DaliLite.v5"
        subprocess.run(["patch", "-p1", "-i", PATCH], cwd=tree, check=True)
        # Upstream ships precompiled executables and objects. Never reuse them.
        subprocess.run(["make", "-C", tree / "bin", "clean"], check=True)
        subprocess.run(["make", "-C", tree / "bin"], check=True)
        (tree / stamp).write_text(source)
        tree.rename(destination)


if __name__ == "__main__":
    install(Path(sys.argv[1]).resolve())
