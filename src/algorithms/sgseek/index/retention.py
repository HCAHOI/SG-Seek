"""Opt-in preservation of intermediate build artifacts without changing active paths."""
import contextlib,os,tempfile,time
from pathlib import Path
def remove(path):
    path=Path(path)
    if not path.exists() and not path.is_symlink():return
    if os.environ.get('SGSEEK_RETAIN_BUILD_ARTIFACTS')=='1':
        dest=path.parent/'retained-build';dest.mkdir(exist_ok=True)
        path.rename(dest/(path.name+'.'+str(time.time_ns())))
    else:path.unlink()

@contextlib.contextmanager
def temporary_directory(**kwargs):
    if os.environ.get('SGSEEK_RETAIN_BUILD_ARTIFACTS')=='1':
        yield tempfile.mkdtemp(**kwargs)
    else:
        with tempfile.TemporaryDirectory(**kwargs) as directory:yield directory
