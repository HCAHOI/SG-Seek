"""Timeout cleanup includes nested run_command sessions and TERM-resistant children."""
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from benchmark.core import run_command


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process-tree cleanup")
def test_timeout_kills_nested_session_but_not_unrelated_process(tmp_path):
    pidfile = tmp_path / "child.pid"
    process = tmp_path / "process.py"
    process.write_text(
        "import os, signal, time\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"Path({str(pidfile)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    nested = tmp_path / "nested.py"
    nested.write_text(
        "from pathlib import Path\n"
        "from benchmark.core import run_command\n"
        f"run_command([{sys.executable!r}, {str(process)!r}], Path({str(tmp_path / 'inner')!r}), "
        "timeout_seconds=60, monitor_gpu=False)\n"
    )
    # This process must not be touched by cleanup of the measured command's tree.
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 start_new_session=True)
    try:
        result = run_command([sys.executable, str(nested)], tmp_path / "outer",
                             timeout_seconds=1, monitor_gpu=False,
                             env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
        assert result.status == "timeout"
        child = int(pidfile.read_text())
        # A killed orphan may briefly remain a zombie until the system reaper collects it.
        stat = Path(f"/proc/{child}/stat")
        assert not stat.exists() or stat.read_text().rpartition(")")[2].split()[0] == "Z"
        assert unrelated.poll() is None
    finally:
        unrelated.kill()
        unrelated.wait()
        if pidfile.exists():
            try:
                os.kill(int(pidfile.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
