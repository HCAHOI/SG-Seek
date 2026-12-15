"""Execute benchmark commands and record timings, resources and raw artifacts."""
# Durations are seconds and memory is MB; unavailable measurements stay None.
from __future__ import annotations

import atexit
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence


import pynvml


SCHEMA_VERSION = 3


@dataclass(slots=True)
class CanonicalRecord:

    run_id: str
    algorithm: str
    variant: str
    algorithm_version: str
    workload: str
    dataset: str
    query_id: str | None
    target_id: str | None
    repeat: int
    # Repeats are zero-based; warmups use separate directories and are not counted.
    status: str
    failure_reason: str | None

    runtime_seconds: float
    peak_cpu_memory_mb: float | None
    peak_gpu_memory_mb: float | None
    # Metrics may be unavailable after a timeout; search results primarily report Fmax.
    tm_score: float | None = None
    tm_score_normalization: str = "shorter"
    rmsd_angstrom: float | None = None
    aligned_length: int | None = None
    reference_alignment_accuracy: float | None = None
    fmax: float | None = None
    raw_artifact: str = ""

    schema_version: int = SCHEMA_VERSION
    # Store the query count so timing summaries do not depend on the dataset directory.
    query_count: int | None = None
    # Batch records divide one measured batch total across its requested pairs.
    timing_scope: str = "command"
    batch_size: int | None = None
    query_length: int | None = None
    target_length: int | None = None
    index_build_seconds: float = 0.0
    index_build_artifact: str | None = None


    def validate(self) -> None:
        if self.runtime_seconds < 0:
            raise ValueError("runtime_seconds must be non-negative")
        if self.index_build_seconds < 0:
            raise ValueError("index_build_seconds must be non-negative")
        if self.timing_scope == "batch_amortized" and (type(self.batch_size) is not int or self.batch_size <= 0):
            raise ValueError("batch_amortized records require a positive batch_size")
        for name in ("tm_score", "reference_alignment_accuracy", "fmax"):
            value = getattr(self, name)
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.aligned_length is not None and self.aligned_length < 0:
            raise ValueError("aligned_length must be non-negative")
        if self.query_count is not None and (type(self.query_count) is not int or self.query_count <= 0):
            raise ValueError("query_count must be a positive integer")


    def to_json(self) -> str:
        # All fields are scalar values, so direct field access avoids asdict's recursive copying.
        self.validate()
        return json.dumps(
            {name: getattr(self, name) for name in _RECORD_FIELDS},
            sort_keys=True,
            separators=(",", ":"),
        )


_RECORD_FIELDS = tuple(CanonicalRecord.__dataclass_fields__)


@dataclass(slots=True)
class CommandResult:
    # A launch failure has no child return code.
    command: list[str]
    returncode: int | None
    status: str
    failure_reason: str | None
    runtime_seconds: float
    peak_cpu_memory_mb: float | None
    peak_gpu_memory_mb: float | None
    stdout_path: Path
    stderr_path: Path
    artifact_dir: Path
    index_build_seconds: float = 0.0
    index_build_artifact: str | None = None


def _in_process_tree(pid: int, process_group: int) -> bool:
    # Check the process group, then follow parent PIDs without revisiting a process.
    seen: set[int] = set()
    while pid > 1 and pid not in seen:
        seen.add(pid)
        try:
            if os.getpgid(pid) == process_group:
                return True
            fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
            # Process names can contain spaces; parse the parent PID after the final closing parenthesis.
            pid = int(fields[1])
        except (FileNotFoundError, IndexError, OSError, ValueError):
            return False
    return False


def _live_process_identity(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
        return fields[19] if fields[0] not in {"Z", "X"} else None  # starttime, Linux field 22
    except (OSError, IndexError):
        return None


def _terminate_process_tree(process: subprocess.Popen, grace_seconds: float = 5) -> None:
    # Nested runners create their own sessions. Snapshot descendants before terminating ancestors, then check start
    # times before each signal to guard against PID reuse.
    pending = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        identity = _live_process_identity(pid)
        if identity is not None and _in_process_tree(pid, process.pid):
            pending[pid] = identity
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, identity in pending.items():
            if _live_process_identity(pid) == identity:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + grace_seconds
        while pending:
            pending = {pid: identity for pid, identity in pending.items()
                       if _live_process_identity(pid) == identity}
            remaining = deadline - time.monotonic()
            if not pending or remaining <= 0:
                break
            time.sleep(min(0.05, remaining))
        if not pending:
            break
    if pending:
        raise RuntimeError(f"Timed-out command still has live descendants after SIGKILL: {list(pending)}")
    process.wait()


@lru_cache(maxsize=None)
def _gpu_handles(visible: str | None) -> tuple:
    # Keep NVML initialized across pairs; resolve only the selected devices.
    pynvml.nvmlInit()
    atexit.register(pynvml.nvmlShutdown)
    devices = visible.split(",") if visible is not None else map(str, range(pynvml.nvmlDeviceGetCount()))
    return tuple(
        pynvml.nvmlDeviceGetHandleByUUID(device.strip()) if device.strip().startswith("GPU-")
        else pynvml.nvmlDeviceGetHandleByIndex(int(device))
        for device in devices if device.strip() and device.strip() != "-1"
    )


class _GpuMemoryMonitor(threading.Thread):
    def __init__(self, process_group: int, interval_seconds: float, visible_devices: str | None = None):
        super().__init__(daemon=True)
        self.process_group = process_group
        self.interval_seconds = interval_seconds
        self.peak_mb: float | None = None
        self.error: str | None = None
        self._stop_event = threading.Event()
        try:
            self.handles = _gpu_handles(visible_devices)
        except (pynvml.NVMLError, ValueError) as error:
            self.handles = ()
            self.error = str(error)

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        if not self.handles:
            return
        while not self._stop_event.is_set():
            self._sample()
            self._stop_event.wait(self.interval_seconds)

    def _sample(self) -> None:
        try:
            values = [
                process.usedGpuMemory
                for handle in self.handles
                for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                if _in_process_tree(process.pid, self.process_group)
                and process.usedGpuMemory is not None
                and process.usedGpuMemory != pynvml.NVML_VALUE_NOT_AVAILABLE_ulonglong.value
            ]
            if values:
                self.peak_mb = max(self.peak_mb or 0.0, sum(values) / 1024**2)
        except pynvml.NVMLError as error:
            self.error = str(error)


# Convert peak RSS to MB from Linux KB or macOS bytes.
def _parse_peak_rss(path: Path) -> float | None:
    if not path.exists():
        return None
    text = path.read_text(errors="replace")
    linux = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
    if linux:
        return int(linux.group(1)) / 1024
    mac = re.search(r"(\d+)\s+maximum resident set size", text)
    if mac:
        return int(mac.group(1)) / (1024 * 1024)
    return None


def _process_failure(returncode: int, stderr_path: Path) -> str:
    stderr = stderr_path.read_text(errors="replace").lower()
    if "out of memory" in stderr or "cannot allocate memory" in stderr or "std::bad_alloc" in stderr:
        return f"oom: exit_code {returncode}"
    if "unsupported" in stderr:
        return f"unsupported_input: exit_code {returncode}"
    return f"exit_code: {returncode}"


def run_command(
    command: Sequence[str],
    artifact_dir: Path,
    *,
    cwd: Path | None = None,
    env: Mapping[str, str | None] | None = None,  # a None value unsets the variable
    timeout_seconds: float = 3600,
    gpu_sample_interval_ms: int = 100,
    monitor_gpu: bool = True,
) -> CommandResult:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = artifact_dir / "stdout.txt"
    stderr_path = artifact_dir / "stderr.txt"
    time_path = artifact_dir / "time.txt"
    execution_path = artifact_dir / "execution.json"
    command_list = [str(item) for item in command]
    execution = {
        "command": command_list,
        "cwd": str(cwd or Path.cwd()),
        "environment_overrides": dict(env or {}),
        "harness_timeout_seconds": timeout_seconds,
        "gpu_memory_sample_interval_ms": gpu_sample_interval_ms,
        "monitor_gpu": monitor_gpu,
    }
    # Save the command before launch and append its execution result after completion.
    execution_path.write_text(json.dumps(execution, indent=2) + "\n")
    measured_command = command_list
    executable = Path(command_list[0])
    if executable.is_absolute():
        executable_available = executable.exists()
    elif os.sep in command_list[0]:
        executable_available = ((cwd or Path.cwd()) / executable).exists()
    else:
        executable_available = shutil.which(command_list[0]) is not None
    if executable_available and platform.system() == "Linux" and Path("/usr/bin/time").exists():
        measured_command = ["/usr/bin/time", "-v", "-o", str(time_path), "--", *command_list]

    visible_devices = (env or {}).get("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
    monitor = _GpuMemoryMonitor(0, gpu_sample_interval_ms / 1000, visible_devices) if monitor_gpu else None
    start = time.perf_counter()
    returncode = None
    status, failure_reason = "failed", None
    peak_gpu_memory_mb = None
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        try:
            process = subprocess.Popen(
                measured_command, cwd=cwd, env={k: v for k, v in {**os.environ, **(env or {})}.items() if v is not None},
                stdout=stdout, stderr=stderr, start_new_session=True,
            )
        except OSError as error:
            end = time.perf_counter()
            failure_reason = f"launch_error: {error}"
        else:
            if monitor:
                monitor.process_group = process.pid
                monitor.start()
            try:
                returncode = process.wait(timeout=timeout_seconds)
                status = "ok" if returncode == 0 else "failed"
                if returncode != 0:
                    failure_reason = _process_failure(returncode, stderr_path)
                    if failure_reason.startswith("unsupported_input"):
                        status = "unsupported"
            except subprocess.TimeoutExpired:
                # Include nested commands that started another session.
                status = "timeout"
                failure_reason = f"timeout_after_seconds: {timeout_seconds}"
                _terminate_process_tree(process)
                returncode = process.returncode
            finally:
                # Stop timing at process exit, before joining the monitoring threads.
                end = time.perf_counter()
                if monitor:
                    monitor.stop()
                    monitor.join(timeout=6)
            peak_gpu_memory_mb = monitor.peak_mb if monitor else None

    result = CommandResult(
        command_list, returncode, status, failure_reason, end - start,
        _parse_peak_rss(time_path) if returncode is not None else None,
        peak_gpu_memory_mb, stdout_path, stderr_path, artifact_dir,
    )
    execution.update(asdict(result))
    execution["gpu_memory_error"] = monitor.error if monitor else None
    execution_path.write_text(json.dumps(execution, indent=2, default=str) + "\n")
    return result


class CpuMemoryMonitor(threading.Thread):
    """Sample simultaneous RSS of this benchmark process and all native descendants."""
    def __init__(self, interval_seconds: float):
        super().__init__(daemon=True)
        self.interval_seconds = interval_seconds
        self.peak_mb = None
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):
        if not Path('/proc/self/statm').exists():
            return
        while not self._stop_event.is_set():
            pending, seen, pages = [os.getpid()], set(), 0
            while pending:
                pid = pending.pop()
                if pid in seen:
                    continue
                seen.add(pid)
                try:
                    pages += int(Path(f'/proc/{pid}/statm').read_text().split()[1])
                    for task in Path(f'/proc/{pid}/task').iterdir():
                        pending.extend(map(int, (task / 'children').read_text().split()))
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue  # A child may exit while its /proc entries are being read.
            self.peak_mb = max(self.peak_mb or 0, pages * os.sysconf('SC_PAGE_SIZE') / 1024**2)
            self._stop_event.wait(self.interval_seconds)
