"""The timing protocol of the paper's measurements: one timed job at a time on the machine, every CPU thread given to
it, GPU methods on one GPU, the files it reads warmed into the page cache first.

Other users' CPU load is read for a minute before the start and every 30 s during the run; a start waits while it
exceeds 2 threads, our own other jobs run or the GPUs are busy, and a run whose foreign load ever exceeded 4 threads
is run once more (the flagged attempt is kept as *.flagged-1). A job is killed, with its whole process tree, at its
timeout. Each job leaves rows/<run_id>.json (its receipt), commands/ and logs/ under the output directory.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmark.config import ROOT, path

HZ = os.sysconf("SC_CLK_TCK")
SEARCH_TIMING_SCOPE = "search_tool_v1"


def read(p):
    return json.loads(Path(p).read_text())


def search_seconds(batch):
    """Time from preparing the search through the tool's own output."""
    preparation = batch.get("preparation_seconds")
    process = batch.get("process_seconds")
    return preparation + process if preparation is not None and process is not None else None


def grid_search_seconds(row):
    """Read the reported search time, recovering the split from older grid receipts when available."""
    if "wall_seconds" not in row and row.get("case"):
        batch = Path(row["case"]) / "batch.json"
        if batch.is_file() and (seconds := search_seconds(read(batch))) is not None:
            return seconds
    return row.get("e2e_seconds")


def record_timing(row, root):
    """Report the search split for older records when their batch.json is available."""
    scope = row.get("timing_scope")
    if row["workload"] == "search" and scope != SEARCH_TIMING_SCOPE and row.get("raw_artifact"):
        batch = root / row["raw_artifact"] / "batch.json"
        if batch.is_file() and (seconds := search_seconds(read(batch))) is not None:
            return seconds, SEARCH_TIMING_SCOPE
    return row["runtime_seconds"], scope


def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str) + "\n")
    tmp.replace(p)


def _foreign_ticks():
    """CPU ticks of every process not owned by us: {pid: ticks}."""
    me, out = os.getuid(), {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            if os.stat(f"/proc/{d}").st_uid == me:
                continue
            f = open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()
            out[d] = int(f[11]) + int(f[12])
        except (OSError, IndexError, ValueError):
            pass
    return out


def foreign_load(seconds):
    a = _foreign_ticks()
    time.sleep(seconds)
    b = _foreign_ticks()
    return sum(b[p] - a[p] for p in b if p in a) / HZ / seconds


def own_busy():
    """Our own processes using CPU besides this driver: [(pid, command)]."""
    mine = {os.getpid(), os.getppid()}
    out = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "pid=,stat=,pcpu=,etimes=,args="], capture_output=True,
                         text=True).stdout
    busy = []
    for line in out.splitlines():
        pid, stat, pcpu, et, args = line.split(None, 4)
        if int(pid) in mine or "ps -u" in args or "sshd" in args or "benchmark grid" in args:
            continue
        if stat[0] in "TZ":   # stopped or defunct: pcpu is the lifetime average and stays high after a SIGSTOP
            continue
        if float(pcpu) > 20 and int(et) > 60:
            busy.append((int(pid), args[:120]))
    return busy


def gpu_apps():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return [line for line in out.splitlines() if line.strip()]


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.samples.append(round(foreign_load(30), 2))


def kill_tree(pid):
    """SIGKILL pid, every descendant and their process groups (tools run their own sessions)."""
    children = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                children.setdefault(int(open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()[1]), []).append(int(d))
            except (OSError, IndexError, ValueError):
                pass
    tree, todo = [], [pid]
    while todo:
        p = todo.pop()
        tree.append(p)
        todo += children.get(p, [])
    groups = set()
    for p in tree:
        with contextlib.suppress(OSError):
            groups.add(os.getpgid(p))
    for g in groups - {os.getpgid(0)}:
        with contextlib.suppress(OSError):
            os.killpg(g, signal.SIGKILL)
    for p in tree:
        with contextlib.suppress(OSError):
            os.kill(p, signal.SIGKILL)


def warm(paths):
    """Read every file a run reads into the page cache (untimed)."""
    t0, files = time.monotonic(), []
    for p in map(Path, paths):
        if p.is_dir():
            files += [f for f in p.rglob("*") if f.is_file()]
        else:
            files += [f for f in p.parent.glob(p.name + "*") if f.is_file()]

    def cat(f):
        with open(f, "rb") as h:
            while h.read(1 << 24):
                pass
        return f.stat().st_size
    with ThreadPoolExecutor(16) as ex:
        n = sum(ex.map(cat, files))
    return dict(files=len(files), bytes=n, seconds=round(time.monotonic() - t0, 1))


class Timing:
    """out: the output directory (rows/, commands/, logs/); threads: every CPU thread by default; gpu: the GPU."""

    def __init__(self, out: Path, threads: int | None = None, gpu: str = "0", quiet: bool = True):
        self.out, self.threads, self.gpu, self.quiet = Path(out), threads or os.cpu_count(), gpu, quiet

    def log(self, msg):
        line = time.strftime("%FT%TZ ", time.gmtime()) + msg
        print(line, flush=True)
        self.out.mkdir(parents=True, exist_ok=True)
        with (self.out / "driver.log").open("a") as f:
            f.write(line + "\n")

    @contextlib.contextmanager
    def exclusive(self):
        lock = path("workspace") / "timing.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def wait_quiet(self):
        if not self.quiet:
            return foreign_load(1)
        while True:
            busy, apps = own_busy(), gpu_apps()
            load = foreign_load(60)
            if load <= 2 and not apps and not busy:
                return load
            self.log(f"WAIT foreign={load:.2f} threads gpu_apps={apps} own_busy={busy}")
            time.sleep(240)

    def env(self, extra=None):
        e = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BENCHMARK_CPU_THREADS"):
            e[k] = str(self.threads)
        e["CUDA_VISIBLE_DEVICES"] = self.gpu
        e["PYTHONPATH"] = str(ROOT / "src")
        e.update(extra or {})
        return e

    def timed(self, run_id, argv, *, cwd=ROOT, kind="search", meta=None, timeout=8 * 3600 + 600, extra_env=None,
              warm_paths=(), output=None):
        """Run argv as one timed job; returns its receipt (rows/<run_id>.json), reused when it finished ok."""
        receipt = self.out / "rows" / f"{run_id}.json"
        row = read(receipt) if receipt.exists() else None
        if not row or row.get("status") != "ok":
            row = self._timed(run_id, argv, cwd, kind, meta, timeout, extra_env, warm_paths, 1)
        if row.get("status") == "ok" and row.get("rerun_flag") and row.get("attempt", 1) == 1:
            receipt.rename(receipt.with_name(f"{run_id}.flagged-1.json"))
            for d in [ROOT / "results" / run_id] + ([Path(output)] if output else []):
                if d.exists():
                    d.rename(d.with_name(d.name + ".flagged-1"))
            self.log(f"RERUN {run_id}: foreign load peaked at {row['foreign_load_peak']} threads")
            row = self._timed(run_id, argv, cwd, kind, meta, timeout, extra_env, warm_paths, 2)
        return row

    def _timed(self, run_id, argv, cwd, kind, meta, timeout, extra_env, warm_paths, attempt):
        argv = [str(a) for a in argv]
        (self.out / "logs").mkdir(parents=True, exist_ok=True)
        save(self.out / "commands" / f"{run_id}.json", {"argv": argv, "cwd": str(cwd), "threads": self.threads,
                                                         "gpu": self.gpu})
        with self.exclusive():
            warmed = warm(warm_paths)
            before = self.wait_quiet()
            self.log(f"START {run_id} warm={warmed}")
            sampler = Sampler()
            sampler.start()
            t0, u0 = time.time(), time.monotonic()
            with (self.out / "logs" / f"{run_id}.log").open("w") as f:
                proc = subprocess.Popen(argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=self.env(extra_env),
                                        start_new_session=True)
                try:
                    code = proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    kill_tree(proc.pid)
                    proc.wait()
                    code = "timeout"
            wall = time.monotonic() - u0
            sampler.stop.set()
            sampler.join()
            after = foreign_load(10)
        peak = max(sampler.samples + [after], default=after)
        row = dict(run_id=run_id, kind=kind,
                   status="ok" if code == 0 else ("timeout" if code == "timeout" else f"exit {code}"),
                   timeout_seconds=timeout, argv=argv, cwd=str(cwd), threads=self.threads, gpu=self.gpu,
                   started_utc=time.strftime("%FT%TZ", time.gmtime(t0)), ended_utc=time.strftime("%FT%TZ", time.gmtime()),
                   driver_wall_seconds=wall, foreign_load_before=round(before, 2), foreign_load_after=round(after, 2),
                   foreign_load_samples=sampler.samples, foreign_load_peak=peak, rerun_flag=self.quiet and peak > 4, attempt=attempt,
                   page_cache_warm=warmed, **(meta or {}))
        save(self.out / "rows" / f"{run_id}.json", row)
        self.log(f"DONE {run_id} {row['status']} wall={wall:.1f}s foreign_peak={peak:.2f}"
                 + (" RERUN-FLAG" if peak > 4 else ""))
        return row
