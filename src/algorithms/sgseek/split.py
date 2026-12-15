"""One search over several GPUs: the query set split across the devices by residues, one algorithms.sgseek.run per
device on the CPUs local to it, the parts' outputs merged into the run's output directory as one run writes them.

python -m algorithms.sgseek.split --devices 0,1 -- <the run's command, its program included>
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from algorithms.sgseek.sequence_correspondence import data_parts

# the query database's parts (afdb_cluster_db.SUFFIXES), each written for a part where the query database has it
SUFFIXES = ("", "_ss", "_h", "_ca")
# the tables a run writes (hits and alignments row-aligned), each the parts' in part order
TABLES = ("normalized_hits.tsv", "alignments.tsv", "structure_hits.tsv", "structure_alignments.tsv")
# twostage.json's counts, summed over the parts
COUNTS = ("queries", "pairs_requested", "pairs_dispatched", "pairs_reported")
# the thread budgets the benchmark sets in the environment, each set to the part's
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BENCHMARK_CPU_THREADS")


def parse_devices(text: str) -> list[int]:
    """--devices: distinct NVML (nvidia-smi) indices, comma-separated"""
    devices = [int(d) for d in text.split(",")] if re.fullmatch(r"\d+(,\d+)*", text) else []
    if not devices or len(set(devices)) != len(devices):
        raise ValueError(f"--devices takes distinct GPU indices, e.g. 0,1, not {text!r}")
    return devices


def value_at(command: list[str], name: str) -> int:
    """The position of option name's value in the run's command (its last copy, as argparse reads it), before the
    `--` that starts sgseek's own"""
    end = command.index("--") if "--" in command else len(command)
    at = end - 1 - command[end - 1::-1].index(name) if name in command[:end] else end
    if at + 1 >= end:
        raise ValueError(f"the run's command has no {name} VALUE")
    return at + 1


def entries(db: str) -> list[tuple[int, int]]:
    """(key, residues) of each query in the database's index order: the record's bytes less its newline and null"""
    rows = (line.split() for line in Path(db + ".index").read_text().splitlines())
    return [(int(key), int(size) - 2) for key, _offset, size in rows]


def balance(listed: list[tuple[int, int]], n: int) -> list[list[int]]:
    """The keys of n parts of about equal residues: longest first, each to the lightest part (the first on a tie)"""
    if len(listed) < n:
        raise ValueError(f"{len(listed)} queries for {n} devices")
    loads, parts = [0] * n, [[] for _ in range(n)]
    for key, length in sorted(listed, key=lambda entry: -entry[1]):
        k = loads.index(min(loads))
        parts[k].append(key)
        loads[k] += length
    return [sorted(part) for part in parts]


def write_part(db: str, keys: set[int], out: str) -> None:
    """The query database's entries of keys at out, each record's bytes and key as they are, in the index's order"""
    for suffix in SUFFIXES:
        source = db + suffix
        if not Path(source + ".dbtype").is_file():
            continue
        files = data_parts(Path(source))
        bases = [0]
        for path in files:
            bases.append(bases[-1] + path.stat().st_size)
        handles = [path.open("rb") for path in files]
        try:
            with open(out + suffix, "wb") as data, open(out + suffix + ".index", "w") as index:
                for line in Path(source + ".index").read_text().splitlines():
                    key, offset, size = (int(field) for field in line.split())
                    if key not in keys:
                        continue
                    # a threaded writer's numbered files hold one run of offsets (sequence_correspondence.records)
                    at = bisect.bisect_right(bases, offset) - 1
                    handles[at].seek(offset - bases[at])
                    body = handles[at].read(size)
                    if len(body) != size:
                        raise ValueError(f"{source}: key {key}'s record is cut short")
                    index.write(f"{key}\t{data.tell()}\t{size}\n")
                    data.write(body)
        finally:
            for handle in handles:
                handle.close()
        shutil.copyfile(source + ".dbtype", out + suffix + ".dbtype")
    with open(db + ".lookup") as lookup, open(out + ".lookup", "w") as part:
        part.writelines(line if line.endswith("\n") else line + "\n" for line in lookup
                        if int(line.split("\t", 1)[0]) in keys)
    shutil.copyfile(db + ".source", out + ".source")


def cpu_list(text: str) -> set[int]:
    """A sysfs CPU list (0-15,32-47) as its CPUs"""
    cpus: set[int] = set()
    for run in text.strip().split(","):
        if run:
            low, _, high = run.partition("-")
            cpus.update(range(int(low), int(high or low) + 1))
    return cpus


def sysfs_address(bus_id: str) -> str:
    """NVML's PCI bus id (00000000:3B:00.0) as sysfs names the device (0000:3b:00.0)"""
    domain, _, rest = bus_id.partition(":")
    return f"{int(domain, 16):04x}:{rest.lower()}"


def local_cpus(devices: list[int]) -> list[set[int] | None]:
    """Each device's NUMA-local CPUs (its PCI device's local_cpulist), None where sysfs has none; all None without
    NVML"""
    try:
        import pynvml
        pynvml.nvmlInit()
    except Exception as error:  # no driver: the even split
        print(f"split: no NVML ({error}); the CPUs split evenly", file=sys.stderr)
        return [None] * len(devices)
    try:
        found: list[set[int] | None] = []
        for device in devices:
            bus = pynvml.nvmlDeviceGetPciInfo(pynvml.nvmlDeviceGetHandleByIndex(device)).busId
            bus = bus.decode() if isinstance(bus, bytes) else bus
            path = Path("/sys/bus/pci/devices") / sysfs_address(bus) / "local_cpulist"
            found.append(cpu_list(path.read_text()) if path.is_file() else None)
        return found
    finally:
        pynvml.nvmlShutdown()


def chunks(cpus: list[int], n: int) -> list[list[int]]:
    """cpus in n contiguous runs, their sizes within one of each other"""
    if len(cpus) < n:
        raise ValueError(f"{len(cpus)} CPUs for {n} parts")
    size, extra = divmod(len(cpus), n)
    out, at = [], 0
    for k in range(n):
        out.append(cpus[at:at + size + (k < extra)])
        at += size + (k < extra)
    return out


def assign_cpus(local: list[set[int] | None], affinity: set[int]) -> list[list[int]]:
    """Each part's CPUs: its device's local CPUs within the affinity, shared evenly by devices on one node; the
    affinity split evenly when a device's are unknown or none, or two nodes' overlap"""
    within = [tuple(sorted(cpus & affinity)) if cpus is not None else () for cpus in local]
    nodes = list(dict.fromkeys(within))
    flat = [cpu for node in nodes for cpu in node]
    if not all(within) or len(flat) != len(set(flat)):
        return chunks(sorted(affinity), len(local))
    shares: dict[int, list[int]] = {}
    for node in nodes:
        members = [k for k, cpus in enumerate(within) if cpus == node]
        shares.update(zip(members, chunks(list(node), len(members))))
    return [shares[k] for k in range(len(local))]


def _child(cpus: list[int]) -> None:
    # its own process group, so a failure elsewhere stops its whole tree; on its CPUs
    os.setpgid(0, 0)
    os.sched_setaffinity(0, cpus)


def _stop(process: subprocess.Popen) -> None:
    for sent in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sent)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            continue


def merge(parts: list[Path], output: Path) -> dict:
    """The parts' tables concatenated in part order into output, and their twostage.json counts summed (None where
    no part has one)"""
    for table in TABLES:
        have = [(part / table).is_file() for part in parts]
        if not any(have):
            continue
        if not all(have):
            raise ValueError(f"{table}: written by parts {[k for k, h in enumerate(have) if h]} only")
        with (output / table).open("wb") as merged:
            for part in parts:
                with (part / table).open("rb") as handle:
                    shutil.copyfileobj(handle, merged, 1 << 24)
                    # a part's last row ended, so the next part's first starts a row
                    end = handle.tell()
                    if end:
                        handle.seek(end - 1)
                        if handle.read(1) != b"\n":
                            merged.write(b"\n")
    records = [json.loads((part / "twostage.json").read_text()) for part in parts]
    record: dict = {}
    for field in COUNTS:
        if any(field in r for r in records):
            values = [r[field] for r in records if r.get(field) is not None]
            record[field] = sum(values) if values else None
    return record


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        print("usage: python -m algorithms.sgseek.split --devices 0,1 -- <the run's command>", file=sys.stderr)
        return 2
    cut = argv.index("--")
    parser = argparse.ArgumentParser(prog="python -m algorithms.sgseek.split")
    parser.add_argument("--devices", required=True, help="the GPUs, NVML (nvidia-smi) indices: 0,1")
    args = parser.parse_args(argv[:cut])
    command = argv[cut + 1:]
    try:
        devices = parse_devices(args.devices)
        output = Path(command[value_at(command, "--output")])
        query_db = command[value_at(command, "--query-db")]
        threads = int(command[value_at(command, "--threads")])
    except ValueError as error:
        parser.error(str(error))
    began = time.perf_counter()
    listed = entries(query_db)
    residues = dict(listed)
    keys = balance(listed, len(devices))
    cpus = assign_cpus(local_cpus(devices), os.sched_getaffinity(0))
    # each part's threads its CPUs, the whole within the run's --threads (a cgroup quota below the affinity)
    total = sum(map(len, cpus))
    counts = [min(len(c), max(1, threads * len(c) // total)) for c in cpus]
    directories = [output / "split" / f"part-{k}" for k in range(len(devices))]
    for directory, part in zip(directories, keys):
        directory.mkdir(parents=True)
        write_part(query_db, set(part), str(directory / "query"))
    split_seconds = time.perf_counter() - began

    processes: list[subprocess.Popen] = []
    started, seconds = [], [None] * len(devices)
    done: queue.Queue = queue.Queue()
    # a terminated split stops its parts
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))
    failed = None
    try:
        for k, (device, directory) in enumerate(zip(devices, directories)):
            # the run's command as it is, but for its queries, output and threads
            part = list(command)
            part[value_at(part, "--query-db")] = str(directory / "query")
            part[value_at(part, "--output")] = str(directory)
            part[value_at(part, "--threads")] = str(counts[k])
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(device),
                   **{name: str(counts[k]) for name in THREAD_VARIABLES if name in os.environ}}
            with (directory / "stdout.txt").open("wb") as out, (directory / "stderr.txt").open("wb") as err:
                started.append(time.perf_counter())
                processes.append(subprocess.Popen(part, env=env, stdout=out, stderr=err,
                                                  preexec_fn=lambda cpus=cpus[k]: _child(cpus)))
            threading.Thread(target=lambda k=k: done.put((k, processes[k].wait(), time.perf_counter())),
                             daemon=True).start()
        for _ in processes:
            k, code, ended = done.get()
            seconds[k] = round(ended - started[k], 3)
            if code:
                failed = k, code
                break
    finally:
        for process in processes:
            if process.poll() is None:
                _stop(process)
    if failed:
        k, code = failed
        stderr = directories[k] / "stderr.txt"
        # the part's last lines, which the benchmark reads for the failure's kind
        sys.stderr.write("".join(stderr.read_text(errors="replace").splitlines(keepends=True)[-20:]))
        print(f"split: part {k} (device {devices[k]}) exited {code}; the others stopped; {stderr}", file=sys.stderr)
        return code if 0 < code < 256 else 1

    began = time.perf_counter()
    record = merge(directories, output)
    merge_seconds = time.perf_counter() - began
    record["split"] = {
        "devices": devices, "split_seconds": round(split_seconds, 3), "merge_seconds": round(merge_seconds, 3),
        "parts": [{"device": device, "cpus": cpus[k], "threads": counts[k], "queries": len(keys[k]),
                   "residues": sum(residues[key] for key in keys[k]), "seconds": seconds[k],
                   "record": json.loads((directories[k] / "twostage.json").read_text())}
                  for k, device in enumerate(devices)]}
    (output / "twostage.json").write_text(json.dumps(record, indent=2) + "\n")
    for part in record["split"]["parts"]:
        print(f"split: device {part['device']}: {part['queries']} queries, {part['residues']} residues, "
              f"{part['threads']} threads, {part['seconds']} s", flush=True)
    print(f"split: {split_seconds:.3f} s to split, {merge_seconds:.3f} s to merge", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
