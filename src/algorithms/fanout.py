"""The CPU budget a run may use."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


# Bound both threaded tools and process pools by affinity, cgroup quota and the requested budget.
def cores(configured: Any = None) -> int:
    limits = [len(os.sched_getaffinity(0))]
    if configured is not None:
        if int(configured) < 1:
            raise ValueError("CPU budget must be positive")
        limits.append(int(configured))
    root = Path("/sys/fs/cgroup")
    directories = {root, root / "cpu", root / "cpu,cpuacct", root / "cpuacct,cpu"}
    try:
        memberships = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        memberships = []
    for membership in memberships:
        _, controllers, relative = membership.split(":", 2)
        if controllers and "cpu" not in controllers.split(","):
            continue
        bases = [root] if not controllers else [root / controllers, root / "cpu"]
        for base in bases:
            directory = base / relative.lstrip("/")
            while directory.is_relative_to(base):
                directories.add(directory)
                if directory == base:
                    break
                directory = directory.parent
    for directory in directories:
        try:
            quota, period = (directory / "cpu.max").read_text().split()
        except OSError:
            try:
                quota = (directory / "cpu.cfs_quota_us").read_text().strip()
                period = (directory / "cpu.cfs_period_us").read_text().strip()
            except OSError:
                continue
        if quota != "max" and int(quota) > 0:
            limits.append(max(1, int(quota) // int(period)))
    return min(limits)
