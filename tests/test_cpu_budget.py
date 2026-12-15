"""The CPU budget is bounded by affinity, cgroup quota and the requested count."""
import os
from pathlib import Path

import pytest

from algorithms.fanout import cores


@pytest.mark.parametrize("version", [1, 2])
def test_quota_and_explicit_budget_bound_affinity(monkeypatch, version):
    monkeypatch.setattr("os.sched_getaffinity", lambda _: set(range(128)))
    files = {"/proc/self/cgroup": "0::/jobs/run\n" if version == 2 else "2:cpu,cpuacct:/jobs/run\n"}
    if version == 2:
        files.update({"/sys/fs/cgroup/cpu.max": "max 100000",
                      "/sys/fs/cgroup/jobs/cpu.max": "3071999 100000"})
    else:
        files.update({"/sys/fs/cgroup/cpu,cpuacct/jobs/cpu.cfs_quota_us": "3071999",
                      "/sys/fs/cgroup/cpu,cpuacct/jobs/cpu.cfs_period_us": "100000"})
    read = Path.read_text

    def read_text(path, *args, **kwargs):
        if str(path).startswith(("/proc/self/cgroup", "/sys/fs/cgroup")):
            if str(path) not in files:
                raise FileNotFoundError(path)
            return files[str(path)]
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert cores() == cores(64) == cores(30) == 30
    assert cores(3) == 3
    with pytest.raises(ValueError):
        cores(0)


def test_cores_default_to_the_affinity_mask():
    assert 1 <= cores() <= len(os.sched_getaffinity(0))
    assert cores(7) == min(7, cores())
