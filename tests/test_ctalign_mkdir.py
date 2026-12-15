"""sgseek's mymkdir (libutil/myfiler.cpp): threads that create the same directory all succeed.

Threads that create one directory with exists-then-mkdir: the loser of that race used to fail on EEXIST ("Failed to
create directory", the replicas' <out>/reps in arm D's 286 search, the refactor's step 0). Built with the host compiler,
no CUDA.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "method" / "sgseek" / "src"
CXX = shutil.which("g++")

RACE = r"""
#include <atomic>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>
#include "libutil/myfiler.h"

int main(int argc, char** argv) {
    std::atomic<int> failed(0);
    for (int d = 0; d < 200; d++) {
        const std::string dir = std::string(argv[1]) + "/d" + std::to_string(d);
        std::atomic<bool> go(false);
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; t++)
            threads.emplace_back([&]() {
                while (!go.load()) {}
                if (!directory_exists(dir.c_str()) && mymkdir(dir.c_str()) < 0) failed++;
            });
        go = true;
        for (auto& t: threads) t.join();
    }
    // a path whose parent is missing still fails, and a file in the way is not a directory
    const std::string missing = std::string(argv[1]) + "/no/such";
    const std::string file = std::string(argv[1]) + "/file";
    std::fclose(std::fopen(file.c_str(), "w"));
    std::printf("%d %d %d\n", failed.load(), mymkdir(missing.c_str()), mymkdir(file.c_str()));
    return 0;
}
"""


@pytest.mark.skipif(CXX is None, reason="no g++")
def test_threads_creating_one_directory_all_succeed(tmp_path):
    (tmp_path / "race.cpp").write_text(RACE)
    exe = tmp_path / "race"
    subprocess.run([CXX, "-std=c++17", "-O1", "-pthread", f"-I{SRC}", f"-I{SRC / 'libutil'}", str(tmp_path / "race.cpp"),
                    str(SRC / "libutil" / "myfiler.cpp"), "-o", str(exe)], check=True, capture_output=True, text=True)
    work = tmp_path / "work"
    work.mkdir()
    out = subprocess.run([str(exe), str(work)], check=True, capture_output=True, text=True).stdout.split()
    assert out == ["0", "-1", "-1"]
    assert len(list(work.glob("d*"))) == 200
