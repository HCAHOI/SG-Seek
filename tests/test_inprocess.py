"""The index build and the search run in one process each: no child process from our code, no executable to start.

Static, over the sources with their comments stripped (Python by tokenize, docstrings with them; C and CUDA by a //
and /* */ stripper): no call that starts a process in the build's and the search's Python (Foldseek's own tools,
afdb_cluster_db.run, are the one place that does, and its file is not among these), none in sgseek's sources and no
device reset there; no executable target; the executable's options gone from the option table. On the box, the
library's undefined process-starting symbols are exactly the classified ones: MMseqs2's CommandCaller and apply, and
Rust's std::process in block-aligner, which nothing sgseek exports reaches (inprocess-index log, step 5; the trace of
step 6 is the proof).
"""
from __future__ import annotations

import io
import re
import shutil
import subprocess
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYTHON = [ROOT / "src/algorithms/sgseek/index" / name for name in ("build_index.py", "scan_cluster.py", "gpu_scan.py", "build_graph.py",
                                               "index_caches.py", "scan_mates.py", "alphabet_eval.py")] + \
         [ROOT / "src" / "algorithms" / "sgseek" / name for name in ("segment_index.py", "run.py", "adapter.py",
                                                                         "engine.py")]
SGSEEK = ROOT / "method" / "sgseek" / "src"
PY_CALLS = re.compile(r"\bsubprocess\b|\bPopen\(|\bos\.(system|popen|fork\w*|exec\w*|spawn\w*|posix_spawn\w*)\("
                      r"|\bmultiprocessing\b|\bProcessPoolExecutor\b|\bcreate_subprocess_(exec|shell)\b|\bpty\b")
C_CALLS = re.compile(r"\b(system|popen|fork|vfork|_Fork|clone3?|posix_spawnp?|pidfd_spawnp?|exec[lv]p?e?|execveat|fexecve"
                     r"|wordexp|cudaDeviceReset)\s*\(")
# a symbol that starts a process, as nm names it
STARTING = re.compile(r"system|popen|fork|vfork|_Fork|clone3?|posix_spawn\w*|pidfd_spawn\w*|exec\w*|fexecve|wordexp")
# the process-starting symbols libsgseek.so may leave undefined, all in the vendored Foldseek it links and none
# reached from the exports:
CLASSIFIED = {
    # MMseqs2's CommandCaller.cpp:64 (std::system) and :82 (execvp)
    "system", "execvp",
    # MMseqs2's apply.cpp (its `apply` command) and Rust's std::process::Command in block-aligner (libblock_aligner_c.a)
    "fork", "posix_spawnp", "posix_spawn_file_actions_init", "posix_spawn_file_actions_adddup2",
    "posix_spawn_file_actions_destroy",
    # Rust's std::process::Command alone
    "posix_spawnattr_init", "posix_spawnattr_destroy", "posix_spawnattr_setflags", "posix_spawnattr_setpgroup",
    "posix_spawnattr_setsigdefault", "posix_spawn_file_actions_addchdir", "posix_spawn_file_actions_addchdir_np",
    "pidfd_spawnp",
}


def python_code(path: Path) -> str:
    """The file's text with its comments and docstrings blanked (each character a space, the lines kept)."""
    text = path.read_text()
    lines = text.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    offset = lambda row_col: starts[row_col[0] - 1] + row_col[1]
    spans, previous = [], tokenize.NEWLINE
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT or (
                tok.type == tokenize.STRING and previous in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)):
            spans.append((offset(tok.start), offset(tok.end)))  # a comment, or a statement that is only a string
        if tok.type not in (tokenize.NL, tokenize.COMMENT):
            previous = tok.type
    code = list(text)
    for a, b in spans:
        for k in range(a, b):
            if code[k] != "\n":
                code[k] = " "
    return "".join(code)


def c_code(text: str) -> str:
    """C or CUDA text without its comments (string and character literals kept as they are)."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif text.startswith("//", i):
            i = text.find("\n", i)
            i = n if i < 0 else i
        elif text.startswith("/*", i):
            i = text.find("*/", i + 2)
            i = n if i < 0 else i + 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def sgseek_sources():
    return [p for p in SGSEEK.rglob("*") if p.suffix in (".c", ".cpp", ".cu", ".h", ".cuh") and "extzlib" not in p.parts]


def test_the_strippers_keep_code_and_drop_comments(tmp_path):
    assert c_code('a(); // system(\n/* fork() */ b("//x"); c(\'/\');') == 'a(); \n b("//x"); c(\'/\');'
    module = tmp_path / "m.py"
    module.write_text('"""a docstring: subprocess"""\nimport os  # os.system(\n\n\ndef f():\n    """subprocess"""\n'
                      '    return os.system("x")\n')
    code = python_code(module)
    assert "subprocess" not in code and "# os" not in code and PY_CALLS.search(code).group(0) == "os.system("


@pytest.mark.parametrize("path", PYTHON, ids=lambda p: p.name)
def test_no_python_starts_a_process(path):
    found = PY_CALLS.search(python_code(path))
    assert found is None, f"{path.name}: {found.group(0)}"


@pytest.mark.parametrize("path", [p for p in PYTHON if p.name not in ("build_index.py", "run.py")], ids=lambda p: p.name)
def test_the_builds_and_searchs_libraries_have_no_command_line(path):
    """Only build_index.py and run.py are run; the rest hand what they make on in memory, with no command line that
    would write or read it as files (gpu_scan letters/pack/keymap, scan_cluster build, build_graph graph,
    segment_index build, index_caches)."""
    code = python_code(path)
    assert "__main__" not in code and "argparse" not in code and "sys.argv" not in code, path.name


def test_no_sgseek_source_starts_a_process_or_resets_the_device():
    found = [(p.relative_to(SGSEEK), m.group(0)) for p in sgseek_sources()
             for m in C_CALLS.finditer(c_code(p.read_text(errors="replace")))]
    assert not found, found


def test_no_executable_target_and_no_executable_options():
    assert not [p for p in SGSEEK.rglob("CMakeLists.txt") if "add_executable" in c_code(p.read_text())]
    table = (SGSEEK / "sgseek" / "sgseek.cpp").read_text()
    names = set(re.findall(r'\{"([a-z0-9-]+)", (?:nullptr|"[^"]*"), ', table))
    assert names and not names & {"list-db", "pair-table", "ready-fd", "foldseek-tmp", "foldseek-queries"}
    assert "sgseek_main" not in table and "int main(" not in c_code(table)


@pytest.mark.box
def test_the_librarys_process_starting_symbols_are_the_classified_ones():
    lib = SGSEEK.parents[2] / "build" / "method" / "sgseek-gpu" / "stage" / "lib" / "libsgseek.so"
    if not lib.is_file() or shutil.which("nm") is None:
        pytest.skip("libsgseek.so is built on the compute box")
    undefined = subprocess.run(["nm", "-D", "--undefined-only", str(lib)], capture_output=True, text=True, check=True)
    names = {line.split()[-1].split("@")[0] for line in undefined.stdout.splitlines() if line.strip()}
    assert starting(names) == CLASSIFIED, starting(names) ^ CLASSIFIED


def starting(names) -> set[str]:
    """The names among these that start a process."""
    return {n for n in names if STARTING.fullmatch(n)}


def test_the_guards_catch_planted_calls():
    """Each pattern, against code and symbols planted for it."""
    planted_c = ["fork()", "vfork ()", "_Fork()", "clone(f, s, 0, a)", "clone3(&args, n)", "posix_spawn(&p, ...)",
                 "posix_spawnp(&p, ...)", "pidfd_spawnp(&fd, ...)", "execv(p, a)", "execvpe(p, a, e)", "execveat(d, ...)",
                 "fexecve(fd, a, e)", "wordexp(w, &r, 0)", "system(cmd)", "std::system(cmd)", "popen(c, \"r\")",
                 "cudaDeviceReset()"]
    assert all(C_CALLS.search(code) for code in planted_c), [c for c in planted_c if not C_CALLS.search(c)]
    assert not C_CALLS.search("filesystem(x); MemorySystem(); cloned(); executor(); refork()")
    planted_py = ["import subprocess", "from subprocess import run", "Popen(cmd)", "os.system(c)", "os.forkpty()",
                  "os.execv(p, a)", "os.spawnl(m, p)", "os.posix_spawn(p, a, e)", "import multiprocessing",
                  "from concurrent.futures import ProcessPoolExecutor", "asyncio.create_subprocess_exec(p)",
                  "await asyncio.create_subprocess_shell(c)", "import pty"]
    assert all(PY_CALLS.search(code) for code in planted_py), [c for c in planted_py if not PY_CALLS.search(c)]
    assert not PY_CALLS.search("from concurrent.futures import ThreadPoolExecutor; empty_tty = 1")
    assert starting(["pidfd_spawn", "clone", "_Fork", "wordexp", "execve", "malloc", "pthread_create"]) == {
        "pidfd_spawn", "clone", "_Fork", "wordexp", "execve"}
