"""sgseek --hits-table (libgenp/gproc/HitsTable.h): the table the benchmark reads, written by sgseek from the hits it
kept. Its behaviour, against Python on the same inputs, with a plain g++ (no fused multiply-add, as Python computes):
the float text is Python's repr and the ids base.structure_id's; the key is TM_avg - c * columns / reference length
over the TM-scores at four decimals; a query's rows go by the finalizer's score, then the reference; queries by the
name that orders them; then a stable sort by the key, descending, in csv.writer's text."""
from __future__ import annotations

import csv
import io
import random
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from algorithms.base import structure_id  # noqa: E402

CHECK = r"""
#include "libgenp/gproc/HitsTable.h"
#include <iostream>
#include <cstdint>
#include <cstring>
#include <map>
int main() {
    std::string kind, value;
    std::map<std::string, std::pair<std::string, std::vector<CollectedHit>>> queries;
    double c = 0;
    while(std::cin >> kind >> value) {
        if(kind == "f") {
            uint64_t bits = std::stoull(value, nullptr, 16);
            double v; std::memcpy(&v, &bits, sizeof v);
            std::cout << PyRepr(v) << "\n";
        } else if(kind == "s") std::cout << StructureId(value) << "\n";
        else if(kind == "c") c = std::stod(value);
        else if(kind == "q") { std::string name; std::cin >> name; queries[value].first = name; }
        else {  // h <query> <reference> <tmq> <tmr> <score> <aligned> <gaps> <length>
            CollectedHit hit;
            std::cin >> hit.reference >> hit.tmq >> hit.tmr >> hit.score >> hit.naligned >> hit.ngaps >> hit.length;
            queries[value].second.push_back(hit);
        }
    }
    HitsTable table;
    for(const auto& q: queries) {
        std::vector<const CollectedHit*> hits;
        for(const CollectedHit& hit: q.second.second) hits.push_back(&hit);
        table.Add(q.second.first, q.first, hits, c);
    }
    std::cout << "TABLE\n";
    std::cout.flush();
    return table.Write("/dev/stdout") < 0;
}
"""


def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def test_text_ids_keys_and_order_match_python(tmp_path):
    rng = random.Random(3)
    floats = [0.0, -0.0, 1.0, -1.0, 0.1, 1e-4, 1e-5, 9.999e-5, 1e15, 1e16, 1.5e16, 1e17, 123456789012345678.0,
              0.30000000000000004, 2.5, -0.001234, 5e-324, 1.7976931348623157e308]
    floats += [rng.uniform(-1, 1) for _ in range(3000)] + [rng.uniform(-1, 1) * 10 ** rng.randint(-8, 20) for _ in range(3000)]
    names = ["d1abca_.ent", "/x/y/d1abca_.ent", "AF-A0A1-F1-model_v4", "AF-X-F1-model_v6.pdb.gz", "1abc_MODEL_1_A",
             "x_model_12_b9.cif", "a.b.PDB", ".hidden", "name.", "1ABC.Ent.GZ", "q_MODEL__A", "z-_MODEL_3_x-y"]
    c = 0.205
    # queries with order names that disagree with their keys' order; scores that tie, TM-scores that tie at four
    # decimals, keys that tie across queries
    queries = {f"d{q}abc_.ent": f"d{q}abc___{9 - q}" for q in range(6)}
    hits = []
    for query in queries:
        for _ in range(rng.randint(0, 30)):
            tmq, tmr = f32(rng.choice([0.5, 0.31, rng.random()])), f32(rng.choice([0.5, 0.31004, rng.random()]))
            hits.append((query, f"AF-X{rng.randint(0, 40)}-F1-model_v6", tmq, tmr, f32(max(tmq, tmr)),
                         rng.choice([40, 50]), rng.choice([0, 10]), rng.choice([100, 200])))
    source = tmp_path / "check.cpp"
    source.write_text(CHECK)
    binary = tmp_path / "check"
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-ffp-contract=off", "-I", str(ROOT / "method/sgseek/src"), "-o", str(binary),
                            str(source)], capture_output=True, text=True, check=False)
    assert build.returncode == 0, build.stderr[-3000:]
    lines = [f"f {struct.unpack('<Q', struct.pack('<d', v))[0]:x}" for v in floats] + [f"s {n}" for n in names]
    lines += [f"c {c!r}"] + [f"q {query} {name}" for query, name in queries.items()]
    lines += [f"h {q} {r} {tmq!r} {tmr!r} {score!r} {aligned} {gaps} {length}"
              for q, r, tmq, tmr, score, aligned, gaps, length in hits]
    # bytes: text mode would turn the table's "\r\n" into "\n"
    out = subprocess.run([str(binary)], input=("\n".join(lines) + "\n").encode(), capture_output=True,
                         check=True).stdout.decode()
    head, table = out.split("TABLE\n")
    got = head.split("\n")
    want = [repr(v) for v in floats] + [structure_id(n) for n in names]
    bad = [(w, g) for w, g in zip(want, got) if w != g]
    assert not bad, bad[:10]

    rows = []
    for query, name in sorted(queries.items(), key=lambda item: item[1]):
        mine = sorted((h for h in hits if h[0] == query), key=lambda h: (-h[4], h[1]))
        for _, reference, tmq, tmr, _, aligned, gaps, length in mine:
            tm = (float(f"{tmq:.4f}") + float(f"{tmr:.4f}")) / 2
            rows.append((structure_id(query), structure_id(reference), tm - c * ((aligned + gaps) / length), tm,
                         aligned + gaps, length))
    rows.sort(key=lambda row: row[2], reverse=True)
    expected = io.StringIO(newline="")
    csv.writer(expected, delimiter="\t").writerows(rows)
    assert table == expected.getvalue() and table.count("\r\n") == len(hits) > 30


THREADED = r"""
#include "libgenp/gproc/HitsTable.h"
#include <iostream>
#include <cstdlib>
#include <map>
int main(int argc, char* argv[]) {
    // h <query> <reference> <tmq> <tmr> <score> <aligned> <gaps> <length>
    const size_t threads = argc > 1? (size_t)std::atoi(argv[1]): 1;  // Write's
    std::string kind, query;
    std::map<std::string, std::vector<CollectedHit>> queries;
    while(std::cin >> kind >> query) {
        CollectedHit hit;
        std::cin >> hit.reference >> hit.tmq >> hit.tmr >> hit.score >> hit.naligned >> hit.ngaps >> hit.length;
        queries[query].push_back(hit);
    }
    HitsTable table;
    for(const auto& q: queries) {
        std::vector<const CollectedHit*> hits;
        for(const CollectedHit& hit: q.second) hits.push_back(&hit);
        table.Add(q.first, q.first, hits, 0.205);
    }
    std::cout.flush();
    return table.Write("/dev/stdout", threads) < 0;
}
"""


def test_write_over_threads_gives_the_same_bytes(tmp_path):
    """Write over threads: the same bytes (chunks sorted and merged stably, formatted in order), ties of the key
    included."""
    rng = random.Random(5)
    source = tmp_path / "threaded.cpp"
    source.write_text(THREADED)
    binary = tmp_path / "threaded"
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-ffp-contract=off", "-I", str(ROOT / "method/sgseek/src"), "-o", str(binary),
                            str(source)], capture_output=True, text=True, check=False)
    assert build.returncode == 0, build.stderr[-3000:]
    hits = []
    for q in range(4):
        query = f"d{q}abc_.ent"
        for t in rng.sample(range(60), 25):
            tmq, tmr = f32(rng.choice([0.5, rng.random()])), f32(rng.random())
            hits.append((query, f"AF-X{t}-F1-model_v6", tmq, tmr, f32(max(tmq, tmr)), rng.choice([40, 50]), rng.choice([0, 10]),
                         rng.choice([100, 200])))
    text = ("".join(f"h {q} {r} {tmq!r} {tmr!r} {score!r} {a} {g} {n}\n" for q, r, tmq, tmr, score, a, g, n in hits)).encode()

    def written(threads: int) -> bytes:
        return subprocess.run([str(binary), str(threads)], input=text, capture_output=True, check=True).stdout
    one = written(1)
    assert one.count(b"\r\n") == len(hits) and all(len(row.split(b"\t")) == 6 for row in one.split(b"\r\n") if row)
    assert all(written(threads) == one for threads in (2, 3, 7, 1000))


ALIGNED = r"""
#include "libgenp/gproc/HitsTable.h"
#include <iostream>
#include <map>
int main(int argc, char* argv[]) {
    // h <query> <reference> <tmq> <tmr> <score> <aligned> <gaps> <length> <alignment text, "-" for none>;
    // r <query row> <reference row> <begcoords>: AlignmentText's
    const size_t threads = (size_t)std::atoi(argv[2]);
    std::string kind, query;
    std::map<std::string, std::vector<CollectedHit>> queries;
    while(std::cin >> kind >> query) {
        if(kind == "r") {
            std::string target; unsigned int begcoords; int matched = -1;
            std::cin >> target >> begcoords;
            std::cout << AlignmentText(query.c_str(), target.c_str(), (int)query.size(), begcoords, &matched) << "\t"
                      << matched << "\n";
            continue;
        }
        CollectedHit hit;
        std::string text;
        std::cin >> hit.reference >> hit.tmq >> hit.tmr >> hit.score >> hit.naligned >> hit.ngaps >> hit.length >> text;
        if(text != "-") { for(char& ch: text) if(ch == ',') ch = '\t'; hit.alignment = text; }
        queries[query].push_back(hit);
    }
    HitsTable table;
    for(const auto& q: queries) {
        std::vector<const CollectedHit*> hits;
        for(const CollectedHit& hit: q.second) hits.push_back(&hit);
        table.Add(q.first, q.first, hits, 0.205);
    }
    std::cout.flush();
    return table.Write(argv[1], threads, argc > 3? argv[3]: "") < 0;
}
"""


def test_alignment_text_and_the_alignments_table(tmp_path):
    """--alignments-table: AlignmentText's qstart, tstart (the begin coordinates' low and high 16 bits) and CIGAR (M a
    pair, I a query residue against '-', D a reference residue against '-'), its M count; the table written with an
    alignments path is the table without one, byte for byte, and the alignments file has a line a row in the table's
    order: query, target, the key as the table writes it, the hit's alignment text ("0\t0\t*" without one)."""
    source = tmp_path / "aligned.cpp"
    source.write_text(ALIGNED)
    binary = tmp_path / "aligned"
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-ffp-contract=off", "-I", str(ROOT / "method/sgseek/src"), "-o", str(binary),
                            str(source)], capture_output=True, text=True, check=False)
    assert build.returncode == 0, build.stderr[-3000:]
    cases = [("MKV--LA", "MRVQQLA", (3 << 16) | 7, "7\t3\t3M2D2M", 5), ("A", "C", (1 << 16) | 1, "1\t1\t1M", 1),
             ("ABC-D", "A--EF", (65535 << 16) | 2, "2\t65535\t1M2I1D1M", 2), ("AB-", "A-C", 0, "0\t0\t1M1I1D", 1)]
    text = "".join(f"r {q} {t} {b}\n" for q, t, b, *_ in cases)
    out = subprocess.run([str(binary), "/dev/null", "1"], input=text.encode(), capture_output=True, check=True).stdout
    assert out.decode().splitlines() == [f"{want}\t{matched}" for *_, want, matched in cases]

    rng = random.Random(7)
    hits = []
    for q in range(5):
        for t in rng.sample(range(80), 30):
            tmq, tmr = f32(rng.random()), f32(rng.random())
            aln = "-" if rng.random() < 0.1 else f"{rng.randint(1, 50)},{rng.randint(1, 50)},{rng.randint(1, 99)}M"
            hits.append(f"h d{q}abc_.ent AF-X{t}-F1-model_v6 {tmq!r} {tmr!r} {f32(max(tmq, tmr))!r} "
                        f"{rng.choice([40, 50])} {rng.choice([0, 10])} {rng.choice([100, 200])} {aln}")
    text = ("\n".join(hits) + "\n").encode()
    alone = tmp_path / "alone.tsv"
    subprocess.run([str(binary), str(alone), "1"], input=text, check=True)
    for threads in (1, 3, 1000):
        table, alignments = tmp_path / f"table{threads}.tsv", tmp_path / f"alignments{threads}.tsv"
        subprocess.run([str(binary), str(table), str(threads), str(alignments)], input=text, check=True)
        assert table.read_bytes() == alone.read_bytes()
        rows = [row.split("\t") for row in table.read_bytes().decode().split("\r\n") if row]
        lines = [line.split("\t") for line in alignments.read_text().split("\n") if line]
        assert len(lines) == len(rows) == len(hits) and all(len(line) == 6 for line in lines)
        assert [line[:3] for line in lines] == [row[:3] for row in rows]
        given = {}
        for h in hits:
            f = h.split()
            given[structure_id(f[1]), structure_id(f[2])] = ["0", "0", "*"] if f[9] == "-" else f[9].split(",")
        assert all(line[3:] == given[line[0], line[1]] for line in lines)


QTM = r"""
#include "libgenp/gproc/HitsTable.h"
#include <iostream>
#include <map>
int main() {
    // h <query> <reference> <tmq> <tmr> <score> <aligned> <gaps> <length>
    std::string kind, query;
    std::map<std::string, std::vector<CollectedHit>> queries;
    while(std::cin >> kind >> query) {
        CollectedHit hit;
        std::cin >> hit.reference >> hit.tmq >> hit.tmr >> hit.score >> hit.naligned >> hit.ngaps >> hit.length;
        queries[query].push_back(hit);
    }
    HitsTable table;
    table.KeyByQueryTM(true);
    for(const auto& q: queries) {
        std::vector<const CollectedHit*> hits;
        for(const CollectedHit& hit: q.second) hits.push_back(&hit);
        table.Add(q.first, q.first, hits, 0.205);
    }
    std::cout.flush();
    return table.Write("/dev/stdout") < 0;
}
"""


def test_the_alignment_task_keys_every_row_by_its_query_tm(tmp_path):
    """--alignments-table (the alignment task): HitsTable::KeyByQueryTM keys each row by its TM-score normalised by the
    query, as a double; the rows by that key, descending."""
    source = tmp_path / "qtm.cpp"
    source.write_text(QTM)
    binary = tmp_path / "qtm"
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-ffp-contract=off", "-I", str(ROOT / "method/sgseek/src"), "-o", str(binary),
                            str(source)], capture_output=True, text=True, check=False)
    assert build.returncode == 0, build.stderr[-3000:]
    rng = random.Random(9)
    hits = [(f"d{q}abc_.ent", f"AF-X{t}-F1-model_v6", f32(rng.random()), f32(rng.random()), rng.choice([40, 50]),
             rng.choice([0, 10]), rng.choice([100, 200])) for q in range(3) for t in rng.sample(range(50), 20)]
    text = "".join(f"h {q} {r} {tmq!r} {tmr!r} {max(tmq, tmr)!r} {a} {g} {n}\n" for q, r, tmq, tmr, a, g, n in hits)
    out = subprocess.run([str(binary)], input=text.encode(), capture_output=True, check=True).stdout.decode()
    rows = [row.split("\t") for row in out.split("\r\n") if row]
    want = {(structure_id(q), structure_id(r)): tmq for q, r, tmq, *_ in hits}
    assert len(rows) == len(hits) and all(float(row[2]) == want[row[0], row[1]] for row in rows)
    assert [float(row[2]) for row in rows] == sorted((float(row[2]) for row in rows), reverse=True)
