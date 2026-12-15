"""The coarse alignment's learned letters (coarse_letters.py): the database copy, the index's record and matrix."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from algorithms.sgseek import coarse_letters  # noqa: E402

RECORDS = {1: "MKVL", 2: "GA", 5: "PQRST"}   # key -> sequence (its 3Di the same length)


def foldseek_db(prefix: Path) -> str:
    """A three-entry Foldseek structure database: each part's records, index and type, the lookup."""
    for part in ("", "_ss", "_ca", "_h"):
        offset, lines, body = 0, [], b""
        for k, s in RECORDS.items():
            record = {"": s, "_ss": s.lower(), "_ca": "c" * (12 * len(s)), "_h": f"d{k}"}[part].encode() + b"\n\0"
            body += record
            lines.append(f"{k}\t{offset}\t{len(record)}\n")
            offset += len(record)
        Path(f"{prefix}{part}").write_bytes(body)
        Path(f"{prefix}{part}.index").write_text("".join(lines))
        Path(f"{prefix}{part}.dbtype").write_bytes(part.encode() or b"aa")
    Path(f"{prefix}.lookup").write_text("".join(f"{k}\td{k}\t0\n" for k in RECORDS))
    return str(prefix)


def letters_of(order=(5, 1, 2)):
    """learned_a letters in gpu_scan.tokens' arrays, keys in the given order: letter i of entry k is (k + i) % 20."""
    lens = np.array([len(RECORDS[k]) for k in order], np.int64)
    tok = np.concatenate([(k + np.arange(len(RECORDS[k]))) % 20 for k in order]).astype(np.uint8)
    return {"keys": np.array(order), "learned_a_len": lens, "learned_a_tok": tok}


def test_the_copy_refuses_letters_that_do_not_fit(tmp_path):
    src = foldseek_db(tmp_path / "db")
    a = letters_of((1, 2))   # no letters for 5
    with pytest.raises(ValueError, match="no letters"):
        coarse_letters.letter_db(src, str(tmp_path / "c1" / "db"), a["keys"], a["learned_a_len"], a["learned_a_tok"])
    lens = np.array([4, 2, 4])   # 5 has 5 residues
    with pytest.raises(SystemExit):
        coarse_letters.letter_db(src, str(tmp_path / "c2" / "db"), [1, 2, 5], lens, np.zeros(10, np.uint8))
    with pytest.raises(ValueError, match="letters up to 20"):
        coarse_letters.letter_db(src, str(tmp_path / "c3" / "db"), [1, 2, 5], [4, 2, 5], np.full(11, 20, np.uint8))


def matrix20():
    m = np.full((20, 20), -4, np.int64)
    np.fill_diagonal(m, 12)
    return m


def test_the_index_s_record_matrix_and_foldseek_options(tmp_path):
    src = foldseek_db(tmp_path / "db")
    index = tmp_path / "idx"
    copy, record = coarse_letters.build(src, index, letters_of(), "model.pt", matrix=matrix20())
    assert copy == str(index / "coarse" / "db") and Path(copy + "_ss").is_file()
    assert json.loads((index / "coarse" / "coarse.json").read_text()) == record
    assert (record["letters"], record["gap_open"], record["gap_extend"], record["entries"]) == ("learned_a", 10, 2, 3)
    # Foldseek's .out: 20 letters + X, lambda ln2/4, the database's letter frequencies as the background
    lines = (index / "coarse" / "learned_a.out").read_text().splitlines()
    assert lines[2].endswith("0.173287") and lines[3].split() == list("ACDEFGHIKLMNPQRSTVWY") + ["X"]
    assert lines[4].split()[:3] == ["A", "12", "-4"] and len(lines) == 4 + 21
    background = [float(x) for x in lines[1].split(":")[1].split()]
    tok = letters_of()["learned_a_tok"]
    assert np.allclose(background[:20], np.bincount(tok, minlength=20) / len(tok), atol=1e-6)
    matrix = str((index / "coarse" / "learned_a.out").absolute())
    assert coarse_letters.foldseek_args(index) == ["--sub-mat", f"aa:{matrix},nucl:{matrix}", "--gap-open",
                                                   "aa:10,nucl:10", "--gap-extend", "aa:2,nucl:2"]
    with pytest.raises(ValueError):
        coarse_letters.check_line(["-s", "9.5", "--gap-extend", "aa:1,nucl:1"])
    coarse_letters.check_line(["-s", "9.5", "--alignment-type", "2"])


def subset_db(src: str, dst: str, keys, ss_override) -> None:
    """A record-by-record reference for letter_db: src's entries `keys` at dst, data files linked, `_ss` rewritten
    from ss_override (key -> letters)."""
    from algorithms.sgseek.index import alphabet_eval as ae
    keys = set(keys)
    for part in ("", "_h", "_ca", "_ss"):
        index = [r for r in ae.read_index(src + part + ".index") if r[0] in keys]
        Path(dst + part + ".dbtype").write_bytes(Path(src + part + ".dbtype").read_bytes())
        if part == "_ss":
            offset, lines = 0, []
            with open(dst + "_ss", "wb") as f:
                for k, _o, n in index:
                    f.write(ss_override[k].encode() + b"\n\0")
                    lines.append(f"{k}\t{offset}\t{n}\n")
                    offset += n
            Path(dst + "_ss.index").write_text("".join(lines))
            continue
        Path(dst + part).symlink_to(os.path.realpath(src + part))
        Path(dst + part + ".index").write_text("".join(f"{k}\t{o}\t{n}\n" for k, o, n in index))
    with open(src + ".lookup") as f:
        Path(dst + ".lookup").write_text("".join(l for l in f if int(l.split("\t")[0]) in keys))


def test_the_copy_is_the_record_by_record_subset_written_by_array(tmp_path):
    """letter_db writes the same bytes as the record-by-record subset_db, whatever the letters' order."""
    src = foldseek_db(tmp_path / "db")
    chars = "ACDEFGHIKLMNPQRSTVWY"
    for order in ((1, 2, 5), (5, 1, 2)):
        a = letters_of(order)
        mine, theirs = str(tmp_path / f"m{order[0]}" / "db"), str(tmp_path / f"t{order[0]}" / "db")
        coarse_letters.letter_db(src, mine, a["keys"], a["learned_a_len"], a["learned_a_tok"])
        Path(theirs).parent.mkdir()
        ends = np.cumsum(a["learned_a_len"])
        subset_db(src, theirs, list(RECORDS), {int(k): "".join(chars[t] for t in a["learned_a_tok"][e - n:e])
                                                   for k, n, e in zip(a["keys"], a["learned_a_len"], ends)})
        for part in ("", "_h", "_ca", "_ss"):
            for suffix in ("", ".index", ".dbtype"):
                assert Path(mine + part + suffix).read_bytes() == Path(theirs + part + suffix).read_bytes(), part + suffix
        assert Path(mine + ".lookup").read_bytes() == Path(theirs + ".lookup").read_bytes()
    # an index whose numbers are not in their one decimal form is written formatted, as subset_db writes it
    Path(src + "_h.index").write_text(Path(src + "_h.index").read_text().replace("1\t0\t", "1\t00\t", 1))
    a = letters_of()
    mine, theirs = str(tmp_path / "m0" / "db"), str(tmp_path / "t0" / "db")
    coarse_letters.letter_db(src, mine, a["keys"], a["learned_a_len"], a["learned_a_tok"])
    Path(theirs).parent.mkdir()
    ends = np.cumsum(a["learned_a_len"])
    subset_db(src, theirs, list(RECORDS), {int(k): "".join(chars[t] for t in a["learned_a_tok"][e - n:e])
                                               for k, n, e in zip(a["keys"], a["learned_a_len"], ends)})
    assert "00" in Path(src + "_h.index").read_text()
    assert Path(mine + "_h.index").read_bytes() == Path(theirs + "_h.index").read_bytes()
    assert b"00" not in Path(mine + "_h.index").read_bytes()
