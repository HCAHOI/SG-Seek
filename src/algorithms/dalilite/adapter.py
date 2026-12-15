from __future__ import annotations

import csv
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmark.core import run_command

from ..base import Adapter, SearchBatch, structure_id


# DaliLite v5's database search (dali.pl --query --db), in its exhaustive mode or, with --hierarchical in args, its
# representative-then-BLAST mode.
class DaliLiteAdapter(Adapter):
    FAILURE_MARKERS = ("Segmentation fault", "ERROR running", "STOP # ERROR:", "STOP: ",
                       "BLAST job failed", "curl: (")

    def prepare(self, workload: str) -> None:
        super().prepare(workload)
        if "--walk" in self.config.get("args", []):
            # The walk reads stored neighbours from the FSSP knowledge base (FSSP.pm), which by default is a PDB-only
            # web service; without a local base for the targets it would query that service with our codes.
            raise ValueError("DaliLite --walk needs a local FSSP knowledge base of the targets")

    # Dali codes are four base-36 characters. Targets count up from 0000 and queries down from zzzz, so a code names one
    # structure: the hierarchical search reports the query's comparison with itself under the query's own code, which
    # a shared space would decode as the target with the same index.
    def _import_structures(self, paths, directory, descending=False):
        paths = list(dict.fromkeys(paths))
        if len(paths) > 36**4:
            raise ValueError("Dali input exceeds the four-character identifier space")
        directory.mkdir()
        alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"

        def convert(index_path):
            index, path = index_path
            number = 36**4 - 1 - index if descending else index
            code = "".join(alphabet[number // 36**power % 36] for power in (3, 2, 1, 0))
            work = directory / f"{index:07d}"
            work.mkdir()
            (work / "DAT").mkdir()
            # Relative filenames fit the native Fortran reader's 80-character path limit.
            if path.suffix == ".gz":
                with gzip.open(path, "rb") as source, (work / "input.pdb").open("wb") as output:
                    shutil.copyfileobj(source, output)
            else:
                shutil.copyfile(path, work / "input.pdb")
            result = run_command([
                "perl", str(Path(self.executable).with_name("import.pl")),
                "--pdbfile", "input.pdb", "--pdbid", code, "--dat", "DAT", "--clean",
            ], work / "log", cwd=work, monitor_gpu=False,
                env=self.config.get("environment"),
                timeout_seconds=self.config.get("timeout_seconds", 3600))
            if result.status != "ok":
                return path, f"import failed: {result.failure_reason}"
            files = list((work / "DAT").glob(code + "*.dat"))
            if len(files) != 1:
                return path, f"imported {len(files)} chains"
            if int(files[0].read_text().splitlines()[0].split()[2]) == 0:
                return path, "imported zero residues"
            (work / "input.pdb").unlink()
            return path, files[0]

        with ThreadPoolExecutor(max_workers=int(self.config["cpu_threads"])) as pool:
            return dict(pool.map(convert, enumerate(paths)))

    # Imports one side into DAT-<side> (links to each structure's DAT file) and <side>.list (Dali codes in file
    # order); a structure Dali cannot import is left out and listed in <side>-skipped.tsv.
    def _import_side(self, item: SearchBatch, directory: Path, side: str) -> None:
        folder = item.query_dir if side == "query" else item.target_dir
        paths = sorted(path for path in folder.iterdir() if path.is_file())
        if len(paths) != item.metadata[side + "_count"]:
            raise ValueError(f"Dali {side} input count differs from the dataset")
        if side == "query" and len(paths) + len(self.search_names.get("target", {})) > 36**4:
            raise ValueError("Dali queries and targets exceed the four-character identifier space")
        imported = self._import_structures(paths, directory / f"imports-{side}", descending=side == "query")
        data = directory / f"DAT-{side}"
        data.mkdir()
        names, codes, skipped = {}, [], []
        for path in paths:
            source = imported[path]
            if isinstance(source, str):
                skipped.append(f"{path.name}\t{source}\n")
                continue
            (data / source.name).symlink_to(source)
            names[source.stem[:4]] = structure_id(path.name)
            self.search_paths.setdefault(side, {})[source.stem[:4]] = path
            codes.append(source.stem + "\n")
        (directory / f"{side}.list").write_text("".join(codes))
        (directory / f"{side}-skipped.tsv").write_text("".join(skipped))
        self.search_names[side] = names

    def build_index(self, item: SearchBatch, directory: Path) -> bool:
        self.index_directory = directory
        self.search_names = {}
        self.search_paths = {}
        self._import_side(item, directory, "target")
        if "--hierarchical" in self.config.get("args", []):
            # The representative set stands in for Dali's PDB25 / PDB90: the targets clustered by cd-hit at 70 %
            # identity; the BLAST database is every target.
            fasta = directory / "targets.fasta"
            with (directory / "target.list").open() as source, fasta.open("w") as output:
                subprocess.run([str(Path(self.executable).with_name("dat2fasta.pl")), str(directory / "DAT-target")],
                               stdin=source, stdout=output, check=True,
                               env={**os.environ, **(self.config.get("environment") or {})},
                               timeout=self.config.get("timeout_seconds", 3600))
            commands = [
                ["makeblastdb", "-in", str(fasta), "-out", str(directory / "targets.blast"), "-dbtype", "prot"],
                ["cd-hit", "-i", str(fasta), "-o", str(directory / "representatives.fasta"), "-c", "0.7", "-d", "0",
                 "-T", str(self.config["cpu_threads"]), "-M", "8000"],
            ]
            for index, command in enumerate(commands):
                result = run_command(command, directory / f"prepare-search-{index}", monitor_gpu=False,
                                     env=self.config.get("environment"),
                                     timeout_seconds=self.config.get("timeout_seconds", 3600))
                if result.status != "ok":
                    raise RuntimeError(f"Dali search preparation failed: {result.failure_reason}")
            representatives = [line[1:].split()[0] for line in
                               (directory / "representatives.fasta").read_text().splitlines() if line.startswith(">")]
            if not representatives:
                raise ValueError("Dali representative set is empty")
            (directory / "representatives.list").write_text("\n".join(representatives) + "\n")
        return True

    def prepare_search(self, item: SearchBatch, directory: Path) -> None:
        self._import_side(item, directory, "query")
        self.search_environment = {
            "query_list": directory / "query.list", "db_list": self.index_directory / "target.list",
            "dat1": directory / "DAT-query", "dat2": self.index_directory / "DAT-target",
        }

    def command(self, item: SearchBatch, artifact_dir: Path) -> list[str]:
        assets = self.search_environment
        return [
            sys.executable, "-m", "algorithms.dalilite.run_batch",
            "--dali", self.executable, "--query-list", str(assets["query_list"]), "--db", str(assets["db_list"]),
            "--dat1", str(assets["dat1"]), "--dat2", str(assets["dat2"]),
            "--output-dir", str(artifact_dir / "dali-batch"), "--jobs", str(self.config["cpu_threads"]),
            "--", *self.arguments(item, artifact_dir), *self.hierarchical_arguments(),
        ]

    def hierarchical_arguments(self) -> list[str]:
        if "--hierarchical" not in self.config.get("args", []):
            return []
        return ["--repset", str(self.index_directory / "representatives.list"),
                "--BLAST_DB", str(self.index_directory / "targets.blast")]

    # Every query's summary (<code>.txt): rows "No: Chain Z rmsd lali nres %id", ranked by Z. A query Dali could not
    # import, or with no hit, gives no row.
    def parse(self, item: SearchBatch, artifact_dir: Path) -> dict:
        stderr = (artifact_dir / "stderr.txt").read_text(errors="replace")
        if any(marker in stderr for marker in self.FAILURE_MARKERS):
            raise ValueError("DaliLite reported an internal failure")
        rows: list[tuple[str, str, float]] = []
        queries: set[str] = set()
        for output in sorted((artifact_dir / "dali-batch").glob("job-*/*.txt")):
            text = output.read_text(errors="replace")
            query_match = re.search(r"^# Query:\s*(\S+)", text, re.MULTILINE)
            if not query_match:
                continue
            query = query_match.group(1)[:4]
            queries.add(query)
            for target, score in re.findall(
                r"^\s*\d+:\s+(\S+)\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?=\s)", text, re.MULTILINE,
            ):
                if target[:4] == query:
                    continue  # the query against itself (hierarchical search), not a target
                rows.append((self.search_names["query"][query], self.search_names["target"][target[:4]], float(score)))
        expected = {code[:4] for code in self.search_environment["query_list"].read_text().split()}
        if queries != expected:
            raise ValueError(f"DaliLite search output is incomplete: {len(expected - queries)} queries missing")
        out = self.write_hits(rows, artifact_dir, max_per_query=self.config.get("max_hits_per_query"))
        if self.config.get("alignments"):
            out.update(self._alignments(artifact_dir))
        return out

    # Geometric evaluation: each hit's structural equivalences ("# Structural equivalences" blocks, --outfmt
    # summary,equivalences) as residue pairs in the evaluators' CA order (read_ca: first model, ATOM CA, altloc ' '/'A'),
    # located by the PDB residue numbers Dali prints at both ends of every segment.
    def _alignments(self, artifact_dir: Path) -> dict:
        residues = {}

        def numbers(side, code):
            key = (side, code)
            if key not in residues:
                path = self.search_paths[side][code]
                opener = gzip.open if path.name.endswith(".gz") else open
                order = {}
                with opener(path, "rt") as handle:
                    for line in handle:
                        if line.startswith("ENDMDL"):
                            break
                        if line.startswith("ATOM") and line[12:16] == " CA " and line[16:17] in (" ", "A"):
                            order.setdefault(int(line[22:26]), len(order))
                residues[key] = order
            return residues[key]

        segment = re.compile(r"^\s*\d+:\s+(\S+)\s+(\S+)\s+(\d+)\s+-\s+(\d+)\s+<=>\s+(\d+)\s+-\s+(\d+)\s+"
                             r"\(\S+\s+(-?\d+)\S*\s+-\s+\S+\s+(-?\d+)\S*\s+<=>\s+\S+\s+(-?\d+)\S*\s+-\s+\S+\s+(-?\d+)\S*\s*\)")
        hits = {}
        for row in csv.reader((artifact_dir / "normalized_hits.tsv").open(), delimiter="\t"):
            hits[(row[0], row[1])] = float(row[2])
        pairs, skipped = {}, 0
        for output in sorted((artifact_dir / "dali-batch").glob("job-*/*.txt")):
            text = output.read_text(errors="replace")
            if "# Structural equivalences" not in text:
                continue
            block = text.split("# Structural equivalences", 1)[1].split("# Translation-rotation", 1)[0]
            for line in block.splitlines():
                m = segment.match(line)
                if not m:
                    continue
                qcode, tcode = m.group(1).replace("-", "")[:4], m.group(2).replace("-", "")[:4]
                a, b, c, d = (int(m.group(i)) for i in range(3, 7))
                qa, qb, tc, td = (int(m.group(i)) for i in range(7, 11))
                qn, tn = numbers("query", qcode), numbers("target", tcode)
                if qa not in qn or qb not in qn or tc not in tn or td not in tn or \
                        qn[qb] - qn[qa] != b - a or tn[td] - tn[tc] != d - c or b - a != d - c:
                    skipped += 1
                    continue
                key = (self.search_names["query"][qcode], self.search_names["target"][tcode])
                pairs.setdefault(key, []).extend(zip(range(qn[qa], qn[qb] + 1), range(tn[tc], tn[td] + 1)))
        path = artifact_dir / "alignments.tsv"
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            for (q, t), pp in pairs.items():
                pp.sort()
                ops, (pq, pt) = [], pp[0]
                for i, j in pp[1:]:
                    if i <= pq or j <= pt:
                        continue
                    ops += [(i - pq - 1, "I"), (j - pt - 1, "D"), (1, "M")]
                    pq, pt = i, j
                cigar = "1M" + "".join(f"{n}{op}" for n, op in ops if n > 0)
                writer.writerow((q, t, hits.get((q, t), 0.0), pp[0][0] + 1, pp[0][1] + 1, cigar))
        (artifact_dir / "alignments-skipped.json").write_text(json.dumps({"segments_skipped": skipped, "pairs": len(pairs)}))
        return {"alignments": str(path)}
