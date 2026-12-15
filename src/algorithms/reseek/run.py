"""Reseek v3 search: converts the query structures to Reseek's binary format (part of the search, as query
processing is), then searches them against a target database already converted by the adapter's index build.

    python -m algorithms.reseek.run --reseek BIN --queries DIR --db DB.bcb --out DIR --threads N
                                     --mode fast|sensitive|verysensitive --stats family|superfamily|fold
"""
import argparse
import subprocess
from pathlib import Path

# query, target, alignment ends and lengths, the P-value Reseek ranks by, its test statistic (raw) and the alignment
COLUMNS = "query+target+qlo+qhi+tlo+thi+ql+tl+pvalue+raw+cigar"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reseek", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--db", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--mode", choices=("fast", "sensitive", "verysensitive"), required=True)
    p.add_argument("--stats", choices=("family", "superfamily", "fold"), required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # -nochainchar: labels are file stems, without Reseek's "_<chain>" suffix. One thread: v3.01's multithreaded
    # -convert crashes now and then ("double free or corruption"; 2 of 9 runs at 64 threads, 3 of 40 with
    # the authors' release binary elsewhere, none of 40 at one thread); a search's few hundred queries take under a second.
    subprocess.run([a.reseek, "-convert", a.queries, "-bcb", str(out / "queries.bcb"), "-nochainchar",
                    "-threads", "1", "-log", str(out / "convert.log")], check=True)
    # -pvalue 1 writes every hit that passes Reseek's filters; the evaluators rank by it and choose their own depth
    subprocess.run([a.reseek, "-search", str(out / "queries.bcb"), "-db", a.db, "-output", str(out / "hits.tsv"),
                    f"-{a.mode}", "-stats", a.stats, "-pvalue", "1", "-nochainchar", "-columns", COLUMNS,
                    "-threads", str(a.threads), "-log", str(out / "search.log")], check=True)


if __name__ == "__main__":
    main()
