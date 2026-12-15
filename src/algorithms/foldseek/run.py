#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from benchmark.core import run_command

# The columns convertalis writes, and the columns the adapter parses. No TM-score column: ranking is by E-value and
# the alignment backtrace those columns need costs `-a 1`.
FORMAT = "query,target,alnlen,evalue,bits"

ALIGNMENT_COLUMNS = "qstart,tstart,cigar"
QTM_COLUMN = "qtmscore"


def sequence_stages(args):
    """AA-only control; explicit matrices prevent inheriting Foldseek's 3Di defaults."""
    parser = argparse.ArgumentParser(description="Amino-acid search control")
    parser.add_argument("--max-seqs", type=int, default=2000)
    parser.add_argument("-e", type=float, default=1e-3)
    options = parser.parse_args(args.args[1:] if args.args[:1] == ["--"] else args.args)
    if options.max_seqs <= 0 or options.e <= 0:
        raise ValueError("positive max-seqs and E-value required")
    pref, aln = args.output + ".pref", args.output + ".db"
    common = ["--sub-mat", "aa:blosum62.out,nucl:nucleotide.out",
              "--threads", str(args.threads)]
    return [
        ("aa-prefilter", [args.executable, "ungappedprefilter", args.query_db, args.target_db, pref,
                          "--gpu", "1", "--max-seqs", str(options.max_seqs),
                          "--comp-bias-corr", "1", *common]),
        ("aa-align", [args.executable, "align", args.query_db, args.target_db, pref, aln,
                      "-e", str(options.e), "--gap-open", "11", "--gap-extend", "1",
                      "--comp-bias-corr", "1", "--alignment-mode", "3", "-a", "1", *common]),
        ("aa-convertalis", [args.executable, "base:convertalis", args.query_db, args.target_db, aln,
                            args.output, "--format-output", FORMAT + ",pident,qcov,tcov",
                            "--gap-open", "11", "--gap-extend", "1", *common]),
    ]


def search_arguments(arguments: list[str], threads: int) -> list[str]:
    """Allow an explicit smaller thread count without repeating Foldseek's option."""
    remaining = []
    selected = None
    values = iter(arguments)
    for argument in values:
        if argument == "--threads" or argument.startswith("--threads="):
            if selected is not None:
                raise ValueError("Foldseek --threads may only be specified once")
            value = next(values, "") if argument == "--threads" else argument.partition("=")[2]
            try:
                selected = int(value)
            except ValueError:
                raise ValueError("Foldseek --threads requires an integer") from None
        else:
            remaining.append(argument)
    selected = threads if selected is None else selected
    if not 1 <= selected <= threads:
        raise ValueError(f"Foldseek --threads must be between 1 and the CPU budget ({threads})")
    return ["--threads", str(selected), *remaining]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True)
    parser.add_argument("--variant", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--sequence-only", action="store_true")
    parser.add_argument("--qtmscore", action="store_true", help="with --alignments: the exact qtmscore column too")
    parser.add_argument("--alignments", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tmp", required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=3600)
    # Target construction is separate; the adapter's query createdb is inside the search E2E.
    parser.add_argument("--query-db", required=True)
    parser.add_argument("--target-db", required=True)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    result = args.output + ".db"
    command = [
        args.executable, "search", args.query_db, args.target_db, result, args.tmp,
    ]
    command.extend(search_arguments(args.args[1:] if args.args[:1] == ["--"] else args.args, args.threads))
    if args.alignments:
        command.extend(["-a", "1"])
    stages = [("foldseek-search", command), ("foldseek-convertalis", [
            args.executable, "convertalis", args.query_db, args.target_db, result, args.output,
            "--format-output", FORMAT + ("," + ALIGNMENT_COLUMNS if args.alignments else "") + ("," + QTM_COLUMN if args.qtmscore else ""),
            "--threads", str(args.threads), *(["--exact-tmscore", "1"] if args.qtmscore else []),
        ])]
    if args.qtmscore and not args.alignments:
        raise ValueError("--qtmscore is --alignments'")
    if args.sequence_only:
        if args.alignments:
            raise ValueError("--alignments is not supported with --sequence-only")
        stages = sequence_stages(args)
    for name, command in stages:
        measured = run_command(command, Path(args.output).parent / name,
                               timeout_seconds=args.timeout, monitor_gpu=False)
        if measured.status != "ok":
            raise RuntimeError(f"{name}: {measured.status}; see {measured.stderr_path}")


if __name__ == "__main__":
    main()
