#!/bin/bash
# Reseek v3.01 built on the machine that runs it. The authors' release binary (v3.01) is
# compiled for a newer CPU and stops with SIGILL on older Xeons (e.g. Gold 5218), so this builds the source with the
# authors' own native build (src/make_native.bash, -march=native): rcedgar/reseek 0fb5c70, which is v3.01 (a89a23b)
# plus the vendored build script and atomic-initialiser fixes for newer compilers, no change to the algorithm.
#   bash install/reseek.sh [DIR]     (default: the directory of configs/paths.toml's reseek; the binary is DIR/reseek)
# RESEEK_LINK=--nostatic links dynamically where the toolchain has no static C library.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR=${1:-$(cd "$ROOT" && PYTHONPATH=src python3 -c 'from benchmark.config import path; print(path("reseek").parent)')}
REV=0fb5c70c483004fbde4243da8a7960627be994f1
mkdir -p "$DIR"
[ -d "$DIR/src/.git" ] || git clone -q https://github.com/rcedgar/reseek.git "$DIR/src"
git -C "$DIR/src" checkout -q --detach "$REV"
# make_native.bash's command with the compiler named (the node's g++ 8.5 is too old: env.sh's g++ 12), as a
# Makefile (make -j64) rather than make.bash, which needs GNU parallel
(cd "$DIR/src/src" && mkdir -p ../bin && ./gitver.bash &&
 python3 ../py/vcxproj_make_0c8d9d1.py --openmp --cppcompiler "${CXX:-g++}" --ccompiler "${CC:-gcc}" ${RESEEK_LINK:-} 2> vcxproj.log) ||
 { tail -20 "$DIR/src/src/make.stderr"; exit 1; }
cp "$DIR/src/bin/reseek" "$DIR/reseek"
"$DIR/reseek" -version
