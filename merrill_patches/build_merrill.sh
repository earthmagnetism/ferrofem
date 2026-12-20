#!/usr/bin/env bash
# Build MERRILL 2.2.1 (source revision 568f96f) with the local patches in this folder.
#   0001, 0002: boundary-element assembly
#   0003: material-constant polynomials of Magnetite() and Iron() evaluated in double precision
# Usage: build_merrill.sh <merrill_src_568f96f.tgz> <output_binary> [--no-0003]
# Linux/Colab: needs gfortran, cmake, patch (apt-get install -y gfortran cmake patch).
set -euo pipefail
SRC_TGZ=$(realpath "$1"); OUT=$(realpath -m "$2"); SKIP3=${3:-}
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
tar xzf "$SRC_TGZ" -C "$WORK"
cd "$WORK/merrill_src"
patch -p1 < "$HERE/0001-boundmata-vertex-order.patch"
patch -p1 < "$HERE/0002-lindholm-outward-normal.patch"
if [ "$SKIP3" != "--no-0003" ]; then patch -p1 < "$HERE/0003-material-constants-double-precision.patch"; fi
mkdir build && cd build
LDFLAGS_EXTRA=""
if [ "$(uname)" = "Linux" ]; then LDFLAGS_EXTRA="-static-libgfortran -static-libgcc"; fi
cmake .. -DMERRILL_USE_H2LIB=OFF -DMERRILL_USE_HDF5=OFF -DMERRILL_USE_SHTOOLS=OFF \
         -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS="$LDFLAGS_EXTRA" > cmake.log
make -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)" > make.log 2>&1 || { tail -30 make.log; exit 1; }
mkdir -p "$(dirname "$OUT")"; cp merrill "$OUT"
echo "built $OUT"
printf 'Material: Type=Iron, TempC=590\nEnd\n' > t.mscr && "$OUT" t.mscr | grep "Lex(nm)"
rm -rf "$WORK"
