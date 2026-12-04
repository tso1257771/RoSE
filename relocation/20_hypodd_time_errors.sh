#!/usr/bin/env bash
# hypoDD's origin time errors of the step 8 runs.
#
# hypoDD computes a standard error for the origin time of every event, as for its location, but writes only the
# location errors (EX, EY, EZ) to hypoDD.reloc. hypodd_time_error.patch adds one output file, hypodd.reloc.et
# (hypoDD event id and origin time error in ms, at hypoDD's level: the standard error times 2.7955), and changes
# nothing else. This step builds hypoDD again from the same release with the QuakeConsensus patch and this patch
# (as quakeconsensus scripts/build_hypodd.sh builds it), reruns hypoDD in a copy of every run folder of step 8
# (work/hypodd/runs/<group>/<run>: the same dt.ct, event.sel, stations.dat, vel3d.mod and hypoDD.inp), and stops
# unless hypodd.reloc, hypodd.loc, hypodd.res, hypodd.src and hypodd.sta are byte-identical to those of step 8.
#
# Environment: PYTHON, QUAKECONSENSUS_SRC, ROSE_RELOCATION_OUT, ROSE_HYPODD_BIN (as 05_build_hypodd.sh), FC, CC,
# NCPU (runs at the same time, default 20).
# Writes work/hypodd_et_bin/hypoDD and work/hypodd_et/runs/<group>/<run>/ (the rerun, with hypodd.reloc.et).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PYTHON:-python}
QC=${QUAKECONSENSUS_SRC:-$($PY -c "import pathlib, quakeconsensus; print(pathlib.Path(quakeconsensus.__file__).resolve().parents[2])")}
OUT=${ROSE_RELOCATION_OUT:-$HERE/../outputs/relocation}
BIN=${ROSE_HYPODD_BIN:-$OUT/work/hypodd_bin}
ZIP="$BIN/HypoDD-V2.1b.zip"
SHA256=69dbe29e4c839c3801479690549e14c59cfc216cf416809e32043bd753be97cf
echo "$SHA256  $ZIP" | sha256sum -c - >/dev/null || { echo "no hypoDD 2.1b release at $ZIP: run 05_build_hypodd.sh" >&2; exit 1; }
RUNS="$OUT/work/hypodd/runs"
[ -d "$RUNS" ] || { echo "no $RUNS: run 08_hypodd.py" >&2; exit 1; }
DEST="$OUT/work/hypodd_et_bin"
WORKDIR="$OUT/work/hypodd_et/runs"
mkdir -p "$DEST" "$WORKDIR"

BUILD=$(mktemp -d "$DEST/build.XXXXXX")
python3 -m zipfile -e "$ZIP" "$BUILD"
SRC="$BUILD/fwaldhauser-HypoDD-fb40407"
patch -s -d "$SRC" -p1 < "$QC/scripts/hypodd_2.1b.patch"
patch -s -d "$SRC" -p1 < "$HERE/hypodd_time_error.patch"
make -s -C "$SRC/src/hypoDD" FC="${FC:-gfortran}" CC="${CC:-gcc}" \
    FFLAGS="-O -I$SRC/include -fcommon -std=legacy" CFLAGS="-O -I$SRC/include"
install -m 755 "$SRC/src/hypoDD/hypoDD" "$DEST/hypoDD"
echo "built $DEST/hypoDD from $SRC"

run_one() {  # $1 = <group>/<run>
    local d="$WORKDIR/$1" o="$RUNS/$1"
    mkdir -p "$d"
    cp "$o"/{dt.ct,event.sel,stations.dat,vel3d.mod,hypoDD.inp} "$d/"
    (cd "$d" && "$DEST/hypoDD" hypoDD.inp > hypoDD.stdout 2>&1) || { echo "hypoDD failed in $d" >&2; return 1; }
    for f in hypodd.reloc hypodd.loc hypodd.res hypodd.src hypodd.sta; do
        cmp -s "$d/$f" "$o/$f" || { echo "$1/$f differs from step 8" >&2; return 1; }
    done
    [ "$(wc -l < "$d/hypodd.reloc.et")" = "$(wc -l < "$d/hypodd.reloc")" ] || { echo "$1: rows of .et and .reloc differ" >&2; return 1; }
    echo "$1 identical, $(wc -l < "$d/hypodd.reloc.et") events"
}
export -f run_one
export DEST WORKDIR RUNS
(cd "$RUNS" && ls -d */*/) | sed 's#/$##' | xargs -P "${NCPU:-20}" -I{} bash -c 'run_one {}'
n=$(cd "$RUNS" && ls -d */*/ | wc -l); m=$(ls "$WORKDIR"/*/*/hypodd.reloc.et | wc -l)
[ "$n" = "$m" ] || { echo "$m of $n runs have hypodd.reloc.et" >&2; exit 1; }
echo "all $n runs reproduced step 8 byte for byte; origin time errors in $WORKDIR/*/*/hypodd.reloc.et"
