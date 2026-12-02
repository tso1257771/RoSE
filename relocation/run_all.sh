#!/usr/bin/env bash
# The relocation from start to end. Each step reads the release (ROSE_RELEASE), the files of this folder and
# the outputs of the steps before it; common.py gives every path.
#
#   step  script               time (20 CPUs)   writes
#   1     01_prepare.py        1 min            work/sites.csv, picks_input.csv, seeds.csv
#   2     02_velocity.py       seconds          work/velocity.npz
#   3     03_tables.py         5 min            ROSE_RELOCATION_TABLES/tt_<hash>.npy (7.3 GB)
#   4     04_adloc.py          45-70 min        adloc_catalog.csv, adloc_picks.csv, station_terms.csv
#   5     05_build_hypodd.sh   1 min            ROSE_HYPODD_BIN/ph2dt, hypoDD
#   6     06_hypodd_model.py   seconds          work/hypodd/vel3d.mod
#   7     07_starts.py         seconds          work/starts.csv
#   8     08_hypodd.py         50 min           hypodd_events.csv, work/hypodd/runs/
#   9     09_product.py        5 min            catalog.csv, picks.csv, catalog_details.csv
#   10    summary.py           seconds          summary.md (the numbers of the run)
#   11    11_release.py        1 min            ROSE_RELEASE_OUT: the release with the product's hypocentres
#                                               (only when asked for, e.g. run_all.sh 11 11)
#
# Environment:
#   PYTHON                  Python with QuakeConsensus and its pipeline extra (default: python)
#   ROSE_PYKONAL_PYTHON     Python with PyKonal 0.4.1 (default: PYTHON)
#   ROSE_RELEASE            the unpacked data record (default: data/ of this checkout)
#   ROSE_RELOCATION_OUT     outputs (default: outputs/relocation/ of this checkout)
#   ROSE_RELOCATION_TABLES  travel-time tables (default: ROSE_RELOCATION_OUT/work/tables)
#   ROSE_HYPODD_BIN         hypoDD programs (default: ROSE_RELOCATION_OUT/work/hypodd_bin)
#   QUAKECONSENSUS_SRC      a clone of QuakeConsensus, for scripts/build_hypodd.sh (default: the editable install)
#   HYPODD_ZIP              a local copy of HypoDD-V2.1b.zip (default: downloaded from Zenodo)
#   ROSE_FIXED_FLAG         CSV of event_index, raw_depth_fixed; needed only when the release catalogue has no
#                           raw_depth_fixed column
#   NCPU                    ADLoc workers (default 20)
#   ROSE_RELEASE_OUT        step 11: the new release folder (must not exist; same drive as ROSE_RELEASE)
#
# Usage: run_all.sh [FIRST [LAST]]     e.g. run_all.sh 8 9
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PYTHON:-python}
export PYTHON=$PY
FIRST=${1:-1}; LAST=${2:-10}
step() { [ "$1" -ge "$FIRST" ] && [ "$1" -le "$LAST" ]; }
log() { echo "$(date '+%F %T') step $*"; }

step 1 && { log 1 prepare; $PY 01_prepare.py; }
step 2 && { log 2 velocity grid; $PY 02_velocity.py; }
step 3 && { log 3 travel-time tables; $PY 03_tables.py; }
step 4 && { log 4 ADLoc and station terms; $PY 04_adloc.py --ncpu "${NCPU:-20}"; }
step 5 && { log 5 build hypoDD; bash 05_build_hypodd.sh ${HYPODD_ZIP:+"$HYPODD_ZIP"}; }
step 6 && { log 6 hypoDD model; $PY 06_hypodd_model.py; }
step 7 && { log 7 starts; $PY 07_starts.py; }
step 8 && { log 8 hypoDD; $PY 08_hypodd.py; }
step 9 && { log 9 product; $PY 09_product.py ${ROSE_FIXED_FLAG:+--fixed-flag "$ROSE_FIXED_FLAG"}; }
step 10 && { log 10 summary; $PY summary.py; }
step 11 && { log 11 release; $PY 11_release.py --out "${ROSE_RELEASE_OUT:?step 11 needs ROSE_RELEASE_OUT}"; }
log done
