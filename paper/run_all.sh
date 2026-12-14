#!/usr/bin/env bash
# Figures, Table 3 and the text numbers of the dataset paper, from the data record and the benchmark tables of
# this toolkit. _common.py gives the paths.
# Environment: PYTHON (with cartopy; default python), ROSE_RELEASE (the unpacked data record), ROSE_RESULTS
# (benchmark tables; default phase_picking/results), ROSE_PAPER_OUT (default outputs/paper), MARTIN_VP_NC
# (optional: a local file of the Martin et al. (2006) P model, for the paper's Fig. 5).
# fig_waveforms.py and subset_scores.py make a figure and scores that the paper does not show.
# Each script's printed numbers go to ROSE_PAPER_OUT/<script>.out. Fig. 5 is drawn on Table 2 of Koulakov
# et al. (2010) (Fig05_Relocate_Koulakov), and with MARTIN_VP_NC also on the Martin model (Fig05_Relocate,
# printed numbers in fig05_relocate_martin.out).
set -euo pipefail
# relative paths in the environment are taken from the folder the script is called from
for v in ROSE_RELEASE ROSE_RESULTS ROSE_PAPER_OUT MARTIN_VP_NC; do
    if [ -n "${!v:-}" ] && [[ "${!v}" != /* ]]; then export "$v=$PWD/${!v}"; fi
done
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PYTHON:-python}
export MPLBACKEND=Agg
OUT=${ROSE_PAPER_OUT:-../outputs/paper}
mkdir -p "$OUT"
for s in fig01_map.py fig_waveforms.py fig02_snr.py fig03_pick_stat.py fig04_catalog_stat.py fig05_relocate.py \
         table03_benchmark.py subset_scores.py text_numbers.py; do
    echo "==> $s"
    "$PY" "$s" > "$OUT/${s%.py}.out"
done
if [ -n "${MARTIN_VP_NC:-}" ]; then
    echo "==> fig05_relocate.py --vrancea-model martin"
    "$PY" fig05_relocate.py --vrancea-model martin > "$OUT/fig05_relocate_martin.out"
fi
echo "outputs in $OUT"
