#!/usr/bin/env bash
# Build ph2dt and hypoDD 2.1b with QuakeConsensus's build script, used unchanged (scripts/build_hypodd.sh of
# the QuakeConsensus repository: the Zenodo release 10.5281/zenodo.14872913, its SHA-256 checked,
# scripts/hypodd_2.1b.patch applied, gfortran -std=legacy).
# The scripts/ folder is in the QuakeConsensus repository, not in the installed package: QUAKECONSENSUS_SRC
# names a clone (default: the checkout behind an editable install).
# Usage: 05_build_hypodd.sh [LOCAL_ZIP]   (a local copy of HypoDD-V2.1b.zip; otherwise the script downloads it)
# Programs: ROSE_HYPODD_BIN (default outputs/relocation/work/hypodd_bin). Writes work/hypodd_build.json.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PYTHON:-python}
QC=${QUAKECONSENSUS_SRC:-$($PY -c "import pathlib, quakeconsensus; print(pathlib.Path(quakeconsensus.__file__).resolve().parents[2])")}
[ -f "$QC/scripts/build_hypodd.sh" ] || { echo "no scripts/build_hypodd.sh under $QC: set QUAKECONSENSUS_SRC to a clone of QuakeConsensus" >&2; exit 1; }
OUT=${ROSE_RELOCATION_OUT:-$HERE/../outputs/relocation}
DEST=${ROSE_HYPODD_BIN:-$OUT/work/hypodd_bin}
mkdir -p "$DEST" "$OUT/work"
[ -n "${1:-}" ] && cp "$1" "$DEST/HypoDD-V2.1b.zip"
bash "$QC/scripts/build_hypodd.sh" "$DEST"
"$PY" - "$DEST" "$QC" "${FC:-gfortran}" "$OUT/work/hypodd_build.json" <<'PY'
import hashlib, json, subprocess, sys
dest, qc, fc, out = sys.argv[1:]
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
git = subprocess.run(["git", "-C", qc, "rev-parse", "HEAD"], capture_output=True, text=True)
info = {"release": "hypoDD 2.1b, https://doi.org/10.5281/zenodo.14872913",
        "zip_sha256": h(f"{dest}/HypoDD-V2.1b.zip"), "patch_sha256": h(f"{qc}/scripts/hypodd_2.1b.patch"),
        "build_script_sha256": h(f"{qc}/scripts/build_hypodd.sh"),
        "quakeconsensus_commit": git.stdout.strip() if git.returncode == 0 else None,
        "gfortran": subprocess.run([fc, "--version"], capture_output=True, text=True).stdout.splitlines()[0],
        "ph2dt_sha256": h(f"{dest}/ph2dt"), "hypoDD_sha256": h(f"{dest}/hypoDD")}
open(out, "w").write(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
PY
