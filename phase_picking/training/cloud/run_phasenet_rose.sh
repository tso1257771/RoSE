#!/usr/bin/env bash
# SeisBench PhaseNet fine-tuned on RoSE with torchrun on one node with several
# GPUs (4 x V100 32 GB by default). Uses the train and dev splits and their
# noise windows.
# ROSE_DIR names the unpacked rose folder and is required.
#
# Defaults (override through the environment):
#   * INIT_WEIGHTS=instance  warm start from sbm.PhaseNet.from_pretrained("instance")
#   * NORM=peak              peak amplitude normalisation
#   * SIGMA=10               width of the Gaussian onset label (samples)
#   * EPOCHS=100 / LR=1e-4
#
# The published PhaseNet-RoSE checkpoint used these settings on one GPU, so
# batch 256 (phase_picking/models/README.md). Here the per-GPU batch 256 gives
# an effective batch 1024 across 4 GPUs. Other variables: NPROC_PER_NODE / NUM_WORKERS / BATCH / CACHE.

set -euo pipefail
cd "$(dirname "$0")/.."

INIT_WEIGHTS="${INIT_WEIGHTS:-instance}"

# Pre-fetch pretrained weights in a single non-DDP process so all four
# torchrun ranks find them cached. Without this, ranks race on the
# download and Nth process aborts with "Found partial instance".
if [[ "$INIT_WEIGHTS" != "scratch" ]]; then
  echo "[pre-fetch] PhaseNet pretrained weights: ${INIT_WEIGHTS}"
  python -c "import seisbench.models as sbm; sbm.PhaseNet.from_pretrained('${INIT_WEIGHTS}')" \
    || { echo "Pre-fetch failed for PhaseNet/${INIT_WEIGHTS}"; exit 1; }
fi

torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-4}" \
  train_phasenet_rose.py \
  --rose-dir "${ROSE_DIR:?set ROSE_DIR to the unpacked rose folder}" \
  --out-dir  "${OUT_DIR:-${ROSE_TRAIN_OUT_DIR:-checkpoints}/phasenet_rose}" \
  --epochs        "${EPOCHS:-100}" \
  --batch-size    "${BATCH:-256}" \
  --lr            "${LR:-1e-4}" \
  --num-workers   "${NUM_WORKERS:-2}" \
  --sigma         "${SIGMA:-10}" \
  --cache         "${CACHE:-none}" \
  --init-weights  "${INIT_WEIGHTS}" \
  --norm          "${NORM:-peak}" \
  --include-noise
