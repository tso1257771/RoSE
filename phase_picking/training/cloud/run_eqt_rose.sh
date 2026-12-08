#!/usr/bin/env bash
# SeisBench EQTransformer fine-tuned on RoSE with torchrun on one node with
# several GPUs (4 x V100 32 GB by default). Uses the train and dev splits and
# their noise windows.
# ROSE_DIR names the unpacked rose folder and is required.
#
# Defaults (override through the environment):
#   * INIT_WEIGHTS=instance         warm start from the INSTANCE weights
#   * NORM=peak                     peak amplitude normalisation
#   * SIGMA=10                      width of the Gaussian onset label (samples)
#   * LR=1e-4 / EPOCHS=100
#   * BATCH=64 / NUM_WORKERS=2 / CACHE=none
#   * DETECTION_FACTOR=0.7          detection label from P to about S + 18 s;
#                                   1.4 would give a box of about 60-72 s,
#                                   past the coda of RoSE local events
#
# The published EQT-RoSE checkpoint used these settings on one GPU, so batch 64
# (phase_picking/models/README.md). Here the per-GPU batch 64 gives an
# effective batch 256 across 4 GPUs.

set -euo pipefail
cd "$(dirname "$0")/.."

INIT_WEIGHTS="${INIT_WEIGHTS:-instance}"

# Pre-fetch pretrained weights single-process so DDP ranks find them cached.
if [[ "$INIT_WEIGHTS" != "scratch" ]]; then
  echo "[pre-fetch] EQTransformer pretrained weights: ${INIT_WEIGHTS}"
  python -c "import seisbench.models as sbm; sbm.EQTransformer.from_pretrained('${INIT_WEIGHTS}')" \
    || { echo "Pre-fetch failed for EQT/${INIT_WEIGHTS}"; exit 1; }
fi

torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-4}" \
  train_eqt_rose.py \
  --rose-dir "${ROSE_DIR:?set ROSE_DIR to the unpacked rose folder}" \
  --out-dir  "${OUT_DIR:-${ROSE_TRAIN_OUT_DIR:-checkpoints}/eqt_rose}" \
  --epochs            "${EPOCHS:-100}" \
  --batch-size        "${BATCH:-64}" \
  --lr                "${LR:-1e-4}" \
  --num-workers       "${NUM_WORKERS:-2}" \
  --sigma             "${SIGMA:-10}" \
  --bandpass-low      "${BANDPASS_LOW:-1.0}" \
  --bandpass-high     "${BANDPASS_HIGH:-45.0}" \
  --cache             "${CACHE:-none}" \
  --init-weights      "${INIT_WEIGHTS}" \
  --norm              "${NORM:-peak}" \
  --detection-factor  "${DETECTION_FACTOR:-0.7}" \
  --include-noise
