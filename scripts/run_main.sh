#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
DATASET="${DATASET:?Set DATASET to iemocap, meld, or m3ed}"
DEVICE="${DEVICE:-cuda:0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
WORK="${WORK:-outputs/${DATASET}}"
CONFIG="configs/${DATASET}.json"
GENERATOR_ARGS=()
if [[ -n "${GENERATOR:-}" ]]; then
    GENERATOR_ARGS=(--generator "${GENERATOR}")
fi
"${PYTHON_BIN}" -m ecra splits --config "${CONFIG}" --work "${WORK}" "$@"
"${PYTHON_BIN}" -m ecra prompts --config "${CONFIG}" --work "${WORK}" "$@"
"${PYTHON_BIN}" -m ecra generate --config "${CONFIG}" --work "${WORK}" --device "${DEVICE}" ${GENERATOR_ARGS[@]+"${GENERATOR_ARGS[@]}"} "$@"
"${PYTHON_BIN}" -m ecra calibrate --config "${CONFIG}" --work "${WORK}" "$@"
"${PYTHON_BIN}" -m ecra train --config "${CONFIG}" --work "${WORK}" --device "${DEVICE}" "$@"
"${PYTHON_BIN}" -m ecra select-thresholds --config "${CONFIG}" --work "${WORK}" "$@"
"${PYTHON_BIN}" -m ecra oof --config "${CONFIG}" --work "${WORK}" --device "${DEVICE}" ${GENERATOR_ARGS[@]+"${GENERATOR_ARGS[@]}"} "$@"
"${PYTHON_BIN}" -m ecra replay --config "${CONFIG}" --work "${WORK}" --bootstrap-draws 10000 "$@"
if [[ "${DATASET}" != m3ed ]]; then
    "${PYTHON_BIN}" -m ecra sweep --config "${CONFIG}" --work "${WORK}" --recompute-mode logit "$@"
fi
