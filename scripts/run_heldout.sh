#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
WORK="${WORK:-outputs/iemocap_heldout}"
DEVICE="${DEVICE:-cuda:0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="configs/iemocap.json"
GENERATOR_ARGS=()
if [[ -n "${GENERATOR:-}" ]]; then
    GENERATOR_ARGS=(--generator "${GENERATOR}")
fi

for session in Ses01 Ses02 Ses03 Ses04 Ses05; do
    COMMON=(--config "${CONFIG}" "$@" --work "${WORK}/$session"
            --set "test_session=\"$session\"")
    "${PYTHON_BIN}" -m ecra splits "${COMMON[@]}"
    "${PYTHON_BIN}" -m ecra prompts "${COMMON[@]}"
    "${PYTHON_BIN}" -m ecra generate "${COMMON[@]}" --device "${DEVICE}" ${GENERATOR_ARGS[@]+"${GENERATOR_ARGS[@]}"}
    "${PYTHON_BIN}" -m ecra calibrate "${COMMON[@]}"
    "${PYTHON_BIN}" -m ecra train "${COMMON[@]}" --device "${DEVICE}"
    "${PYTHON_BIN}" -m ecra train "${COMMON[@]}" --device "${DEVICE}" --base-only
done

"${PYTHON_BIN}" -m ecra summarize-heldout --config "${CONFIG}" --work "${WORK}" "$@"
