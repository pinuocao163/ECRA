#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
DATASET="${DATASET:?Set DATASET to iemocap, meld, or m3ed}"
PYTHON_BIN="${PYTHON_BIN:-python}"
WORK="${WORK:-outputs/${DATASET}}"
CONFIG="configs/${DATASET}.json"
RUN_NAME="${RUN_NAME:-runs}"
"${PYTHON_BIN}" -m ecra replay --config "${CONFIG}" --work "${WORK}" --name "${RUN_NAME}" --bootstrap-draws 10000
if [[ -d "${WORK}/ablations/all_records_xi" ]]; then
    "${PYTHON_BIN}" -m ecra filter-replay --config "${CONFIG}" --work "${WORK}" --name ablations/all_records_xi --bootstrap-draws 10000
    if [[ "${DATASET}" == m3ed || ( -d "${WORK}/ablations/all_records_tau_xi" && -d "${WORK}/ablations/no_trust_scaling" ) ]]; then
        "${PYTHON_BIN}" -m ecra summarize-safeguards --config "${CONFIG}" --work "${WORK}" --name "${RUN_NAME}" --bootstrap-draws 10000
    fi
fi
