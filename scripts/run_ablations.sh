#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
DATASET="${DATASET:?Set DATASET to iemocap, meld, or m3ed}"
DEVICE="${DEVICE:-cuda:0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
WORK="${WORK:-outputs/${DATASET}}"
CONFIG="configs/${DATASET}.json"
run() {
    local name="$1"
    shift
    "${PYTHON_BIN}" -m ecra train --config "${CONFIG}" --work "${WORK}" --device "${DEVICE}" --name "ablations/${name}" "$@"
}
replay_ablation() {
    local name="$1"
    "${PYTHON_BIN}" -m ecra replay --config "${CONFIG}" --work "${WORK}" --name "ablations/${name}" --bootstrap-draws 10000
}
run sdt_standalone --base-only
run frozen_sdt --set freeze_backbone=true --set "backbone_checkpoint=\"${WORK}/ablations/sdt_standalone\""
# Table 15 (and M3ED Appendix E) replays Direct LLM, logit fusion, and skipping on frozen standalone SDT.
replay_ablation frozen_sdt
run all_records_xi --set use_admission=false --set 'fusion_mode="no_trust_scaling"'
if [[ "${DATASET}" == m3ed ]]; then
    exit 0
fi
run base_no_cache --base-only --set 'backbone="base"'
run base_ecra --set 'backbone="base"'
run base_shuffled_cache --set 'backbone="base"' --set shuffle_cache=true
run base_without_support --set 'backbone="base"' --set use_support=false
run base_without_confidence --set 'backbone="base"' --set use_confidence=false
run pcgnet_standalone --base-only --set 'backbone="pcgnet"'
run pcgnet_ecra --set 'backbone="pcgnet"'
run frozen_sdt_e2e_gate --set freeze_backbone=true --set 'fusion_mode="e2e_gate"' --set "backbone_checkpoint=\"${WORK}/ablations/sdt_standalone\""
run ecra_dis --set skip_agreements=true
run consensus_preserving --set consensus_preserving=true
for weight in 0.1 0.3 1.0 3.0; do
    run "consistency_loss_${weight}" --set "lambda_con=${weight}"
done
run e2e_gate --set 'fusion_mode="e2e_gate"'
run e2e_gate_dis --set 'fusion_mode="e2e_gate"' --set skip_agreements=true
run e2e_eta_gate --set 'fusion_mode="e2e_eta_gate"'
run trust_mlp --set 'fusion_mode="trust_mlp"'
run trust_mlp_dis --set 'fusion_mode="trust_mlp"' --set skip_agreements=true
run no_trust_scaling --set 'fusion_mode="no_trust_scaling"'
run all_records_tau_xi --set use_admission=false
run no_aux_losses --set lambda_rel=0 --set lambda_llm=0 --set lambda_aff=0
run minimal_ecra --set use_vad_hints=false --set lambda_rel=0 --set lambda_llm=0 --set lambda_aff=0
run shuffled_cache --set shuffle_cache=true
run without_support --set use_support=false
run without_confidence --set use_confidence=false
run without_residual --set use_residual=false
run fixed_cap --set 'fusion_mode="fixed_cap"'
run logit_fusion --set 'fusion_mode="logit_fusion"'
# Replays for within-checkpoint skipping gains, B/H, shares, margin controls, and CIs (Tables 15-16).
for name in e2e_gate trust_mlp pcgnet_ecra base_ecra all_records_xi all_records_tau_xi no_trust_scaling; do
    replay_ablation "${name}"
done
