# When Reliable LLM Annotations Lead to Harmful Fusion in Multimodal Emotion Recognition

Official implementation for the paper **When Reliable LLM Annotations Lead to Harmful Fusion in Multimodal Emotion Recognition**.

## 1. Project Overview

Systems that fuse offline annotations from a large language model (LLM) into multimodal emotion recognition in conversations (MERC) commonly filter annotations by reliability on the premise that reliable annotations are safer to fuse, while other safeguards look for conflict between sources. This repository implements the **Evidence-Conditioned Reuse of Annotations (ECRA)** testbed and the full filter-replay, degradation-sweep, gate, router, calibration, permutation, and cluster-bootstrap suite used in the paper.

Across IEMOCAP, MELD, and held-out Mandarin M3ED, replaying the reliability filter on fixed checkpoints avoids 52–57% of fusion harms and blocks 59–63% of turns at risk. On agreements, admitted labels break almost twice as often as blocked ones (2.3–2.8% versus 1.1–1.3%). The share of **consensus breaking** (fusion overturning a correct label shared by the recognizer and the LLM) rises from 37–40% to 53–57% under filtering and reaches 62–69% in ECRA. Skipping fusion on agreements (`ECRA+Dis.`) requires no additional training, keeps 95–97% of fusion repairs, and raises weighted F1 by 0.35 to 0.47 points in the paper.

## 2. Method Overview

The codebase implements the accounting, formal diagnostics, and fusion testbed presented in Section 3 and Appendices A–G of the paper.

- **Reliability Selection and LLM Accuracy (Section 3.1, Eq. 1; Appendix A, Proposition 2, Eq. 8):** Evaluates the consensus-breaking share odds $(a / (1 - a)) \cdot (q_= / q_{\ne})$, the log-odds decomposition $\Delta\operatorname{logit}(\mathrm{Share}) = \Delta_{\mathrm{sel}} + \Delta_{\mathrm{rate}}$ with paired cluster-bootstrap CIs, and Eq. 1 share predictions across LLMs.
- **Break-Even Odds (Section 3.2, Eq. 2; Appendix A, Proposition 1, Eq. 7):** Pools counts across seeds to estimate $p$, $r$, $q$, and $p^* = r / (r + q)$, with 10,000-draw paired cluster-bootstrap 95% CIs. Table 9 reports the clean-data estimates. Figure 4 and Tables 10–11 cover the fixed-proposal and fixed-step degradation sweep (10 draws, seeds `2026–2035`) and the fusion-layer and ASR reruns. Figure 8 compares the forecast with direct validation selection by accuracy and by W-F1.
- **Breaking Condition and Consensus-Preserving Step (Section 3.3, Eq. 3; Appendix A, Proposition 3):** Audits logit-segment updates $z^{\mathrm{final}} = (1 - \eta) z^{\mathrm{base}} + \eta z^{\mathrm{rel}}$, measures proposal lead loss and within-label appraisal/hint permutations, and implements the margin-dependent step cap $\tilde\eta = \min(\eta, (1 - \varepsilon)\eta^*)$ on agreements.
- **Value of Agreement (Section 3.4; Appendix A, Proposition 4, Eq. 9):** Quantifies margin-quartile contrasts, joint class-and-margin standardized contrasts, and $\mathrm{VoA}$ relative to confidence-only policies.
- **Skipping Agreements and ECRA Testbed (Sections 3.5–3.6, Eqs. 4–6, Figure 2; Appendix F, Eqs. 11–12):**
  - Causal multimodal backbones: causal **SDT** (default), **Base**, and causal **PCGNet** (unidirectional GRUs + causal speaker-addressee persona refinement + causal multi-relational cross-task graph for MERC & emotion shift detection + shift-aware contrastive loss).
  - Dual-cue causal retrieval ($K = 5$, window $w = 3$, $\lambda = 0.7$, TF–IDF + standardized audio-visual statistics; Jieba word + character unigrams/bigrams on M3ED).
  - Offline LLM structured annotation generation, stochastic self-consistency sampling (`self-consistency`), and 5-fold dialogue-level temperature scaling for calibrated confidence $\gamma_i$.
  - Learned evidence support $\rho_i$, hard admission $A_i = M_i^{\mathrm{cache}} \mathbb{I}(\rho_i \ge \delta_\rho) \mathbb{I}(\gamma_i \ge \delta_\gamma)$ (Eq. 4), trust $\tau_i = \gamma_i (1 - \alpha + \alpha \rho_i)$ (Eq. 5), and trust-bounded residual update $h_i^{\mathrm{final}} = h_i^{\mathrm{base}} + A_i \tau_i \xi_i (h_i^{\mathrm{rel}} - h_i^{\mathrm{base}})$ (Eq. 6) with the step modulator in Eq. 11.
  - Inference-time disagreement-only skipping (`ECRA+Dis.`, Section 3.5) and agreement-aware training controls (`skip_agreements=true`, `consensus_preserving=true`, consistency loss `lambda_con`, Appendix E).
- **Matched Replays, Controls, and Audits (Section 4, Appendices B–G):** Reliability-filter replay across coverage levels (`100%/80%/60%/ECRA/20%`), alternative filters, fixed-checkpoint policy replays, OOF utility gates and two-label routers, disagreement and calibration diagnostics, fixed-layer degradation and a layer-rerun control, field permutations, disjoint-bank verification, causal audits, external prediction analysis, paired dialogue- or series-level inference, reliability-route / proposal-source / annotation-set controls, and lifted-filter step replays.

## 3. Requirements

- Python 3.10+
- CUDA-capable GPU (recommended for LLM cache generation and model training; CPU is sufficient for replays, statistical audits, and unit tests)

Install Python dependencies with:

```bash
pip install -r requirements.txt
```

Core dependencies listed in [requirements.txt](requirements.txt): `numpy`, `scipy`, `scikit-learn`, `torch`, `transformers`, `jieba`, and `psutil`.

## 4. Project Structure

```text
.
├── configs/
│   ├── iemocap.json
│   ├── meld.json
│   └── m3ed.json
├── docs/
│   └── ANNOTATION.md
├── ecra/
│   ├── __init__.py
│   ├── __main__.py
│   ├── benchmark.py
│   ├── cache.py
│   ├── cli.py
│   ├── consensus.py
│   ├── data.py
│   ├── engine.py
│   ├── generation.py
│   ├── layers.py
│   ├── losses.py
│   ├── model.py
│   └── retrieval.py
├── resources/
│   ├── annotation_schema.json
│   ├── cache_schema.json
│   ├── field_defaults.json
│   └── prompts/
│       ├── example.txt
│       ├── mkfm.txt
│       ├── system.txt
│       └── user.txt
├── scripts/
│   ├── filter_intervals.py
│   ├── run_ablations.sh
│   ├── run_heldout.sh
│   ├── run_main.sh
│   └── run_replay.sh
├── tests/
│   ├── __init__.py
│   └── test_ecra.py
├── LICENSE
├── README.md
└── requirements.txt
```

- `configs/`: Unified per-corpus hyperparameter configurations matching Appendix F.
- `docs/ANNOTATION.md`: Complete specification of retrieval, prompt templates, JSON parsing, defaults, and 5-fold temperature scaling.
- `ecra/benchmark.py`: Wall-clock timing and peak memory benchmarking per pipeline stage (`benchmark-cost`, Table 21).
- `ecra/data.py`: Dataset loading, dialogue-level split construction (including MELD partitions, M3ED JSON splits, and IEMOCAP leave-one-session-out), confusable pair ranking, and training-only visual PCA helper.
- `ecra/retrieval.py`: Causal dual-cue retrieval (English word n-gram TF–IDF and M3ED Jieba + character n-gram TF–IDF) and prompt rendering (`original`, `no_av`, `reordered`).
- `ecra/generation.py`: Greedy BF16 offline annotation generation and stochastic self-consistency sampling (`sample_self_consistency`) via Hugging Face `transformers`.
- `ecra/cache.py`: Response parsing, fallback defaults, 5-fold temperature calibration, cognitive vector construction, single-turn cognitive corruption (`corrupt_cognitive_turn_`), disjoint-half bank splitting & support recomputation, and cache corruption (`label_only`, `consistent`, `evidence_aligned`, `evidence_label_only`).
- `ecra/layers.py`, `ecra/model.py`, `ecra/losses.py`: Causal backbones (`sdt`, `base`, full causal `pcgnet` with persona-addressee refinement, causal cross-task relational graph, emotion-shift detection head, and shift-aware contrastive loss), ECRA and baseline fusion layers (`e2e_gate`, `e2e_eta_gate`, `trust_mlp`, `no_trust_scaling`, `fixed_cap`, `logit_fusion`), `fuse_from_encoded` for checkpoint-faithful degradation recomputation, consensus-preserving step, and supervised/auxiliary/consistency objectives.
- `ecra/engine.py`: Deterministic training, validation checkpoint selection, prediction/diagnostic logging, validation threshold selection, within-label appraisal/hint permutation audits, strict causal audit (`run_causal_audit`), and checkpoint-recomputed degradation sweeps (`evaluate_checkpoint_degradation_sweep`).
- `ecra/consensus.py`: Propositions 1–4 diagnostics, unified pooled multi-seed break-even stats (`pooled_break_even_stats`, `pooled_odds_and_lambda`, `validation_breakeven_ci`), reliability-filter replay, alternative filters, cross-variant & filter log-odds decomposition, Eq. 1 multi-LLM share predictions, matched policy replays, learned gates `(a, b, b+, c, full)`, $2 \times 2$ two-label routers, disagreement selection & oracle diagnostics, conditional calibration & raw-$\gamma$ Brier audits, degradation sweeps, external model evaluation & reliability-filter replay (`evaluate_external_predictions`, `external_filter_replay`, `fit_frozen_prefusion_reference_head`), CREMA-D unimodal break-rate audit, paired multi-seed cluster-bootstrap CIs (W-F1 & Macro-F1), stratified LOSO session bootstrap, Bonferroni/Holm corrections, and M3ED exact sign/sign-flip tests.
- `ecra/cli.py`: Unified command-line entry point (`python -m ecra <command>`).
- `scripts/`: End-to-end execution scripts for main runs (`run_main.sh`), ablations (`run_ablations.sh`), replays (`run_replay.sh`), IEMOCAP held-out sessions (`run_heldout.sh`), and standalone filter-replay intervals (`filter_intervals.py`).
- `tests/test_ecra.py`: Unit test suite verifying causal isolation, equations, parameter counts, calibration, filter replay, log-odds decomposition, joint degradation sweeps, replays, gates, routers, permutations, and configuration fidelity.

## 5. Data Preparation

Restricted datasets (IEMOCAP, MELD, M3ED), precomputed multimodal features, pretrained LLM weights, and dataset-derived annotation caches are not bundled in this repository. Users must obtain the datasets under their respective research licenses and regenerate caches locally using the provided scripts.

### Multimodal Feature Files

Place extracted multimodal feature files under `data/` (or override paths via `--set`):

- `data/iemocap_multimodal_features.pkl` (6 emotions; text 1,024-d RoBERTa-large, audio 1,582-d openSMILE, visual 342-d DenseNet-121)
- `data/meld_multimodal_features.pkl` and `data/meld_features_roberta.pkl` (7 emotions; text 1,024-d RoBERTa-large, audio 300-d openSMILE, visual 342-d DenseNet-121)
- `data/m3ed_multimodal_features.pkl` and `data/m3ed_splits.json` (7 emotions; text 1,024-d `chinese-roberta-wwm-ext-large`, audio 1,582-d openSMILE IS10, visual DenseNet-121). Use visual features before PCA for the full pipeline. ECRA fits the 342-dimensional PCA on training dialogues and refits it inside each OOF fold. Main-split training and evaluation also accept features already reduced with a PCA fitted on the training split.

Each feature pickle stores a 12-tuple. M3ED requires a 13th field with the dialogue-to-series dictionary for series-level resampling.
`(utterance_ids, speakers, labels, text, roberta2, roberta3, roberta4, audio, visual, sentences, development_vids, test_vids[, series_map])`.

JSON split files (e.g., `data/m3ed_splits.json` with M3ED's 685/126/179 train/val/test dialogues) follow:

```json
{
  "train": ["dlg_0001", "..."],
  "val": ["dlg_0686", "..."],
  "test": ["dlg_0812", "..."]
}
```

### Local LLM Weights

Place local Hugging Face model checkpoints under `models/` (default `models/Qwen2.5-7B-Instruct`; alternative generators `Qwen2.5-1.5B-Instruct`, `Llama-3.1-8B-Instruct`, `InternLM3-8B-Instruct`, `Qwen2.5-72B-Instruct` can be passed with `--generator`). Annotation schema, prompt templates, and parsing rules are detailed in [docs/ANNOTATION.md](docs/ANNOTATION.md) and [resources/cache_schema.json](resources/cache_schema.json).

## 6. Training

### Hyperparameters

All corpora share seeds `42–46`, default backbone `sdt`, hidden dimension `1024`, `8` attention heads, `1` encoder layer, dropout `0.5`, Adam (`weight_decay = 1e-5`, no gradient clipping), `delta_rho = 0.60`, `delta_gamma = 0.85`, `alpha_trust = 0.5`, `default_confidence = 0.5`, `T_sd = 0.125`, `lambda_uni = lambda_sd = 1.0`, `lambda_rel = 0.1`, `T_aff = m_aff = 0.2`, retrieval `K = 5`, window `w = 3`, text weight `0.7`, greedy BF16 generation batch size `16`, and token limits `4096 / 160`.

| Dataset | Config | Classes | Batch | LR | Epochs | `lambda_llm` | `lambda_aff` | `d_text / d_audio / d_visual` | Tokenizer | Bootstrap Cluster |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| IEMOCAP | `configs/iemocap.json` | 6 | 16 | `1e-4` | 100 | 0.5 | 0.2 | `1024 / 1582 / 342` | `word_ngram` | `vid` |
| MELD | `configs/meld.json` | 7 | 8 | `5e-6` | 50 | 0.1 | 0.3 | `1024 / 300 / 342` | `word_ngram` | `vid` |
| M3ED | `configs/m3ed.json` | 7 | 16 | `5e-5` | 60 | 0.2 | 0.2 | `1024 / 1582 / 342` | `jieba_char` | `series` |

### Step-by-Step Pipeline

```bash
python -m ecra splits    --config configs/iemocap.json --work outputs/iemocap
python -m ecra prompts   --config configs/iemocap.json --work outputs/iemocap
python -m ecra generate  --config configs/iemocap.json --work outputs/iemocap --device cuda:0
python -m ecra calibrate --config configs/iemocap.json --work outputs/iemocap
python -m ecra train     --config configs/iemocap.json --work outputs/iemocap --device cuda:0
```

Replace `iemocap` with `meld` or `m3ed` for the other corpora.

The default configs use the paper's selected thresholds (0.60, 0.85) and loss weights. To rerun selection in Appendix F on IEMOCAP or MELD, use the validation outputs of the default ECRA model. The aggregate score is the mean of the seed-level validation W-F1 scores.

```bash
python -m ecra train --config configs/iemocap.json --work outputs/iemocap --name selection --validation-only
python -m ecra select-thresholds --config configs/iemocap.json --work outputs/iemocap --name selection
python -m ecra tune-aux --config configs/iemocap.json --work outputs/iemocap --name selection
```

`tune-aux` compares all 16 combinations of the LLM and affective loss weights with the reliability loss fixed at 0.1. It selects each candidate's checkpoints and scores them on validation, then writes the selected weights and candidate scores to `selected_aux_weights.json`. Pass either selection JSON to `train` or `oof` with `--validation-selection PATH`. Repeat the option to apply both. M3ED reuses the English admission thresholds and tunes its loss weights on its own validation split.

Calibration estimates missing appraisal and hint defaults from the LLM's observed fields grouped by annotated class in the training dialogues. Run `calibrate` again from the original `raw_cache.jsonl` before retraining to apply this to an existing cache. Raw annotations and caches with split or retrieval identifiers inconsistent with the active partition are rejected.

### Variants and Overrides

Any configuration parameter can be overridden via `--set key=json_value`:

- **Backbones:** `--set 'backbone="sdt"'` (default), `--set 'backbone="base"'`, `--set 'backbone="pcgnet"'`; add `--base-only` for standalone backbone training without cache.
- **Frozen SDT (Table 15, Appendix E):** Train standalone SDT first (`--base-only --name ablations/sdt_standalone`), then train with `--set freeze_backbone=true --set 'backbone_checkpoint="outputs/iemocap/ablations/sdt_standalone"'`.
- **Agreement-Aware Training (Appendix E):**
  - Skip in training: `--set skip_agreements=true`
  - Consensus-preserving step in training: `--set consensus_preserving=true`
  - Consistency loss: `--set lambda_con=1.0` (sweep `0.1, 0.3, 1.0, 3.0` on validation W-F1)
- **Fusion and Safeguard Controls (Tables 1, 4, 6, 15):**
  - Unfiltered variant (`All turns` / `No safeguard`): `--set use_admission=false --set 'fusion_mode="no_trust_scaling"'`
  - Smaller steps only (`Smaller steps`): `--set use_admission=false`
  - Filter only (`Filter`): `--set 'fusion_mode="no_trust_scaling"'`
  - Alternative layers: `'fusion_mode="e2e_gate"'`, `'fusion_mode="e2e_eta_gate"'`, `'fusion_mode="trust_mlp"'`, `'fusion_mode="fixed_cap"'`, `'fusion_mode="logit_fusion"'`
  - Feature / loss ablations: `use_support=false`, `use_confidence=false`, `use_vad_hints=false`, `use_residual=false`, `shuffle_cache=true`, `lambda_rel=0`, `lambda_llm=0`, `lambda_aff=0`
- **IEMOCAP Leave-One-Session-Out (Figure 9a, Appendix E):** Pass `--set 'test_session="Ses01"'` (through `"Ses04"`) to `splits` in a dedicated `--work` directory.
- **Prompt Sensitivity (Table 15):** Pass `--prompt-variant no_av` or `--prompt-variant reordered` to `prompts`.
- **Disjoint Retrieval Bank Verification (Appendix E `Shared retrieval`):** Generate prompts using `--bank-half first` on `Base`, calibrate, run `python -m ecra recompute-support --config configs/iemocap.json --work outputs/iemocap_half --bank-half second` to verify support against the disjoint half, and train `Base` with `--set 'backbone="base"' --cache-file cache_support_second.jsonl`.

The Appendix F prompt uses four JSON fields, including plural `modality_hints`, and places certainty in [0, 1]. Regenerate the prompts, annotations, and calibrated cache in a fresh work directory before retraining with this prompt. See [the prompt specification](docs/ANNOTATION.md).

The paper's E2E Gate uses the reference vector, the projected cache, and the cache vector for both the proposal and the gate. Retrain older E2E Gate checkpoints to reproduce this configuration.

For the Direct LLM and logit fusion rows of Table 15, `run_ablations.sh` replays policies on the frozen standalone SDT reference. The replay uses the admitted set from the frozen-SDT run and selects the logit weight on validation W-F1. With existing frozen-SDT predictions, run `python -m ecra replay --config configs/iemocap.json --work outputs/iemocap --name ablations/frozen_sdt` and read `policy_means` in its `replay_aggregate.json`.

## 7. Evaluation

### Checkpoint Evaluation, Aggregation, and Threshold Selection

```bash
python -m ecra evaluate          --config configs/iemocap.json --work outputs/iemocap --checkpoint outputs/iemocap/runs/42/best.pt --split test --device cuda:0
python -m ecra summarize         --config configs/iemocap.json --work outputs/iemocap
python -m ecra select-thresholds --config configs/iemocap.json --work outputs/iemocap
```

Threshold selection uses W-F1 on validation predictions saved with the candidate fusion update for every valid annotation. Re-evaluate existing checkpoints on `--split val` to regenerate older validation files. M3ED evaluates the fixed `(0.60, 0.85)` thresholds carried over from the English corpora.

Add `--skip-agreements` to `evaluate` to run ECRA+Dis. from the same trained checkpoint. Outputs go under the checkpoint's `skip_agreements/` subdirectory by default.

### Reliability-Filter Replay and Coverage Sweep (Tables 1, 4–6, 8, and 24)

Replay ECRA's reliability thresholds, coverage sweep (`100%/80%/60%/ECRA/20%`), repair/net breakdown, and matched-coverage alternative filters on the unfiltered checkpoints (`ablations/all_records_xi`) with 10,000-draw paired multi-seed cluster-bootstrap CIs and the log-odds selection decomposition:

```bash
python -m ecra filter-replay --config configs/iemocap.json --work outputs/iemocap --name ablations/all_records_xi --bootstrap-draws 10000
python -m ecra filter-replay --config configs/meld.json    --work outputs/meld    --name ablations/all_records_xi --bootstrap-draws 10000
python -m ecra filter-replay --config configs/m3ed.json    --work outputs/m3ed    --name ablations/all_records_xi --bootstrap-draws 10000
```

Or invoke the standalone helper script directly:

```bash
python scripts/filter_intervals.py --run-dir outputs/iemocap/ablations/all_records_xi --include-alternative-filters
python scripts/filter_intervals.py --run-dir outputs/m3ed/ablations/all_records_xi --cluster-key series
```

Figure 7's coverage sweep targets coverage among turns at risk. Table 8 compares single-signal filters at the reliability filter's coverage and includes the mean checkpoint step and preset steps `0.25`, `0.50`, and `0.75`. `ecra_permuted_across` and `ecra_permuted_within` average 100 permutations per checkpoint. Both use quartiles of the reference margins over valid test turns and shuffle within each agreement-by-quartile group. Table 8 reports both `across` and `within` on English (and Table 1 reports `across` on all three corpora). `within` additionally preserves admission status within each group.

`filter_and_skip.policies` gives repairs, harms, and net correct predictions for the four replays in Figure 5, plus full-test coverage and W-F1 for Table 6. `contrasts` and `wf1_contrasts` report the paired effects of adding each safeguard when the other is already in place. Appendix B compares the veto oracle gain with the net gain from skipping agreements. `agreement_gap_bonferroni` gives the three-corpus adjusted interval for the admitted-minus-blocked agreement harm-rate gap. The alternative filter report includes paired changes from learned steps to the mean and permuted steps.

For Table 24, `harm_rate_gap_decomposition` in `filter_replay.json` gives `mix_pp`, `agreement_risk_pp`, `disagreement_risk_pp`, and `overall_gap_pp` from Eq. 13. It pools valid turns with a correct reference across seeds, then takes arithmetic midpoints of the admitted and blocked agreement fractions and group harm rates. The three terms sum to the observed gap before rounding. `agreement_share_of_risk_increase_pct` gives the agreement term's share when both risk contributions are nonnegative and their sum is positive. Undefined terms are `null`. Figure 1(b)'s expected gap is exposed directly as `expected_q_diff` (`expected_q_admitted - expected_q_blocked`), which uses group harm rates pooled over all fused turns. Table 5 and Figure 5's equal-coverage random-filter baseline and repair/harm enrichment ratios appear under `per_run.random_expected` (and `filter_and_skip.random_filter_expected`).

For the Appendix E combined agreement harm-rate gap, point `compare-filter-gaps` to the unfiltered predictions from all three corpora. It replays the same thresholds, pools counts across seeds, and bootstraps dialogues on IEMOCAP and MELD and series on M3ED. `combined_filter_gap.json` reports the combined gap with fixed inverse-bootstrap-variance weights and a percentile interval from independent corpus draws. Draws with an undefined agreement rate are excluded.

```bash
python -m ecra compare-filter-gaps --config configs/iemocap.json --work outputs \
  --corpus-run IEMOCAP=outputs/iemocap/ablations/all_records_xi \
  --corpus-run MELD=outputs/meld/ablations/all_records_xi \
  --corpus-run M3ED=outputs/m3ed/ablations/all_records_xi
```

After `run_main.sh` and `run_ablations.sh`, run `summarize-safeguards` with the same config and work directory. `safeguard_summary.json` gives the retrained safeguard rows in Table 4 and the Appendix B comparison on common turns under `matched_retraining`. This comparison joins test predictions by seed, dialogue, and turn. It applies the reliability filter to `all_records_xi` and compares with ECRA only on turns that both admit and whose reference is correct in both runs. Rates pool counts across seeds, and intervals use the same dialogue or series draw for both models. The other retrained English runs are `all_records_tau_xi` for smaller steps and `no_trust_scaling` for the filter alone. M3ED uses `all_records_xi` and ECRA and requires series IDs.

```bash
python -m ecra summarize-safeguards --config configs/iemocap.json --work outputs/iemocap
```

### Out-of-Fold Predictions, Matched Replays, and Diagnostics (Tables 2–3, 9, 12–14, and 17 and Figure 6)

Generate five-fold dialogue-level OOF predictions for learned gates `(a, b, b+, c, full)` and $2 \times 2$ two-label routers. For each fold, the command builds retrieval from the fold's training dialogues, regenerates annotations, calibrates confidence, and trains the recognizer for each seed. It stores fold caches under `runs/oof_folds/` and held-out predictions under `runs/<seed>/`. Pass the same local `--generator` used for the main run. Regenerate OOF files produced with the earlier shared-cache procedure.

```bash
python -m ecra oof    --config configs/iemocap.json --work outputs/iemocap --device cuda:0
python -m ecra replay --config configs/iemocap.json --work outputs/iemocap --bootstrap-draws 10000
```

`replay_summary.json` stores per-seed breakdowns (consensus breaking, Propositions 1–4 diagnostics, margin quartiles and $\mathrm{VoA}$, validation forecasts, matched policy replays, learned gates, two-label routers at the fixed `0.50` threshold plus optional validation-tuned diagnostics, disagreement selection & oracle diagnostics, matched-rate adoption, and conditional calibration / Brier audits on admitted turns). `replay_aggregate.json` stores unified pooled multi-seed break-even stats (`pooled_test_odds_and_lambda`, `pooled_val_agreements`, `validation_breakeven_ci`, `validation_check_error` using the pooled validation harm-to-repair ratio and the independent-turn 5%-error sample size `required_admitted_agreements_5pct`), pooled midpoint, Proposition 3, disagreement-selection, and calibration summaries (`midpoint_decomposition`, `breaking_condition_pooled`, `disagreement_selection_pooled`, `conditional_calibration_mean`, `policy_means` including unrounded five-seed mean learned-gate gain capture shares and two-label router retention ratios, `skip_high_margins_undone`), paired cluster-bootstrap 95% CIs for the policy and Appendix D contrasts (`skip_minus_ecra`, `skip_minus_full_gate`, `skip_minus_gamma_threshold`, W-F1, Macro-F1, and Bonferroni-adjusted intervals), and (on M3ED) exact two-sided sign-flip and sign tests across the 11 series.

Gate and router results require the matching seed's OOF predictions. Use separate work directories for changes to the prompt, session split, or generator. Annotation generation resumes when the prompt fingerprint, generator path, and token limits match.

The `margin_quartiles` entry in `replay_aggregate.json` contains Figure 6 and Table 12 estimates (`total_count_per_run`, `share_of_admitted_pct`, group counts, net corrections, rates per 100 turns, and paired 95% intervals). Quartile boundaries come from validation admitted-turn margins for each seed.

`agreement_skipping_by_emotion` gives the Table 17 per-gold-emotion repairs surrendered, harms avoided, harms leading to the configured confusable partner, and full-test class F1 changes with paired 95% cluster-bootstrap CIs (`delta_f1_ci95`), plus improved/significant emotion counts under `all_emotions`. The aggregate row uses the paired macro-F1 interval. `partner_flip_chance` gives the observed share of partner flips and the chance shares under uniform or test-class-frequency-weighted flips over the other labels. It reports the comparison over all avoided harms and over harms on emotions with a defined partner.

`fusion_output_outcomes` gives the Appendix B repair and harm counts when fusion adopts the LLM label or outputs neither label. `third_label_fallback_minus_skip` gives the paired Table 13 comparison for returning the reference on remaining third-label outputs.

### Joint Degradation Sweep, Field Permutation, Cache Corruption, Causal Audit, Self-Consistency, and External Systems

```bash
# Table 10 fixed-layer sweep with p from degraded validation and r and q from clean validation
python -m ecra sweep --config configs/iemocap.json --work outputs/iemocap

# Tables 10–11 layer rerun and channel controls
python -m ecra sweep --config configs/iemocap.json --work outputs/iemocap --corruption-rates 0 0 0 0 0 --output outputs/iemocap/runs/sweep_rec_only.json
python -m ecra sweep --config configs/iemocap.json --work outputs/iemocap --noise-scales 0 0 0 0 0 --output outputs/iemocap/runs/sweep_cache_only.json
python -m ecra sweep --config configs/iemocap.json --work outputs/iemocap --corruption-target non_cached --output outputs/iemocap/runs/sweep_no_gold.json
python -m ecra sweep --config configs/iemocap.json --work outputs/iemocap --recompute-mode checkpoint --device cuda:0
python -m ecra sweep --config configs/iemocap.json --work outputs/iemocap --corruption-target non_cached --recompute-mode checkpoint --device cuda:0 --output outputs/iemocap/runs/sweep_no_gold_layer_rerun.json

# Table 8 stochastic self-consistency sampling for alternative filter replay
python -m ecra self-consistency --config configs/iemocap.json --work outputs/iemocap --sc-samples 5 --sc-temperature 0.7 --device cuda:0

# Appendix E & F: within-label appraisal/hint permutation, cache corruption, strict causal audit, external systems
python -m ecra permute-fields   --config configs/iemocap.json --work outputs/iemocap --permutations 10 --device cuda:0
python -m ecra causal-audit     --config configs/iemocap.json --work outputs/iemocap --split test --device cuda:0
python -m ecra eval-external    --config configs/iemocap.json --work outputs/mkfm --name runs --filter-score-key confidence --filter-coverage 0.40 --bootstrap-draws 10000
```

For Figure 8, both `crossover_sweep.json` (fixed proposals) and `crossover_layer_rerun.json` (layer rerun) report `forecast`, `direct_acc`, and `direct_wf1` under `validation_policy_risk` for each degradation level, plus `max_validation_policy_risk` in `summary`. Each draw samples validation dialogues with all seeds together. The forecast combines pooled clean validation repair and harm rates with validation agreement accuracy at that level. Direct selection evaluates both policies using the corresponding validation metric. Ties retain ordinary ECRA. `wrong_choice_pct` and `expected_loss_pp` use test accuracy. `expected_loss_wf1_pp` uses test W-F1.

For the Tables 10–11 layer rerun, `--recompute-mode checkpoint` samples corruptions from clean admitted turns and recomputes the cache prior, neighbor support, hard admission, proposal, and step on both validation and test. Combine it with `--corruption-target non_cached` for the Table 11 `No gold, layer rerun` row. The forecast uses validation agreement accuracy after re-filtering and repair and harm rates from clean validation.

For the Appendix C cross-corpus check, `compare-break-even` reads the clean validation and test predictions for each corpus and evaluates each source validation threshold on each target test agreement set. It writes `cross_corpus_break_even.json`. Each sweep level also reports the Eq. 10 first-order W-F1 contributions of repairs, harms, and wrong-to-wrong changes from skipping agreements.

```bash
python -m ecra compare-break-even --config configs/iemocap.json --work outputs \
  --corpus-run IEMOCAP=outputs/iemocap/runs \
  --corpus-run MELD=outputs/meld/runs \
  --corpus-run M3ED=outputs/m3ed/runs
```

Cache-label degradation uses the neighbor labels from `cache.jsonl`, `--cache-file`, or `retrieved_labels` in exported predictions. If all retrieved labels equal the excluded class, the replacement is sampled uniformly from the remaining classes using the perturbation seed.

Run the two joint sweeps and the four control sweeps on IEMOCAP and MELD, then merge their reports.

```bash
python -m ecra summarize-degradation --config configs/iemocap.json --work outputs \
  --corpus-run IEMOCAP=outputs/iemocap/runs --corpus-run MELD=outputs/meld/runs \
  --include-degradation-controls
```

`degradation_summary.json` reports the forecast and observed effects for the 16 joint degradation conditions in Table 10. The `controls` entry contains the four additional Table 11 sweeps, and `no_gold_layer_rerun_forecast` counts sign matches across the eight degraded levels for that control. Each sweep reports L2–L5 accuracy forecast mean absolute error under `degraded_validation_forecast.mae_pp`. `p_cross_pct` interpolates the test agreement accuracy at zero observed W-F1 gain for Figure 4 and Tables 10–11. `p_cross_acc_pct` gives the corresponding zero of the observed accuracy gain. The summary recalculates both from the level results, including for previously exported sweeps.

For the ASR rows in Tables 10–11, supply a feature pickle with Whisper-small test transcripts and the RoBERTa-large features extracted from those transcripts. Use the same dialogue and utterance IDs as the clean pickle. The rerun replaces test text, regenerates its annotations with the clean training bank and calibration, and runs the clean fusion checkpoints on those inputs. The report gives corpus-level WER with case and punctuation normalized, the forecast using ASR reference accuracy, and the observed improvement from skipping.

```bash
python -m ecra asr-replay --config configs/iemocap.json --work outputs/iemocap --asr-features data/iemocap_whisper_small_features.pkl --device cuda:0
```

For the ASR and MKFM+ACS rows, pass the reports from `asr-replay` and `eval-external` to `summarize-degradation` using one `--asr-report CORPUS=PATH` and `--mkfm-report CORPUS=PATH` per corpus. The default reports are `runs/asr/asr_replay.json` for the ASR run and `runs/external_consensus_summary.json` for the external run. The merged `deployment` entry gives the same forecast, accuracy, W-F1 and interval fields as the sweep levels. The 16-condition sign count covers L2–L5 of the two joint sweeps on the two corpora.

For Table 7 and Figure 3, train Base + ECRA for each local generator in its own work directory with the same config and seeds. Pass the five directories containing the seed runs to `compare-llms`. It joins predictions by seed, dialogue and turn ID. The shared subset contains only turns admitted with a correct reference for every LLM. The summary reports counts per run and estimates rates from pooled counts across seeds. `agreement_harm_rate_minus_baseline_pp` gives paired confidence intervals on all admitted agreements and on turns where every LLM confirms the correct reference.

```bash
python -m ecra compare-llms --config configs/iemocap.json --work outputs/iemocap \
  --llm-run Qwen2.5-1.5B=outputs/iemocap_qwen15/runs \
  --llm-run Llama-3.1-8B=outputs/iemocap_llama/runs \
  --llm-run InternLM3-8B=outputs/iemocap_intern/runs \
  --llm-run Qwen2.5-7B=outputs/iemocap_qwen7/runs \
  --llm-run Qwen2.5-72B=outputs/iemocap_qwen72/runs
```

For the Table 15 corruption control, generate a cache with 30% of valid test labels replaced, then rerun each trained checkpoint on that cache. The commands below save predictions in a dedicated run directory. The corrupted records keep confidence, appraisals, and hints and update label-dependent support.

```bash
python -m ecra corrupt --config configs/iemocap.json --work outputs/iemocap
for seed in 42 43 44 45 46; do
    python -m ecra evaluate --config configs/iemocap.json --work outputs/iemocap --checkpoint "outputs/iemocap/runs/${seed}/best.pt" --cache-file cache_corr_evidence_label_only_30_2026.jsonl --name ablations/corrupt30 --split test --device cuda:0
done
python -m ecra replay --config configs/iemocap.json --work outputs/iemocap --name ablations/corrupt30
```

For `eval-external` (Tables 8, 10, and 15–16), place per-seed `test_predictions.jsonl` files under `<work>/<name>/<seed>/`. Each line contains `vid`, `label`, `reference_prediction`, `prediction`, and `llm_label`. Optional fields include `valid`, `series`, and a score such as `confidence` for reliability-filter replay. Provide matching `val_predictions.jsonl` to compute the Table 10 accuracy forecast from validation rates. The report also includes the observed accuracy change and paired W-F1 interval. All multi-seed break-even ceilings use pooled counts.

To elicit the Appendix F labels for MKFM+ACS, export the existing predictions with `context`, `utterance`, and `acs_text` in each JSONL row. Run the command for each prediction file, writing its annotated output to the validation or test file expected by `eval-external` (pass `--append-label-to-acs` to also generate `acs_text_with_label` for the Appendix E `Label in the text` control).

```bash
python -m ecra elicit-mkfm-labels --config configs/iemocap.json --work outputs/mkfm \
  --mkfm-input mkfm_test_export.jsonl --output outputs/mkfm/runs/42/test_predictions.jsonl
```

### Reliability Routes, Calibration, Cost, and Annotation Controls (Appendix G)

For Table 19, replay the five `ablations/all_records_xi` checkpoints per corpus with their matching calibrated cache. Each route is either supplied with the original reliability signals or held constant. The proposal uses the means of confidence and each of the four support features on valid training annotations. The step uses the checkpoint's mean learned step on valid test annotations. All four conditions replay the reliability filter using the original confidence and support. `reliability_routes.json` gives the admitted-minus-blocked agreement harm-rate gap with its paired dialogue-bootstrap 95% CI, the consensus-breaking share on admitted turns, and the mean full-test W-F1.

```bash
python -m ecra replay-reliability-routes --config configs/iemocap.json --work outputs/iemocap
python -m ecra replay-reliability-routes --config configs/meld.json --work outputs/meld
```

For Table 20, run `replay` on the standard SDT + ECRA runs of each corpus. The `calibration_by_group` entry of `replay_aggregate.json` pools valid test annotations across seeds and reports accuracy, mean calibrated confidence, ten-bin ECE, and Brier score. The six rows split by admission and then by agreement with the reference label.

For Table 21, use the IEMOCAP split, Qwen2.5-7B-Instruct prompts and cache, and an SDT + ECRA checkpoint. The paper uses a single NVIDIA A100 80GB GPU.

```bash
python -m ecra benchmark-cost --config configs/iemocap.json --work outputs/iemocap \
  --checkpoint outputs/iemocap/runs/42/best.pt \
  --generator models/Qwen2.5-7B-Instruct --device cuda:0
```

`cost_by_stage.json` reports seconds per 1,000 test turns for retrieval, offline annotation, recognizer, fusion on all admitted turns, and fusion on admitted disagreements. It measures retrieval queries with a fitted index, generates one annotation per test turn, and uses the same encoded features for both fusion measurements. The timings exclude index construction, model loading, and input staging for the recognizer. Peak memory uses sampled process RSS for retrieval and PyTorch peak allocated memory for GPU stages, in decimal GB.

For Table 22, replay the standard SDT + ECRA checkpoints on the original cache. The label-only proposal uses training means of the appraisal, hints, and derived cues. The modalities-only proposal masks the cache state, zeros its input to the source gate, and omits the annotation-dependent source biases. Each proposal uses the original admitted turns and steps. `runs/proposal_sources.json` reports pooled repair and harm rates and the paired dialogue-bootstrap W-F1 gain from skipping agreements.

```bash
python -m ecra replay-proposal-sources --config configs/iemocap.json --work outputs/iemocap
python -m ecra replay-proposal-sources --config configs/meld.json --work outputs/meld
```

For Table 23, use the same Qwen2.5-7B-Instruct prompts and training bank as the greedy run. Sample five responses per turn with temperature `0.7` and top-p `0.95` across train, validation, and test, then calibrate each set separately. The default generation seed is `2026` and can be set with `--sample-seed`. Replay recomputes admission and uses the same unfiltered SDT and standard SDT + ECRA weights for all six caches.

```bash
python -m ecra sample-annotation-sets --config configs/iemocap.json --work outputs/iemocap --device cuda:0
python -m ecra replay-annotation-sets --config configs/iemocap.json --work outputs/iemocap --device cuda:0
```

Repeat these two commands with `configs/meld.json` and `outputs/meld`. `annotation_sets/annotation_stability.json` includes each sampled set and the mean and lowest point estimates across the five sets. `same_label_pct` compares labels on test turns valid in both the sampled and greedy caches. `share_rise_pp` compares the admitted and all-valid consensus-breaking shares on `ablations/all_records_xi`. `skip_gain_wf1` compares disagreement-only and ordinary fusion on `runs`. Both effects include paired dialogue-bootstrap 95% intervals for each set.

For Table 25, replay both the unfiltered checkpoints (`ablations/all_records_xi`) and the standard SDT + ECRA checkpoints (`runs`) with ECRA's filter lifted at inference so blocked valid turns read the cache in their proposal and take the learned step $\tau_i \xi_i$. Holding turns and proposals fixed, `step_replay.json` reports separate agreement harm rates $q_=$ on admitted and blocked turns alongside admitted-turn repairs $B$, harms $H$, and full-test W-F1 for `Learned`, `Constant (mean)`, and `Permuted across` (100 permutations per checkpoint).

```bash
python -m ecra replay-step-table --config configs/iemocap.json --work outputs/iemocap --device cuda:0
python -m ecra replay-step-table --config configs/meld.json --work outputs/meld --device cuda:0
```

## 8. Reproducing Results

### End-to-End Scripts

```bash
DATASET=iemocap DEVICE=cuda:0 bash scripts/run_main.sh
DATASET=meld    DEVICE=cuda:0 bash scripts/run_main.sh
DATASET=m3ed    DEVICE=cuda:0 bash scripts/run_main.sh

DATASET=iemocap DEVICE=cuda:0 bash scripts/run_ablations.sh
DATASET=meld    DEVICE=cuda:0 bash scripts/run_ablations.sh
# On M3ED, Table 1 and Appendix E also use ablations/all_records_xi, sdt_standalone, and frozen_sdt:
DATASET=m3ed    DEVICE=cuda:0 bash scripts/run_ablations.sh

DATASET=iemocap bash scripts/run_replay.sh
DATASET=meld    bash scripts/run_replay.sh
DATASET=m3ed    bash scripts/run_replay.sh
```

### Paper Table and Figure Mapping

| Paper Artifact | Primary Command / Script |
|---|---|
| Tables 1, 4–6 and 8, Figures 1, 5 and 7 (filter replay, retrained safeguards, repair and harm rates, veto oracle, and step permutations) | `scripts/run_ablations.sh`, `self-consistency`, `filter-replay --name ablations/all_records_xi`, `replay`, `summarize-safeguards`, `compare-filter-gaps`, and `eval-external` (MKFM+ACS confidence filter) |
| Table 7, Figure 3 (multi-LLM sweep and per-run counts on Base + ECRA) | `run_main.sh` with `--set 'backbone="base"'` and `GENERATOR=<model_path>`, followed by `compare-llms` |
| Tables 2–3, 9, 12–14 and 17, Figure 6 (break-even, matched policies, quartiles, gates, routers, and per-emotion CIs) | `bash scripts/run_main.sh` (`replay_summary.json`, `replay_aggregate.json`) |
| Tables 10–11, Figures 4 and 8 (degradation, validation risk, and reruns) | `sweep`, `sweep --recompute-mode checkpoint`, `summarize-degradation`, `compare-break-even`, `asr-replay`, and `eval-external` for MKFM |
| Tables 15–16 (layers, backbones, caches, prompts, external systems, and margin skipping) | `bash scripts/run_ablations.sh`, `corrupt`, `prompts --prompt-variant ...`, and `eval-external` |
| Appendix E & F (`Where the proposal breaks a label`, `Shared retrieval`, `Causal baselines`) | `python -m ecra permute-fields`, `prompts --bank-half first` + `recompute-support --bank-half second`, `python -m ecra causal-audit` |
| Figure 9(a) and Appendix E (IEMOCAP held-out sessions) | `bash scripts/run_heldout.sh` writes `heldout_sessions.json` with the stratified bootstrap and both matched-coverage policies |
| Figure 9(b), Appendix E (per-series M3ED results, Macro-F1 and Bonferroni CIs) | `DATASET=m3ed bash scripts/run_main.sh` writes `replay_aggregate.json` with series ordered by size, W-F1 changes, and changed predictions per run |
| Table 18 (causal baselines, Holm correction, and Base + ECRA) | `run_ablations.sh` trains the included backbones and `ablations/base_ecra`. Run `compare-baselines` with the exported predictions for the causal baselines. |
| Tables 19–21 (reliability routes, calibration, and cost) | `replay-reliability-routes`, `replay`, and `benchmark-cost` |
| Tables 22–23 (proposal sources and stability across annotation sets) | `replay-proposal-sources`, `sample-annotation-sets`, and `replay-annotation-sets` |
| Table 24 (harm-rate gap decomposition, Eq. 13) | `filter-replay --name ablations/all_records_xi` for each corpus |
| Table 25 (step replays with separate admitted/blocked $q_=$ on unfiltered SDT and lifted SDT + ECRA) | `replay-step-table` (`step_replay.json`) |

The held-out IEMOCAP script creates a separate work directory per session, rebuilds the splits and annotations, and trains ECRA and a standalone SDT for each seed. For Figure 9(a), it replays skipping agreements and skipping the largest reference margins on the same checkpoints at equal coverage for Sessions 1–4. The standalone SDT comparison uses all five sessions. With existing predictions in `<work>/SesXX/{runs,base_runs}/<seed>/test_predictions.jsonl`, run `python -m ecra summarize-heldout --config configs/iemocap.json --work <work>` directly.

For Table 18, each baseline directory must contain `<seed>/test_predictions.jsonl` with `vid`, `turn_id`, `label`, and `prediction` for the same test turns as Base + ECRA. Pass one `--baseline-run NAME=DIRECTORY` per model. The command reports dialogue-bootstrap W-F1 intervals and two-sided permutation p-values using one prediction swap per dialogue shared across seeds. Holm–Bonferroni adjusts the permutation p-values over the supplied family. Pass all nine baseline runs for the paper's family. The command defaults to 10,000 bootstrap draws and 10,000 permutations.

```bash
python -m ecra compare-baselines --config configs/iemocap.json --work outputs/iemocap \
  --baseline-run SDT=outputs/iemocap/ablations/sdt_standalone \
  --baseline-run PCGNet=outputs/iemocap/ablations/pcgnet_standalone
```

### Unit Tests

Verify all model equations, causal masking, calibration, filter replay, log-odds decomposition, joint degradation sweeps, replays, gates, routers, field permutations, and configuration checks without external datasets:

```bash
python -m unittest discover -s tests -v
```

## Acknowledgements

This codebase builds on standard multimodal Transformer and MERC conventions from **Self-Distillation Transformer (SDT)** (Ma et al., IEEE TMM 2023) and **OpenNMT-py**, and evaluates against **PCGNet** (Tu et al., SIGIR 2024) and **MKFM+ACS** (Tu et al., Findings of EMNLP 2023). Our experiments use the **IEMOCAP**, **MELD**, and **M3ED** corpora, pretrained language and feature models including **Qwen2.5**, **Llama-3.1**, **InternLM3**, **RoBERTa**, **openSMILE**, and **DenseNet-121**, and open-source libraries including **PyTorch**, **Hugging Face Transformers**, **scikit-learn**, **SciPy**, **NumPy**, and **Jieba**.
