# Structured Annotation Cache

This document specifies the construction of the cached LLM annotations described in Appendix F of the paper: the labeled examples, the complete prompts, the generation settings, the output fields and their ranges, the JSON schema, the parsing and default rules, and the confidence calibration. The prompt templates, the JSON schema, and the field defaults are stored in [`resources/`](../resources) and are read directly by the code.

## Labeled Examples

Every utterance is represented by its causal context window, which contains the utterance and the three preceding utterances of the same dialogue, one line per utterance in the form `<speaker>: <utterance>`. Speakers are written as `M` or `F` for IEMOCAP and as `Speaker<k>` for MELD and M3ED, where `k` is the index of the speaker in the speaker identifier.

Each utterance is also described by eight audio-visual statistics. For the audio features and then for the visual features, the statistics are the mean absolute value, the population standard deviation, the maximum absolute value, and the mean absolute change from the preceding utterance. The first utterance of a dialogue is compared with a zero vector.

The evidence bank contains every utterance of the training dialogues together with its causal context, gold label, and statistics. Validation and test labels never enter the bank. For a target utterance:

1. **Text similarity** is the cosine between TF–IDF vectors of the causal contexts. The vectorizer uses lowercased unigrams and bigrams (or Jieba-segmented words plus character unigrams and bigrams on Mandarin M3ED) with at most 50,000 features and is fit on the training contexts.
2. **Audio-visual similarity** is the cosine between statistics standardized with the training means and population standard deviations (floored at 1e-6) and then L2-normalized (norm floored at 1e-6).
3. **Combined similarity** is `s = 0.7 · s_text + 0.3 · s_mm`.
4. Bank utterances from the target's own dialogue are excluded, and the five utterances with the highest combined similarity are retrieved. Ties keep the bank order, which follows the training dialogue order and then the utterance index.

Each retrieved example contributes its causal context, its gold label, and its audio-visual statistics to the prompt. With `s̃ = (s + 1) / 2`, the four evidence-support fields used to compute `ρ_i` in Section 3.7 and Appendix F are the rescaled top combined similarity, the rescaled mean combined similarity of the five examples, the rescaled mean audio-visual similarity of the five examples, and the fraction of retrieved labels equal to the annotated label.

## Prompts

Each request consists of a system message and a user message and is rendered with the generator's chat template followed by the generation prompt.

System message ([`resources/prompts/system.txt`](../resources/prompts/system.txt)):

```text
You are an expert at multimodal emotion recognition. Reason over causal dialogue context, retrieved evidence, VAD appraisal, and modality reliability.
```

User message template ([`resources/prompts/user.txt`](../resources/prompts/user.txt)):

```text
Choose exactly one emotion label from: {labels}.
Return only one JSON object with keys label, confidence, rationale, appraisal, modality_hint.
confidence is label-correctness confidence in [0,1]. appraisal contains valence, arousal, dominance, certainty in [-1,1]. certainty is signed affective certainty: negative means hesitation or uncertainty, zero means indeterminate, positive means increasing affective certainty. modality_hint contains nonnegative text, audio, visual weights summing to one.
Use VAD to separate confusing pairs such as {pairs}.
Use retrieved examples to calibrate label boundaries and modality reliability. Do not copy labels blindly.
Retrieved labeled examples from training dialogues:
{examples}

Audio-visual statistics order: audio mean absolute value, SD, maximum absolute value, mean absolute change; then the same four statistics for visual features. These are feature statistics, not direct emotion measurements.
Current audio-visual statistics: {statistics}

Causal dialogue context ending at the target utterance:
{context}
Predict the emotion of the last utterance only. Do not use markdown or extra text.
```

Example template ([`resources/prompts/example.txt`](../resources/prompts/example.txt)):

```text
Example {index} (gold label: {label}):
{context}
Audio-visual statistics: {statistics}
```

| Placeholder | Value |
|---|---|
| `{labels}` | Label inventory of the dataset in label-index order, separated by `, ` |
| `{pairs}` | Confusable label pairs written as `a/b` and separated by `, ` (IEMOCAP: `happy/excited, angry/frustrated, neutral/sad`; MELD / M3ED: `fear/surprise, anger/disgust, neutral/sadness`) |
| `{examples}` | The five retrieved examples rendered with the example template, numbered from 1 and separated by a blank line |
| `{statistics}` | The eight audio-visual statistics of the target utterance, written as a list |
| `{context}` | The causal context window of the target utterance |

| Index | IEMOCAP | MELD / M3ED |
|---:|---|---|
| 0 | happy | neutral |
| 1 | sad | surprise |
| 2 | neutral | fear |
| 3 | angry | sadness |
| 4 | excited | joy |
| 5 | frustrated | disgust |
| 6 | – | anger |

On Mandarin M3ED, retrieval uses TF–IDF over Jieba-segmented words combined with character unigrams and bigrams (up to 50,000 entries), visual features are DenseNet-121 outputs averaged over faces sampled at 1 fps and reduced to 342 dimensions via training-only PCA, and audio features are openSMILE IS10 (1,582 dimensions). Prompt sensitivity checks support `--prompt-variant no_av` (omits audio-visual statistics) and `--prompt-variant reordered` (moves instructions after retrieved examples).

## Generation

Annotations are generated by Qwen2.5-7B-Instruct in bfloat16 with greedy decoding (`temperature=0`, `do_sample=false`) and batches of 16 requests. Inputs are left-padded and truncated from the left to at most 4,096 tokens, so the target utterance is retained, and at most 160 tokens are generated. Remaining decoding settings follow the generation configuration distributed with the model.

## Output Fields

The response is restricted to the fields below. The formal schema is [`resources/annotation_schema.json`](../resources/annotation_schema.json).

| Field | Content | Range |
|---|---|---|
| `label` | One label from the dataset inventory | inventory |
| `confidence` | Confidence that the label is correct | [0, 1] |
| `rationale` | Free-text justification, kept for inspection and never used as model input | string |
| `appraisal.valence`, `appraisal.arousal`, `appraisal.dominance` | Valence, arousal, and dominance | [−1, 1] |
| `appraisal.certainty` | Signed affective certainty: negative for hesitation, zero for indeterminacy, positive for growing certainty | [−1, 1] |
| `modality_hint.text`, `modality_hint.audio`, `modality_hint.visual` | Estimated contributions of the three modalities | nonnegative, summing to one |

## Parsing and Defaults

1. The response is parsed as one complete JSON object. If that fails, the substring from the first `{` to the last `}` is parsed as a JSON object. Finally, `label`, `confidence`, and `rationale` are recovered as flat `key: value` fields, which also fill any of these keys missing from a parsed object.
2. The label is lowercased and stripped. It is valid if it belongs to the dataset inventory or maps into it through the aliases below. An invalid label or a missing record gives `M^cache = 0` and a zero cognitive vector.
3. A missing, non-numeric, or nonfinite confidence defaults to 0.5. Confidence is clipped to [0, 1], and the calibration input is further clipped to [1e-6, 1 − 1e-6].
4. Each appraisal component is clipped to [−1, 1]. A missing, non-numeric, or nonfinite component takes the default of the annotated label.
5. Each modality hint is made nonnegative. A missing, non-numeric, or nonfinite hint takes the default of the annotated label. If all hints are zero, the class defaults are used. Hints are then normalized to sum to one.
6. A label without class defaults uses the generic fallback: appraisal `[0, 0, 0, confidence]` and uniform hints.
7. A missing or non-string rationale is left empty.

Label aliases ([`resources/field_defaults.json`](../resources/field_defaults.json)) are applied only when the target label belongs to the dataset inventory:

| Response label | Mapped label |
|---|---|
| sadness | sad |
| sad | sadness |
| anger | angry |
| angry | anger |
| joyful | joy |
| frustration | frustrated |

During calibration, missing fields use the mean of observed values for the LLM's annotated class on the current training partition. Appraisals are clipped before averaging, and complete nonnegative hint vectors are normalized before averaging. Each OOF run fits these statistics on its own training dialogues. The calibration report records the fitted defaults and how many valid rows used them. When no training observations exist for a class or field, the parser uses the values below from [`resources/field_defaults.json`](../resources/field_defaults.json).

| Label | Valence | Arousal | Dominance | Certainty | Text hint | Audio hint | Visual hint |
|---|---:|---:|---:|---:|---:|---:|---:|
| happy | 0.78 | 0.52 | 0.45 | 0.62 | 0.42 | 0.28 | 0.30 |
| joy | 0.78 | 0.52 | 0.45 | 0.62 | 0.42 | 0.28 | 0.30 |
| excited | 0.72 | 0.84 | 0.58 | 0.68 | 0.35 | 0.38 | 0.27 |
| sad | −0.72 | −0.48 | −0.52 | −0.58 | 0.44 | 0.34 | 0.22 |
| sadness | −0.72 | −0.48 | −0.52 | −0.58 | 0.44 | 0.34 | 0.22 |
| neutral | 0.02 | −0.18 | 0.05 | 0.15 | 0.58 | 0.22 | 0.20 |
| angry | −0.76 | 0.78 | 0.64 | −0.70 | 0.32 | 0.44 | 0.24 |
| anger | −0.76 | 0.78 | 0.64 | −0.70 | 0.32 | 0.44 | 0.24 |
| frustrated | −0.62 | 0.46 | −0.12 | −0.45 | 0.40 | 0.38 | 0.22 |
| fear | −0.68 | 0.68 | −0.62 | −0.55 | 0.46 | 0.32 | 0.22 |
| surprise | 0.12 | 0.74 | −0.08 | 0.35 | 0.38 | 0.32 | 0.30 |
| disgust | −0.74 | 0.32 | 0.25 | −0.52 | 0.48 | 0.26 | 0.26 |

From the parsed appraisal `[v, α, d, ζ]`, the signed VAD cues are `g_pos = max(v, 0)·α`, `g_low = max(−v, 0)·max(−α, 0)`, and `g_ctrl = max(−v, 0)·max(α, 0)·d`.

## Confidence Calibration

Calibration uses training labels only.

1. The training dialogues, in the order stored in `splits.json`, are divided into five folds with `KFold(n_splits=5, shuffle=True, random_state=42)`.
2. For each fold `f`, a temperature `T_f` is fit on the valid records of the other four folds by minimizing the binary cross-entropy between the label-correctness indicator and `σ(logit(c_in) / T_f)`. The search runs over `log T_f ∈ [−12, 12]` with bounded scalar minimization and tolerance 1e-10.
3. A training record receives the calibrated probability from the temperature of its own held-out fold. A validation or test record receives the mean of the five calibrated probabilities.
4. The calibrated value is the confidence γ used by the class prior, admission (Eq. 4), trust (Eq. 5), and loss weights (Eq. 11). It is fixed before discriminative training.

`calibration.json` reports the five temperatures and, for each partition, the expected calibration error with ten equal-width bins (a probability of one falls into the last bin), the Brier score, the AUROC of confidence for label correctness, the cached-label accuracy, the number of invalid records, and the number of responses parsed in each mode. Raw values use the clipped calibration input, and calibrated values use γ. Validation and test labels are used only for these measurements.

## Cognitive Vector

Each valid record is stored as a `C + 15` dimensional vector: the class prior `p^llm` (peak `max(γ, 1/C + 1e-6)` at the annotated label and the remaining mass shared equally), the four appraisal values, the three modality hints, the calibrated confidence γ, the four evidence-support fields, and the three VAD cues `[g_pos, g_low, g_ctrl]`.
