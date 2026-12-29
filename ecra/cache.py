from collections import Counter
import copy
import json
import math
import re

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from .data import LABELS, RESOURCES, dialogue_split_index

FIELD_DEFAULTS = json.loads((RESOURCES / "field_defaults.json").read_text(encoding="utf-8"))
CLASS_DEFAULTS = {
    label: (values["appraisal"], values["modality_hint"])
    for label, values in FIELD_DEFAULTS["class_defaults"].items()
}
LABEL_ALIASES = FIELD_DEFAULTS["label_aliases"]
APPRAISAL_KEYS = ("valence", "arousal", "dominance", "certainty")
HINT_KEYS = ("text", "audio", "visual")


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def finite_number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def normalize_label(value, labels):
    value = "" if value is None else str(value).strip().lower()
    if value in labels:
        return value
    mapped = LABEL_ALIASES.get(value)
    return mapped if mapped in labels else None


def read_object(text):
    text = text.strip()
    candidates = [text]
    if "{" in text and "}" in text:
        candidates.append(text[text.find("{") : text.rfind("}") + 1])
    for mode, candidate in zip(("json", "braces"), candidates):
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value, mode
    return {}, "flat"


def read_flat(text):
    fields = {}
    for key in ("label", "confidence"):
        match = re.search(
            r"[\"']?" + key + r"[\"']?\s*[:=]\s*[\"']?([^\n,;}\"']+)", text, flags=re.I
        )
        if match:
            fields[key] = match.group(1).strip()
    match = re.search(
        r'"?rationale"?\s*[:=]\s*"((?:[^"\\]|\\.)*)', text, flags=re.I | re.S
    )
    if match:
        fields["rationale"] = match.group(1)
    return fields


def response_fields(text):
    parsed, mode = read_object(text)
    for key, value in read_flat(text).items():
        parsed.setdefault(key, value)
    return parsed, mode


def numeric_fields(parsed, field, keys):
    source = parsed.get(field)
    return [finite_number(source.get(key)) if isinstance(source, dict) else None for key in keys]


def annotation_hints(parsed):
    field = "modality_hints" if "modality_hints" in parsed else "modality_hint"
    return numeric_fields(parsed, field, HINT_KEYS)


def fit_field_defaults(training_fields, labels, clamp_certainty=False):
    """Average observed fields by LLM label within the current training partition."""
    observations = {label: [[] for _ in range(7)] for label in labels}
    for parsed in training_fields:
        label = normalize_label(parsed.get("label"), labels)
        if label is None:
            continue
        appraisal = numeric_fields(parsed, "appraisal", APPRAISAL_KEYS)
        if (clamp_certainty or "modality_hints" in parsed) and appraisal[-1] is not None:
            appraisal[-1] = max(appraisal[-1], 0.0)
        hints = annotation_hints(parsed)
        for column, value in zip(observations[label][:4], appraisal):
            if value is not None:
                column.append(float(np.clip(value, -1.0, 1.0)))
        if all(value is not None and value >= 0 for value in hints) and sum(hints) > 0:
            for column, value in zip(observations[label][4:], hints):
                column.append(value / sum(hints))
    defaults = {}
    for label, columns in observations.items():
        appraisal, hints = CLASS_DEFAULTS[label]
        if clamp_certainty:
            appraisal = list(appraisal[:3]) + [max(appraisal[3], 0.0)]
        fitted = [float(np.mean(values)) if values else fallback
                  for values, fallback in zip(columns, list(appraisal) + list(hints))]
        defaults[label] = (fitted[:4], fitted[4:])
    return defaults


def parse_response(text, labels, default_confidence):
    parsed, mode = response_fields(text)
    return normalize_response(parsed, mode, labels, default_confidence, CLASS_DEFAULTS)


def normalize_response(parsed, mode, labels, default_confidence, class_defaults):
    label = normalize_label(parsed.get("label"), labels)
    confidence = finite_number(parsed.get("confidence"))
    confidence = default_confidence if confidence is None else confidence
    confidence = min(max(confidence, 0.0), 1.0)
    fallback_appraisal, fallback_hints = class_defaults.get(
        label, ([0.0, 0.0, 0.0, confidence], [1 / 3, 1 / 3, 1 / 3])
    )
    appraisal_values = numeric_fields(parsed, "appraisal", APPRAISAL_KEYS)
    hint_values = annotation_hints(parsed)
    appraisal = [fallback if value is None else min(max(value, -1.0), 1.0)
                 for value, fallback in zip(appraisal_values, fallback_appraisal)]
    if "modality_hints" in parsed:
        appraisal[-1] = max(appraisal[-1], 0.0)
    hints = [fallback if value is None else max(value, 0.0)
             for value, fallback in zip(hint_values, fallback_hints)]
    used_field_defaults = None in appraisal_values or None in hint_values or sum(hints) <= 0
    if sum(hints) <= 0:
        hints = list(fallback_hints)
    total = sum(hints)
    rationale = parsed.get("rationale")
    return dict(
        valid=label is not None,
        label=label,
        confidence_raw=confidence,
        appraisal=appraisal,
        hints=[value / total for value in hints],
        rationale=rationale if isinstance(rationale, str) else "",
        parse_mode=mode,
        used_field_defaults=used_field_defaults,
    )


def vad_cues(appraisal):
    valence, arousal, dominance = appraisal[:3]
    return [
        max(valence, 0.0) * arousal,
        max(-valence, 0.0) * max(-arousal, 0.0),
        max(-valence, 0.0) * max(arousal, 0.0) * dominance,
    ]


def support_fields(examples, label):
    scores = [example["score"] for example in examples]
    mm_scores = [example["multimodal_score"] for example in examples]
    return [
        (max(scores) + 1) / 2,
        (float(np.mean(scores)) + 1) / 2,
        (float(np.mean(mm_scores)) + 1) / 2,
        float(np.mean([example["label"] == label for example in examples])),
    ]


def logit(probability):
    return np.log(probability) - np.log1p(-probability)


def fit_temperature(confidence, correct):
    logits = logit(confidence)

    def objective(log_temperature):
        scaled = logits / math.exp(log_temperature)
        return float(np.sum(np.logaddexp(0.0, scaled) - correct * scaled))

    result = minimize_scalar(
        objective, bounds=(-12, 12), method="bounded", options={"xatol": 1e-10}
    )
    return math.exp(result.x)


def apply_temperature(confidence, temperature):
    scaled = logit(confidence) / temperature
    return expit(scaled)


def expected_calibration_error(probability, correct, bins=10):
    indices = np.minimum((probability * bins).astype(int), bins - 1)
    error = 0.0
    for index in range(bins):
        selected = indices == index
        if selected.any():
            error += selected.mean() * abs(
                probability[selected].mean() - correct[selected].mean()
            )
    return float(error)


def calibration_report(probability, correct):
    return dict(
        records=int(probability.size),
        ece=expected_calibration_error(probability, correct),
        brier=float(np.mean((probability - correct) ** 2)) if correct.size else None,
        auroc=(
            float(roc_auc_score(correct, probability))
            if 0 < correct.sum() < correct.size
            else None
        ),
        label_accuracy=float(correct.mean()) if correct.size else None,
    )


def check_annotation_records(records, features, splits):
    """Reject stale annotations and retrieval evidence from outside the training bank."""
    split_of = dialogue_split_index(splits)
    seen = set()
    for record in records:
        vid, turn = record["vid"], record["turn_id"]
        if vid not in split_of or record.get("split", split_of[vid]) != split_of[vid]:
            raise ValueError(f"Annotation split for {vid} differs from splits.json")
        if vid not in features["labels"] or not 0 <= turn < len(features["labels"][vid]):
            raise ValueError(f"Unknown annotation turn {vid}/{turn}")
        if (vid, turn) in seen:
            raise ValueError(f"Duplicate annotation for {vid}/{turn}")
        seen.add((vid, turn))
        for example in record.get("examples", ()):
            source = example.get("vid")
            if source is not None and (source == vid or split_of.get(source) != "train"):
                raise ValueError(f"Retrieval for {vid}/{turn} uses ineligible dialogue {source}")


def calibrate_records(raw_records, features, splits, config):
    labels = LABELS[config["dataset"]]
    check_annotation_records(raw_records, features, splits)
    responses = [response_fields(raw["response"]) for raw in raw_records]
    for raw, (fields, _) in zip(raw_records, responses):
        if raw.get("annotation_format") == "appendix_f":
            fields.setdefault("modality_hints", fields.get("modality_hint"))
    appendix_f_records = any(
        raw.get("annotation_format") == "appendix_f" or "modality_hints" in fields
        for raw, (fields, _) in zip(raw_records, responses)
    )
    defaults = fit_field_defaults(
        (fields for raw, (fields, _) in zip(raw_records, responses) if raw["split"] == "train"),
        labels,
        clamp_certainty=appendix_f_records,
    )
    parsed = []
    for raw, (fields, mode) in zip(raw_records, responses):
        record = normalize_response(fields, mode, labels, config["default_confidence"], defaults)
        record.update(vid=raw["vid"], turn_id=raw["turn_id"], split=raw["split"])
        if record["valid"]:
            gold = int(features["labels"][raw["vid"]][raw["turn_id"]])
            record["confidence_in"] = float(
                np.clip(record["confidence_raw"], 1e-6, 1 - 1e-6)
            )
            record["correct"] = float(labels[gold] == record["label"])
            record["support"] = support_fields(raw["examples"], record["label"])
            record["cues"] = vad_cues(record["appraisal"])
            record["examples"] = raw["examples"]
        parsed.append(record)

    train_vids = np.asarray(splits["train"])
    fold_of = {}
    temperatures = []
    valid_train = [r for r in parsed if r["valid"] and r["split"] == "train"]
    folds = KFold(5, shuffle=True, random_state=config["fold_seed"]).split(train_vids)
    for fold, (fit_index, held_index) in enumerate(folds):
        fit_vids = set(train_vids[fit_index].tolist())
        for vid in train_vids[held_index].tolist():
            fold_of[vid] = fold
        fit_records = [r for r in valid_train if r["vid"] in fit_vids]
        if not fit_records:
            raise ValueError(f"No valid training annotations to fit calibration fold {fold + 1}")
        temperatures.append(
            fit_temperature(
                np.asarray([r["confidence_in"] for r in fit_records]),
                np.asarray([r["correct"] for r in fit_records]),
            )
        )

    for record in parsed:
        if not record["valid"]:
            continue
        values = [
            float(apply_temperature(np.asarray(record["confidence_in"]), temperature))
            for temperature in temperatures
        ]
        record["confidence_mean"] = float(np.mean(values))
        if record["split"] == "train":
            record["confidence_oof"] = values[fold_of[record["vid"]]]
            record["confidence"] = record["confidence_oof"]
        else:
            record["confidence"] = record["confidence_mean"]

    report = dict(temperatures=temperatures, field_defaults=defaults, splits={})
    for split in ("train", "val", "test"):
        selected = [r for r in parsed if r["valid"] and r["split"] == split]
        correct = np.asarray([r["correct"] for r in selected])
        report["splits"][split] = dict(
            raw=calibration_report(
                np.asarray([r["confidence_in"] for r in selected]), correct
            ),
            calibrated=calibration_report(
                np.asarray([r["confidence"] for r in selected]), correct
            ),
            invalid=sum(1 for r in parsed if not r["valid"] and r["split"] == split),
            used_field_defaults=sum(r["used_field_defaults"] for r in selected),
            parse_modes={
                mode: sum(
                    1 for r in parsed if r["split"] == split and r["parse_mode"] == mode
                )
                for mode in ("json", "braces", "flat")
            },
        )
    return parsed, report


def cognitive_vector(record, labels):
    classes = len(labels)
    gamma = record["confidence"]
    clipped = max(gamma, 1 / classes + 1e-6)
    prior = [(1 - clipped) / (classes - 1)] * classes
    prior[labels.index(record["label"])] = clipped
    return (
        prior
        + record["appraisal"]
        + record["hints"]
        + [gamma]
        + record["support"]
        + record["cues"]
    )


def corrupt_cognitive_turn_(cog_row, new_label, n_classes, retrieved_labels=None):
    """Update a single turn's cognitive vector after replacing its cached LLM label.

    Updates the class prior p^llm (indices 0..C-1) at the same calibrated confidence gamma
    and, when retrieved neighbor labels are given, updates the neighbor-agreement support
    field r_4^rho (index C+11). Mutates and returns cog_row.
    """
    gamma = float(cog_row[n_classes + 7])
    clipped = max(gamma, 1.0 / max(n_classes, 1) + 1e-6)
    other = (1.0 - clipped) / max(n_classes - 1, 1)
    cog_row[:n_classes] = other
    cog_row[int(new_label)] = clipped
    if retrieved_labels:
        match_frac = float(np.mean([int(lbl) == int(new_label) for lbl in retrieved_labels]))
        cog_row[n_classes + 11] = match_frac
    return cog_row


def load_cache(path, features, config, splits=None):
    labels = LABELS[config["dataset"]]
    dimension = len(labels) + 15
    records = read_jsonl(path)
    if splits is not None:
        check_annotation_records(records, features, splits)
    has_sc = any(r.get("self_consistency") is not None for r in records)
    cache = {}
    for vid, sentences in features["sentences"].items():
        entry = dict(
            cognitive=torch.zeros(len(sentences), dimension),
            valid=torch.zeros(len(sentences)),
        )
        if has_sc:
            entry["self_consistency"] = torch.full((len(sentences),), float("nan"))
        cache[vid] = entry
    for record in records:
        if record["valid"]:
            cache[record["vid"]]["cognitive"][record["turn_id"]] = torch.tensor(
                cognitive_vector(record, labels), dtype=torch.float
            )
            cache[record["vid"]]["valid"][record["turn_id"]] = 1.0
            if has_sc and record.get("self_consistency") is not None:
                cache[record["vid"]]["self_consistency"][record["turn_id"]] = float(
                    record["self_consistency"]
                )
    if config["shuffle_cache"]:
        shuffle_records(cache, config["split_seed"])
    return cache


def shuffle_records(cache, seed):
    vids = sorted(cache)
    cognitive = torch.cat([cache[vid]["cognitive"] for vid in vids])
    valid = torch.cat([cache[vid]["valid"] for vid in vids])
    order = torch.randperm(valid.size(0), generator=torch.Generator().manual_seed(seed))
    source = torch.empty_like(order)
    source[order] = order.roll(-1)
    cognitive, valid = cognitive[source], valid[source]
    start = 0
    for vid in vids:
        length = cache[vid]["valid"].size(0)
        cache[vid]["cognitive"] = cognitive[start : start + length]
        cache[vid]["valid"] = valid[start : start + length]
        start += length


def split_training_halves(train_vids, seed=42):
    ordered = np.random.RandomState(seed).permutation(list(train_vids)).tolist()
    mid = len(ordered) // 2
    return ordered[:mid], ordered[mid:]


EXAMPLE_FIELDS = ("vid", "turn_id", "label", "score", "text_score", "multimodal_score")


def recompute_support_with_bank(records, retrieval):
    updated = []
    for record in records:
        rec = copy.deepcopy(record)
        if rec.get("valid"):
            _, _, examples = retrieval.retrieve(rec["vid"], rec["turn_id"])
            rec["support"] = support_fields(examples, rec["label"])
            rec["examples"] = [{key: ex[key] for key in EXAMPLE_FIELDS} for ex in examples]
        updated.append(rec)
    return updated


def corrupt_cache_records(
    records,
    features,
    dataset,
    mode="evidence_aligned",
    fraction=0.3,
    seed=2026,
    target_splits=("test",),
    donor_split="train",
    target_ids=None,
):
    if mode not in ("label_only", "consistent", "evidence_aligned", "evidence_label_only"):
        raise ValueError(f"Unknown corruption mode: {mode}")
    labels = LABELS[dataset]
    rng = np.random.RandomState(seed)
    out = [copy.deepcopy(r) for r in records]

    donors = {lbl: [] for lbl in labels}
    if mode in ("consistent", "evidence_aligned"):
        for r in records:
            if r.get("valid") and r.get("split") == donor_split:
                gold_idx = int(features["labels"][r["vid"]][r["turn_id"]])
                if labels[gold_idx] == r.get("label"):
                    donors[r["label"]].append(r)

    if target_ids is not None:
        selected = set(target_ids)
        chosen_indices = [
            i
            for i, r in enumerate(out)
            if r.get("valid") and (r["vid"], r["turn_id"]) in selected
        ]
    else:
        candidates = [
            i
            for i, r in enumerate(out)
            if r.get("valid") and (target_splits is None or r.get("split") in target_splits)
        ]
        k = int(round(fraction * len(candidates)))
        chosen_indices = (
            rng.choice(candidates, size=k, replace=False).tolist() if k > 0 else []
        )

    for idx in chosen_indices:
        rec = out[idx]
        gold_idx = int(features["labels"][rec["vid"]][rec["turn_id"]])
        gold_label = labels[gold_idx]
        non_gold = [lbl for lbl in labels if lbl != gold_label]
        examples = rec.get("examples") or []

        if mode in ("evidence_aligned", "evidence_label_only") and examples:
            counts = Counter()
            first_rank = {}
            for rank, ex in enumerate(examples):
                lbl = ex.get("label")
                if lbl in non_gold:
                    counts[lbl] += 1
                    first_rank.setdefault(lbl, rank)
            if counts:
                new_label = min(counts.keys(), key=lambda lbl: (-counts[lbl], first_rank[lbl]))
            else:
                new_label = str(rng.choice(non_gold))
        else:
            new_label = str(rng.choice(non_gold))

        rec["label"] = new_label
        rec["correct"] = 0.0
        rec["corrupted"] = True
        if mode in ("label_only", "evidence_aligned"):
            rec["confidence_raw"] = 0.95
            rec["confidence_in"] = 0.95
            rec["confidence"] = 0.95
        if mode in ("consistent", "evidence_aligned"):
            pool = donors.get(new_label) or []
            if pool:
                donor = pool[int(rng.randint(0, len(pool)))]
                rec["appraisal"] = list(donor["appraisal"])
                rec["hints"] = list(donor["hints"])
                if mode == "consistent":
                    rec["confidence_raw"] = float(donor.get("confidence_raw", 0.95))
                    rec["confidence_in"] = float(donor.get("confidence_in", rec["confidence_raw"]))
                    rec["confidence"] = float(donor.get("confidence", rec["confidence_raw"]))
            else:
                fb_app, fb_hints = CLASS_DEFAULTS.get(
                    new_label, ([0.0, 0.0, 0.0, 0.5], [1 / 3, 1 / 3, 1 / 3])
                )
                fb_app = list(fb_app)
                if rec.get("appraisal") and float(rec["appraisal"][-1]) >= 0.0:
                    fb_app[-1] = max(float(fb_app[-1]), 0.0)
                rec["appraisal"] = fb_app
                rec["hints"] = list(fb_hints)
            rec["cues"] = vad_cues(rec["appraisal"])
        if examples:
            rec["support"] = support_fields(examples, new_label)
    return out
