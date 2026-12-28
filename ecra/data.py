import json
import pickle
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

RESOURCES = Path(__file__).resolve().parents[1] / "resources"

LABELS = {
    "IEMOCAP": ["happy", "sad", "neutral", "angry", "excited", "frustrated"],
    "MELD": ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"],
    "M3ED": ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"],
}

FIELDS = [
    "utterance_ids",
    "speakers",
    "labels",
    "text",
    "roberta2",
    "roberta3",
    "roberta4",
    "audio",
    "visual",
    "sentences",
]


def load_config(path, overrides=None):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    config.update(overrides or {})
    return config


def load_features(path):
    with open(path, "rb") as handle:
        raw = pickle.load(handle, encoding="latin1")
    features = {
        name: {str(key): value for key, value in raw[index].items()}
        for index, name in enumerate(FIELDS)
    }
    features["development"] = sorted(map(str, raw[10]))
    features["test"] = sorted(map(str, raw[11]))
    if len(raw) > 12 and isinstance(raw[12], dict):
        features["series"] = {str(key): str(value) for key, value in raw[12].items()}
    return features


def replace_test_transcripts(features, asr, test_vids):
    """Replace only test text and report corpus-level word error rate."""
    adjusted = dict(features, sentences=dict(features["sentences"]), text=dict(features["text"]))
    errors, reference_words = 0, 0
    for vid in test_vids:
        if vid not in asr["utterance_ids"] or list(asr["utterance_ids"][vid]) != list(features["utterance_ids"][vid]):
            raise ValueError(f"ASR utterance IDs differ for dialogue {vid}")
        hypotheses = asr["sentences"][vid]
        reference = features["sentences"][vid]
        if len(hypotheses) != len(reference) or np.shape(asr["text"][vid]) != np.shape(features["text"][vid]):
            raise ValueError(f"ASR text must preserve the turn count and feature width for {vid}")
        for ref, hyp in zip(reference, hypotheses):
            target = re.findall(r"\w+(?:'\w+)*", ref.casefold().replace("’", "'"))
            words = re.findall(r"\w+(?:'\w+)*", hyp.casefold().replace("’", "'"))
            costs = list(range(len(words) + 1))
            for i, token in enumerate(target, start=1):
                next_costs = [i]
                for j, word in enumerate(words, start=1):
                    next_costs.append(min(costs[j] + 1, next_costs[j - 1] + 1, costs[j - 1] + (token != word)))
                costs = next_costs
            errors += costs[-1]
            reference_words += len(target)
        adjusted["sentences"][vid] = hypotheses
        adjusted["text"][vid] = asr["text"][vid]
    return adjusted, dict(
        word_errors=errors,
        reference_words=reference_words,
        wer_pct=100 * errors / reference_words if reference_words else None,
    )


def class_vad_prototypes(dataset):
    defaults = json.loads((RESOURCES / "field_defaults.json").read_text(encoding="utf-8"))[
        "class_defaults"
    ]
    return np.asarray(
        [defaults[label]["appraisal"][:3] for label in LABELS[dataset]],
        dtype=np.float32,
    )


def compute_confusable_pairs(labels, predictions, dataset, top_k=3):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    prototypes = class_vad_prototypes(dataset).astype(np.float64)
    num_classes = len(LABELS[dataset])
    confusion = np.zeros((num_classes, num_classes), dtype=np.float64)
    for y_true, y_pred in zip(labels.tolist(), predictions.tolist()):
        if 0 <= y_true < num_classes and 0 <= y_pred < num_classes:
            confusion[y_true, y_pred] += 1.0
    counts = confusion.sum(axis=1)
    scored = []
    for a in range(num_classes):
        for b in range(a + 1, num_classes):
            denom = counts[a] + counts[b]
            conf_rate = (confusion[a, b] + confusion[b, a]) / denom if denom > 0 else 0.0
            vad_sim = float(np.exp(-np.linalg.norm(prototypes[a] - prototypes[b])))
            scored.append((conf_rate + vad_sim, [a, b]))
    scored.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))
    return [pair for _, pair in scored[:top_k]]


def fit_transform_visual_pca(features, train_vids, n_components=342, seed=42):
    from sklearn.decomposition import PCA

    train_frames = np.concatenate(
        [np.asarray(features["visual"][vid], dtype=np.float64) for vid in train_vids],
        axis=0,
    )
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(train_frames)
    transformed = dict(features)
    transformed["visual"] = {
        vid: pca.transform(np.asarray(arr, dtype=np.float64)).astype(np.float32)
        for vid, arr in features["visual"].items()
    }
    return transformed, pca


def prepare_m3ed_visual(features, train_vids, config, require_raw=False):
    if config["dataset"] != "M3ED":
        return features
    if set(features["labels"]) - (features.get("series") or {}).keys():
        raise ValueError("M3ED feature files must provide the dialogue-to-series mapping for bootstrap")
    width = np.asarray(features["visual"][train_vids[0]]).shape[-1]
    if width == config["visual_dim"]:
        if require_raw:
            raise ValueError("M3ED OOF requires visual features before PCA to refit on each training fold")
        return features
    prepared, _ = fit_transform_visual_pca(
        features, train_vids, config["visual_dim"], seed=config["split_seed"]
    )
    return prepared


def dialogue_split_index(splits):
    """Map each dialogue to its unique split."""
    index = {}
    for split, vids in splits.items():
        for vid in vids:
            if vid in index:
                raise ValueError(f"Dialogue {vid} appears more than once in the splits")
            index[vid] = split
    return index


def make_splits(features, config):
    partitions = config.get("partitions")
    test_session = config.get("test_session")
    if test_session:
        if config.get("dataset", "IEMOCAP") != "IEMOCAP":
            raise ValueError("Held-out sessions are an IEMOCAP protocol")
        all_vids = sorted(dialogue_split_index(
            {"development": features["development"], "test": features["test"]}
        ))
        test_vids = sorted(vid for vid in all_vids if str(vid).startswith(str(test_session)))
        dev_vids = sorted(vid for vid in all_vids if vid not in set(test_vids))
        shuffled = (
            np.random.RandomState(config["split_seed"]).permutation(dev_vids).tolist()
        )
        held_out = int(0.1 * len(shuffled))
        splits = dict(train=shuffled[held_out:], val=shuffled[:held_out], test=test_vids)
        if not splits["test"]:
            raise ValueError(f"no dialogues matched test_session={test_session}")
        return splits
    if partitions:
        part_path = Path(partitions)
        if part_path.suffix.lower() == ".json":
            raw = json.loads(part_path.read_text(encoding="utf-8"))
            splits = dict(
                train=list(map(str, raw["train"])),
                val=list(map(str, raw["val"])),
                test=list(map(str, raw["test"])),
            )
        else:
            with open(part_path, "rb") as handle:
                raw = pickle.load(handle, encoding="latin1")
            splits = dict(
                train=list(map(str, raw[8])),
                val=list(map(str, raw[10])),
                test=list(map(str, raw[9])),
            )
    else:
        shuffled = (
            np.random.RandomState(config["split_seed"])
            .permutation(features["development"])
            .tolist()
        )
        held_out = int(0.1 * len(shuffled))
        splits = dict(
            train=shuffled[held_out:], val=shuffled[:held_out], test=features["test"]
        )
    dialogue_split_index(splits)
    if set(splits["train"]) | set(splits["val"]) != set(features["development"]):
        raise ValueError("training and validation do not cover the development set")
    if set(splits["test"]) != set(features["test"]):
        raise ValueError("test partition differs from the feature file")
    return splits


def speaker_index(value, num_speakers=None):
    if isinstance(value, str):
        if value == "M":
            return 0
        if value == "F":
            return 1
        if num_speakers is not None:
            return num_speakers
        return 1
    if isinstance(value, (int, np.integer)):
        idx = int(value)
        if num_speakers is not None and not (0 <= idx < num_speakers):
            return num_speakers
        return idx
    arr = np.asarray(value)
    if arr.sum() <= 0:
        return num_speakers if num_speakers is not None else 0
    idx = int(np.argmax(arr))
    if num_speakers is not None and idx >= num_speakers:
        return num_speakers
    return idx


def speaker_name(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return f"Speaker{int(value)}"
    arr = np.asarray(value)
    return "SpeakerUnknown" if arr.sum() <= 0 else f"Speaker{int(np.argmax(arr))}"


class DialogueDataset(Dataset):
    def __init__(self, features, vids, cache=None, num_speakers=None):
        self.items = []
        series_map = features.get("series") or {}
        for vid in vids:
            item = dict(
                vid=vid,
                series=series_map.get(vid, vid),
                text=torch.as_tensor(np.asarray(features["text"][vid]), dtype=torch.float),
                audio=torch.as_tensor(np.asarray(features["audio"][vid]), dtype=torch.float),
                visual=torch.as_tensor(np.asarray(features["visual"][vid]), dtype=torch.float),
                speaker=torch.tensor(
                    [speaker_index(value, num_speakers) for value in features["speakers"][vid]],
                    dtype=torch.long,
                ),
                label=torch.tensor(
                    [int(value) for value in features["labels"][vid]], dtype=torch.long
                ),
            )
            if cache is not None:
                item.update(cognitive=cache[vid]["cognitive"], valid=cache[vid]["valid"])
                if "self_consistency" in cache[vid]:
                    item["self_consistency"] = cache[vid]["self_consistency"]
            self.items.append(item)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def make_collate(padding_speaker):
    def collate(items):
        batch = dict(
            vid=[item["vid"] for item in items],
            series=[item.get("series", item["vid"]) for item in items],
            mask=pad_sequence(
                [torch.ones_like(item["label"], dtype=torch.bool) for item in items],
                batch_first=True,
            ),
            speaker=pad_sequence(
                [item["speaker"] for item in items],
                batch_first=True,
                padding_value=padding_speaker,
            ),
        )
        for name in ("text", "audio", "visual", "label", "cognitive", "valid"):
            if name in items[0]:
                batch[name] = pad_sequence(
                    [item[name] for item in items], batch_first=True
                )
        if "self_consistency" in items[0]:
            batch["self_consistency"] = pad_sequence(
                [item["self_consistency"] for item in items],
                batch_first=True,
                padding_value=float("nan"),
            )
        return batch

    return collate


def make_loader(features, vids, config, cache=None, seed=None):
    return DataLoader(
        DialogueDataset(features, vids, cache, num_speakers=config["speakers"]),
        batch_size=config["batch_size"],
        shuffle=seed is not None,
        generator=None if seed is None else torch.Generator().manual_seed(seed),
        collate_fn=make_collate(config["speakers"]),
    )
