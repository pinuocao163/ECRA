import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import LABELS, RESOURCES, speaker_name


def causal_context(features, vid, turn, window):
    return "\n".join(
        f"{speaker_name(features['speakers'][vid][i])}: {features['sentences'][vid][i]}"
        for i in range(max(0, turn - window), turn + 1)
    )


def utterance_statistics(sequence, turn):
    current = np.asarray(sequence[turn], dtype=np.float64)
    previous = (
        np.asarray(sequence[turn - 1], dtype=np.float64) if turn else np.zeros_like(current)
    )
    return [
        float(np.abs(current).mean()),
        float(current.std()),
        float(np.abs(current).max()),
        float(np.abs(current - previous).mean()),
    ]


def audio_visual_statistics(features, vid, turn):
    return utterance_statistics(features["audio"][vid], turn) + utterance_statistics(
        features["visual"][vid], turn
    )


def make_jieba_char_analyzer(word_segmenter=None):
    if word_segmenter is None:
        try:
            import jieba
        except ImportError as exc:
            raise ImportError(
                "jieba is required for M3ED Chinese TF-IDF retrieval; install it with `pip install jieba`."
            ) from exc
        word_segmenter = jieba.lcut

    def analyze(text):
        lowered = str(text).lower()
        tokens = [tok.strip() for tok in word_segmenter(lowered) if tok.strip()]
        chars = "".join(lowered.split())
        tokens.extend(chars[i : i + 1] for i in range(len(chars)))
        tokens.extend(chars[i : i + 2] for i in range(max(len(chars) - 1, 0)))
        return tokens

    return analyze


class DualCueRetrieval:
    def __init__(self, features, train_vids, config, word_segmenter=None):
        self.features = features
        self.window = config["context_window"]
        self.k = config["retrieval_k"]
        self.weight = config["text_weight"]
        labels = LABELS[config["dataset"]]
        self.bank = []
        corpus, statistics = [], []
        for vid in train_vids:
            for turn in range(len(features["sentences"][vid])):
                context = causal_context(features, vid, turn, self.window)
                stats = audio_visual_statistics(features, vid, turn)
                self.bank.append(
                    dict(
                        vid=vid,
                        turn_id=turn,
                        label=labels[int(features["labels"][vid][turn])],
                        context=context,
                        multimodal_stats=stats,
                    )
                )
                corpus.append(context)
                statistics.append(stats)
        self.bank_vids = np.asarray([record["vid"] for record in self.bank])
        tokenizer_mode = config.get("tokenizer")
        if tokenizer_mode is None and config["dataset"] == "M3ED":
            tokenizer_mode = "jieba_char"
        if tokenizer_mode == "jieba_char":
            self.vectorizer = TfidfVectorizer(
                analyzer=make_jieba_char_analyzer(word_segmenter), max_features=50000
            )
        else:
            self.vectorizer = TfidfVectorizer(
                lowercase=True, ngram_range=(1, 2), max_features=50000
            )
        self.text_matrix = self.vectorizer.fit_transform(corpus)
        statistics = np.asarray(statistics)
        self.mean = statistics.mean(axis=0)
        self.std = np.maximum(statistics.std(axis=0), 1e-6)
        self.mm_matrix = self.normalize(statistics)

    def normalize(self, statistics):
        standardized = (np.asarray(statistics) - self.mean) / self.std
        norm = np.linalg.norm(standardized, axis=-1, keepdims=True)
        return standardized / np.maximum(norm, 1e-6)

    def retrieve(self, vid, turn):
        query = causal_context(self.features, vid, turn, self.window)
        stats = audio_visual_statistics(self.features, vid, turn)
        text_scores = np.asarray(
            (self.text_matrix @ self.vectorizer.transform([query]).T).todense()
        ).ravel()
        mm_scores = self.mm_matrix @ self.normalize(stats)
        scores = self.weight * text_scores + (1 - self.weight) * mm_scores
        eligible = np.flatnonzero(self.bank_vids != vid)
        ranked = eligible[np.argsort(-scores[eligible], kind="stable")][: self.k]
        examples = [
            dict(
                self.bank[index],
                score=float(scores[index]),
                text_score=float(text_scores[index]),
                multimodal_score=float(mm_scores[index]),
            )
            for index in ranked
        ]
        return query, stats, examples


def read_template(name):
    return (RESOURCES / "prompts" / f"{name}.txt").read_text(encoding="utf-8").rstrip("\n")


def make_messages(query, stats, examples, dataset, pairs, prompt_variant="original"):
    labels = LABELS[dataset]
    example_template = read_template("example")
    if prompt_variant == "no_av":
        demonstrations = "\n\n".join(
            f"Example {index + 1} (gold label: {example['label']}):\n{example['context']}"
            for index, example in enumerate(examples)
        )
        prompt = read_template("user").format(
            labels=", ".join(labels),
            pairs=", ".join(f"{labels[a]}/{labels[b]}" for a, b in pairs),
            examples=demonstrations,
            statistics="omitted",
            context=query,
        )
        filtered = [
            line
            for line in prompt.splitlines()
            if not line.startswith("Audio-visual statistics order:")
            and not line.startswith("Current audio-visual statistics:")
        ]
        prompt = "\n".join(filtered)
    elif prompt_variant == "reordered":
        demonstrations = "\n\n".join(
            example_template.format(
                index=index + 1,
                label=example["label"],
                context=example["context"],
                statistics=example["multimodal_stats"],
            )
            for index, example in enumerate(examples)
        )
        pair_str = ", ".join(f"{labels[a]}/{labels[b]}" for a, b in pairs)
        prompt = (
            f"Retrieved labeled examples from training dialogues:\n{demonstrations}\n\n"
            "Audio-visual statistics order: audio mean absolute value, SD, maximum absolute value, "
            "mean absolute change; then the same four statistics for visual features. "
            "These are feature statistics, not direct emotion measurements.\n"
            f"Current audio-visual statistics: {stats}\n\n"
            f"Causal dialogue context ending at the target utterance:\n{query}\n\n"
            f"Choose exactly one emotion label from: {', '.join(labels)}.\n"
            "Return only one JSON object with keys label, confidence, rationale, appraisal, modality_hint.\n"
            "confidence is label-correctness confidence in [0,1]. appraisal contains valence, arousal, "
            "dominance, certainty in [-1,1]. certainty is signed affective certainty: negative means "
            "hesitation or uncertainty, zero means indeterminate, positive means increasing affective certainty. "
            "modality_hint contains nonnegative text, audio, visual weights summing to one.\n"
            f"Use VAD to separate confusing pairs such as {pair_str}.\n"
            "Use retrieved examples to calibrate label boundaries and modality reliability. Do not copy labels blindly.\n"
            "Predict the emotion of the last utterance only. Do not use markdown or extra text."
        )
    else:
        demonstrations = "\n\n".join(
            example_template.format(
                index=index + 1,
                label=example["label"],
                context=example["context"],
                statistics=example["multimodal_stats"],
            )
            for index, example in enumerate(examples)
        )
        prompt = read_template("user").format(
            labels=", ".join(labels),
            pairs=", ".join(f"{labels[a]}/{labels[b]}" for a, b in pairs),
            examples=demonstrations,
            statistics=stats,
            context=query,
        )
    return [
        dict(role="system", content=read_template("system")),
        dict(role="user", content=prompt),
    ]
