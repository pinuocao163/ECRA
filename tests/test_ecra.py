import json
import math
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ecra.cache import (
    apply_temperature,
    calibrate_records,
    cognitive_vector,
    fit_temperature,
    parse_response,
    support_fields,
    vad_cues,
)
from ecra.data import LABELS, load_config, make_collate
from ecra.engine import confusable_matrix, fit
from ecra.losses import (
    affective_geometry_loss,
    normalize_positive,
    prior_alignment_loss,
    source_target,
    source_weight_loss,
    supervised_loss,
    total_loss,
)
from ecra.model import ECRA, MODALITIES
from ecra.retrieval import DualCueRetrieval, make_messages

ROOT = Path(__file__).resolve().parents[1]
LABEL_NAMES = LABELS["IEMOCAP"]


def small_config():
    config = load_config(ROOT / "configs" / "iemocap.json")
    config.update(
        text_dim=8,
        audio_dim=6,
        visual_dim=4,
        hidden_dim=16,
        ff_dim=16,
        heads=2,
        dropout=0.5,
        epochs=2,
        batch_size=2,
        lr=1e-3,
    )
    return config


def synthetic_batch(config, lengths=(5, 3), admitted=True, seed=0):
    generator = torch.Generator().manual_seed(seed)
    items = []
    classes = len(LABELS[config["dataset"]])
    for index, length in enumerate(lengths):
        confidence = torch.full((length,), 0.95 if admitted else 0.1)
        hints = normalize_positive(torch.rand(length, 3, generator=generator))
        appraisal = 2 * torch.rand(length, 4, generator=generator) - 1
        support = (0.7 + 0.3 * torch.rand(length, 4, generator=generator)) if admitted else torch.full((length, 4), 0.1)
        labels = torch.randint(classes, (length,), generator=generator)
        prior = torch.full((length, classes), 0.0)
        for turn, label in enumerate(labels.tolist()):
            prior[turn] = (1 - confidence[turn]) / (classes - 1)
            prior[turn, label] = confidence[turn]
        cues = torch.tensor(
            [vad_cues(values) for values in appraisal.tolist()], dtype=torch.float
        )
        items.append(
            dict(
                vid=str(index),
                text=torch.rand(length, config["text_dim"], generator=generator),
                audio=torch.rand(length, config["audio_dim"], generator=generator),
                visual=torch.rand(length, config["visual_dim"], generator=generator),
                speaker=torch.randint(config["speakers"], (length,), generator=generator),
                label=labels,
                cognitive=torch.cat(
                    [prior, appraisal, hints, confidence.unsqueeze(-1), support, cues], dim=-1
                ),
                valid=torch.ones(length),
            )
        )
    return make_collate(config["speakers"])(items)


def synthetic_features(lengths=None):
    lengths = lengths or {f"d{i}": 6 for i in range(20)}
    rng = np.random.RandomState(0)
    features = {name: {} for name in ("speakers", "labels", "sentences", "text", "audio", "visual")}
    words = "good bad happy angry fine sorry never always home work today maybe".split()
    for vid, length in lengths.items():
        features["speakers"][vid] = ["M" if i % 2 == 0 else "F" for i in range(length)]
        features["labels"][vid] = rng.randint(0, 6, length).tolist()
        features["sentences"][vid] = [
            " ".join(rng.choice(words, 4).tolist()) + f" {vid} t{i}" for i in range(length)
        ]
        features["text"][vid] = rng.rand(length, 8)
        features["audio"][vid] = rng.rand(length, 6)
        features["visual"][vid] = rng.rand(length, 4)
    return features


class PaperConfiguration(unittest.TestCase):
    def test_shared_settings(self):
        expected = dict(
            hidden_dim=1024,
            heads=8,
            dropout=0.5,
            weight_decay=1e-5,
            support_threshold=0.60,
            confidence_threshold=0.85,
            retrieval_k=5,
            context_window=3,
            text_weight=0.7,
            sd_temperature=1 / 8,
            lambda_uni=1.0,
            lambda_sd=1.0,
            lambda_rel=0.1,
            aff_temperature=0.2,
            aff_margin=0.2,
            generation_batch_size=16,
            max_input_tokens=4096,
            max_new_tokens=160,
            text_dim=1024,
            visual_dim=342,
            default_confidence=0.5,
            backbone="sdt",
            use_admission=True,
            use_residual=True,
            use_support=True,
            use_confidence=True,
            shuffle_cache=False,
        )
        for name in ("iemocap", "meld", "m3ed"):
            config = load_config(ROOT / "configs" / f"{name}.json")
            for key, value in expected.items():
                self.assertEqual(config[key], value, f"{name}.{key}")
            self.assertTrue(config["generator"].endswith("Qwen2.5-7B-Instruct"))

    def test_dataset_specific_settings(self):
        expected = dict(
            iemocap=dict(batch_size=16, lr=1e-4, epochs=100, lambda_llm=0.5, lambda_aff=0.2, audio_dim=1582, confusable_pairs=[[0, 4], [3, 5], [2, 1]]),
            meld=dict(batch_size=8, lr=5e-6, epochs=50, lambda_llm=0.1, lambda_aff=0.3, audio_dim=300, confusable_pairs=[[2, 1], [6, 5], [0, 3]]),
            m3ed=dict(batch_size=16, lr=5e-5, epochs=60, lambda_llm=0.2, lambda_aff=0.2, audio_dim=1582, visual_dim=342, tokenizer="jieba_char", cluster_key="series"),
        )
        for name, values in expected.items():
            config = load_config(ROOT / "configs" / f"{name}.json")
            for key, value in values.items():
                self.assertEqual(config[key], value, f"{name}.{key}")

    def test_optimizer_uses_default_adam_moments(self):
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
        self.assertEqual(optimizer.defaults["betas"], (0.9, 0.999))
        self.assertEqual(optimizer.defaults["eps"], 1e-8)


class ParameterCounts(unittest.TestCase):
    def test_counts_follow_equations(self):
        expected = dict(
            iemocap=(69735451, 69776467),
            meld=(68433951, 68475991),
        )
        for name, (base, full) in expected.items():
            config = load_config(ROOT / "configs" / f"{name}.json", {"backbone": "base"})
            self.assertEqual(sum(p.numel() for p in ECRA(config, True).parameters()), base)
            self.assertEqual(sum(p.numel() for p in ECRA(config).parameters()), full)

    def test_added_parameters_match_cognitive_components(self):
        config = small_config()
        groups = {}
        for name, parameter in ECRA(config).named_parameters():
            groups[name.split(".")[0]] = groups.get(name.split(".")[0], 0) + parameter.numel()
        self.assertEqual(groups["hint_gate"], 16)
        self.assertEqual(groups["vad_gate"], 28)
        self.assertEqual(groups["theta_rho"], 4)
        self.assertEqual(groups["theta_eta"], 1)
        self.assertEqual(groups["step_gate"], 3)
        self.assertEqual(groups["source_gate"], 4 * 4 * 16 + 4)


class Encoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.config = small_config()
        self.model = ECRA(self.config).eval()

    def test_future_turns_do_not_change_past_outputs(self):
        batch = synthetic_batch(self.config)
        changed = {key: value.clone() if torch.is_tensor(value) else value for key, value in batch.items()}
        for modality in MODALITIES:
            changed[modality][0, 3:] += 5.0
        changed["speaker"][0, 3:] = 1 - changed["speaker"][0, 3:]
        changed["cognitive"][0, 3:] = 0.0
        with torch.no_grad():
            first = self.model(batch)
            second = self.model(changed)
        for key in ("h_base", "base_logits", "logits", "beta", "eta"):
            self.assertTrue(torch.equal(first[key][0, :3], second[key][0, :3]), key)
        self.assertFalse(torch.equal(first["h_base"][0, 3:], second["h_base"][0, 3:]))

    def test_padding_does_not_change_outputs(self):
        batch = synthetic_batch(self.config)
        short = {
            key: (value[1:, :3] if torch.is_tensor(value) else value[1:])
            for key, value in batch.items()
        }
        with torch.no_grad():
            joined = self.model(batch)
            alone = self.model(short)
        self.assertTrue(torch.allclose(joined["logits"][1, :3], alone["logits"][0], atol=1e-5))

    def test_reference_ignores_cache(self):
        batch = synthetic_batch(self.config)
        changed = dict(batch)
        changed["cognitive"] = torch.rand_like(batch["cognitive"])
        with torch.no_grad():
            first = self.model(batch)
            second = self.model(changed)
        self.assertTrue(torch.equal(first["h_base"], second["h_base"]))
        self.assertTrue(torch.equal(first["base_logits"], second["base_logits"]))

    def test_gate_weights_are_scalar_and_on_simplex(self):
        batch = synthetic_batch(self.config)
        with torch.no_grad():
            out = self.model(batch)
        self.assertEqual(out["mu"].shape[-1], 3)
        self.assertTrue(torch.allclose(out["mu"].sum(-1), torch.ones_like(out["mu"][..., 0])))
        self.assertTrue(torch.allclose(out["beta"].sum(-1), torch.ones_like(out["beta"][..., 0])))


class AdmissionAndCorrection(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.config = small_config()
        self.model = ECRA(self.config).eval()

    def test_initial_coefficient(self):
        batch = synthetic_batch(self.config)
        with torch.no_grad():
            out = self.model(batch)
        self.assertTrue(torch.allclose(out["xi"], torch.full_like(out["xi"], 0.0375)))

    def test_support_trust_and_admission_thresholds(self):
        config = dict(self.config)
        model = ECRA(config).eval()
        batch = synthetic_batch(config)
        with torch.no_grad():
            model.theta_rho.copy_(torch.tensor([1.0, 0.0, -1.0, 0.5]))
            out = model(batch)
        fields = model.unpack(batch["cognitive"])
        weights = torch.softmax(model.theta_rho, 0)
        rho = (weights * fields["support_fields"]).sum(-1)
        self.assertTrue(torch.allclose(out["rho"], rho))
        self.assertTrue(torch.allclose(out["tau"], fields["gamma"] * (0.5 + 0.5 * rho)))
        fields_gamma = batch["cognitive"].clone()
        fields_gamma[..., model.classes + 7] = 0.84
        changed = dict(batch, cognitive=fields_gamma)
        with torch.no_grad():
            self.assertFalse(model(changed)["admitted"].any())
        changed = dict(batch, valid=torch.zeros_like(batch["valid"]))
        with torch.no_grad():
            self.assertFalse(model(changed)["admitted"].any())

    def test_exact_fallback_on_rejection(self):
        batch = synthetic_batch(self.config, admitted=False)
        with torch.no_grad():
            out = self.model(batch)
        self.assertFalse(out["admitted"].any())
        self.assertTrue(torch.equal(out["h_final"], out["h_base"]))
        self.assertTrue(torch.equal(out["logits"], out["base_logits"]))
        self.assertTrue((out["beta"][..., 3] == 0).all())
        self.assertTrue((out["eta"] == 0).all())

    def test_bounded_displacement(self):
        batch = synthetic_batch(self.config)
        with torch.no_grad():
            self.model.theta_eta.fill_(8.0)
            self.model.step_gate.bias.fill_(8.0)
            out = self.model(batch)
        self.assertTrue(out["admitted"].any())
        self.assertTrue((out["eta"] <= out["tau"] + 1e-6).all())
        self.assertTrue((out["tau"] <= 1).all())
        moved = (out["h_final"] - out["h_base"]).norm(dim=-1)
        self.assertTrue(
            torch.allclose(moved, out["eta"] * out["delta"].norm(dim=-1), rtol=1e-3, atol=1e-5)
        )

    def test_effective_source_weights_reconstruct_final(self):
        cfg = dict(self.config, backbone="base")
        model = ECRA(cfg).eval()
        batch = synthetic_batch(cfg)
        with torch.no_grad():
            states, stacked, mu, h_base = model.encode(batch)
            out = model(batch)
            observed = (1 - out["eta"]).unsqueeze(-1) * mu + out["eta"].unsqueeze(-1) * out["beta"][..., :3]
            h_c = model.psi(batch["cognitive"])
            rebuilt = (observed.unsqueeze(-1) * stacked).sum(-2) + (
                out["eta"] * out["beta"][..., 3]
            ).unsqueeze(-1) * h_c
        self.assertTrue(torch.allclose(rebuilt, out["h_final"], atol=1e-4))

    def test_margin_certificate(self):
        batch = synthetic_batch(self.config, lengths=(30, 30))
        with torch.no_grad():
            self.model.theta_eta.fill_(8.0)
            self.model.step_gate.bias.fill_(8.0)
            self.model.classifier.weight.mul_(0.05)
            out = self.model(batch)
        weights = self.model.classifier.weight
        reference = out["base_logits"].argmax(-1)
        top = out["base_logits"].topk(2, dim=-1).values
        margin = top[..., 0] - top[..., 1]
        spread = (weights.unsqueeze(0) - weights[reference.view(-1)].unsqueeze(1)).norm(dim=-1)
        spread = spread.max(-1).values.view(reference.shape)
        certified = out["tau"] * spread * out["delta"].norm(dim=-1) < margin
        self.assertTrue(certified.any())
        self.assertTrue(torch.equal(out["logits"].argmax(-1)[certified], reference[certified]))

    def test_rejected_batch_gives_no_gradient_to_cognitive_paths(self):
        batch = synthetic_batch(self.config, admitted=False)
        model = ECRA(self.config).train()
        confusable = confusable_matrix([[0, 4]], model.classes, "cpu")
        loss, _ = total_loss(model(batch), batch, self.config, confusable)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name in ("psi", "source_gate", "hint_gate", "vad_gate", "theta_rho", "theta_eta", "step_gate"):
            for key, parameter in model.named_parameters():
                if key.startswith(name) and parameter.grad is not None:
                    self.assertEqual(float(parameter.grad.abs().sum()), 0.0, key)
        self.assertIsNotNone(model.classifier.weight.grad)

    def test_admitted_batch_trains_all_paths_without_nan(self):
        batch = synthetic_batch(self.config)
        model = ECRA(self.config).train()
        confusable = confusable_matrix([[0, 4], [3, 5], [2, 1]], model.classes, "cpu")
        loss, _ = total_loss(model(batch), batch, self.config, confusable)
        loss.backward()
        for key, parameter in model.named_parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all(), key)
        for name in ("psi.0.weight", "source_gate.weight", "hint_gate.weight", "vad_gate.weight", "theta_rho", "theta_eta", "step_gate.weight"):
            parameter = dict(model.named_parameters())[name]
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0, name)


class Losses(unittest.TestCase):
    def test_supervised_terms(self):
        config = small_config()
        logits = torch.randn(1, 4, 6)
        branch = {m: torch.randn(1, 4, 6, requires_grad=True) for m in MODALITIES}
        labels = torch.tensor([[0, 1, 2, 3]])
        mask = torch.tensor([[True, True, True, False]])
        cls, uni, sd = supervised_loss(dict(logits=logits, branch_logits=branch), labels, mask, config)
        expected_cls = -F.log_softmax(logits[0, :3], -1)[range(3), [0, 1, 2]].mean()
        self.assertAlmostEqual(float(cls), float(expected_cls), places=5)
        expected_uni = sum(
            -F.log_softmax(branch[m][0, :3], -1)[range(3), [0, 1, 2]].mean() for m in MODALITIES
        )
        self.assertAlmostEqual(float(uni), float(expected_uni), places=5)
        teacher = torch.softmax(logits[0, :3] * 8, -1)
        expected_sd = sum(
            (teacher * (teacher.log() - F.log_softmax(branch[m][0, :3] * 8, -1))).sum(-1).mean()
            for m in MODALITIES
        )
        self.assertAlmostEqual(float(sd), float(expected_sd), places=4)
        sd.backward()
        self.assertIsNotNone(branch["text"].grad)

    def test_source_target_hand_computed(self):
        appraisal = torch.tensor([[-0.8, 0.5, 0.25, -0.5]])
        cues = torch.tensor([vad_cues(appraisal[0].tolist())])
        self.assertAlmostEqual(float(cues[0, 0]), 0.0)
        self.assertAlmostEqual(float(cues[0, 1]), 0.0)
        self.assertAlmostEqual(float(cues[0, 2]), 0.8 * 0.5 * 0.25, places=6)
        hints = torch.tensor([[0.5, 0.3, 0.2]])
        fields = dict(appraisal=appraisal, cues=cues, hints=hints)
        gamma, rho = torch.tensor([0.9]), torch.tensor([0.8])
        target = source_target(fields, gamma, rho)[0]
        scores = np.array([0.5 + 0.0 + 0.5, 0.5 + 0.1, 0.0 + 0.0 + 0.25])
        modality = hints[0].numpy() + scores / scores.sum()
        modality = modality / modality.sum()
        strength = min((0.8 + 0.5 + 0.25 + 0.1) / 3, 1.0)
        share = 0.9 * 0.8 * strength
        expected = np.concatenate([(1 - share) * modality, [share]])
        self.assertTrue(np.allclose(target.numpy(), expected, atol=1e-5))
        self.assertAlmostEqual(float(target.sum()), 1.0, places=5)

    def test_cognitive_losses_are_weighted_and_detach_targets(self):
        config = small_config()
        model = ECRA(config).train()
        batch = synthetic_batch(config)
        out = model(batch)
        mask = batch["mask"]
        prior = out["fields"]["prior"][mask]
        weight = (out["admitted"].float() * out["rho"] * out["gamma"]).detach()[mask]
        log_prediction = F.log_softmax(out["logits"][mask], -1)
        manual = (weight * (prior * (prior.clamp(min=1e-30).log() - log_prediction)).sum(-1)).sum() / max(float(weight.sum()), 1.0)
        self.assertAlmostEqual(float(prior_alignment_loss(out, mask)), float(manual), places=4)
        weight_rel = (out["admitted"].float() * (out["rho"] * out["gamma"]).clamp(0, 1)).detach()[mask]
        target = source_target(out["fields"], out["gamma"], out["rho"]).detach()[mask]
        manual = (weight_rel * (out["beta"][mask] - target).pow(2).sum(-1)).sum() / max(float(weight_rel.sum()), 1.0)
        self.assertAlmostEqual(float(source_weight_loss(out, mask)), float(manual), places=5)
        loss = source_weight_loss(out, mask)
        grad_rho = torch.autograd.grad(loss, model.theta_rho, retain_graph=True, allow_unused=True)[0]
        self.assertTrue(grad_rho is None or torch.isfinite(grad_rho).all())

    def test_affective_geometry_matches_equations(self):
        torch.manual_seed(1)
        representations = torch.randn(6, 8, requires_grad=True)
        vad = torch.randn(6, 3)
        vad[5] = 0.0
        labels = torch.tensor([0, 0, 4, 4, 1, 0])
        confusable = confusable_matrix([[0, 4]], 6, "cpu")
        loss = affective_geometry_loss(representations, vad, labels, confusable, 0.2, 0.2)
        h = F.normalize(representations.detach(), dim=-1, eps=1e-12)
        a = F.normalize(vad, dim=-1, eps=1e-12)
        positive, positive_count, negative, negative_count = 0.0, 0, 0.0, 0
        for i in range(6):
            denominator = sum(math.exp(float(h[i] @ h[k]) / 0.2) for k in range(6) if k != i)
            for j in range(6):
                if i == j:
                    continue
                kappa = math.exp(-float((a[i] - a[j]).norm()))
                if labels[i] == labels[j]:
                    positive -= kappa * math.log(math.exp(float(h[i] @ h[j]) / 0.2) / denominator)
                    positive_count += 1
                if {int(labels[i]), int(labels[j])} == {0, 4}:
                    negative += kappa * max(float(h[i] @ h[j]) - 0.2, 0.0)
                    negative_count += 1
        expected = positive / positive_count + negative / negative_count
        self.assertAlmostEqual(float(loss), expected, places=3)
        loss.backward()
        self.assertTrue(torch.isfinite(representations.grad).all())

    def test_affective_geometry_empty_pairs_are_zero(self):
        representations = torch.randn(1, 4, requires_grad=True)
        confusable = confusable_matrix([], 6, "cpu")
        loss = affective_geometry_loss(representations, torch.randn(1, 3), torch.tensor([0]), confusable, 0.2, 0.2)
        self.assertEqual(float(loss), 0.0)
        loss = affective_geometry_loss(
            torch.randn(2, 4), torch.randn(2, 3), torch.tensor([0, 1]), confusable, 0.2, 0.2
        )
        self.assertEqual(float(loss), 0.0)


class Parsing(unittest.TestCase):
    def parse(self, text):
        return parse_response(text, LABEL_NAMES, 0.5)

    def test_complete_json(self):
        record = self.parse(
            json.dumps(
                dict(
                    label="Sad",
                    confidence=0.7,
                    rationale="x",
                    appraisal=dict(valence=-2, arousal=0.1, dominance=0.2, certainty=-0.3),
                    modality_hint=dict(text=2, audio=1, visual=1),
                )
            )
        )
        self.assertTrue(record["valid"])
        self.assertEqual(record["label"], "sad")
        self.assertEqual(record["parse_mode"], "json")
        self.assertEqual(record["appraisal"], [-1.0, 0.1, 0.2, -0.3])
        self.assertEqual(record["hints"], [0.5, 0.25, 0.25])

    def test_brace_delimited(self):
        record = self.parse('Sure!\n```json\n{"label": "happy", "confidence": 0.5}\n```')
        self.assertEqual(record["parse_mode"], "braces")
        self.assertEqual(record["label"], "happy")
        self.assertEqual(record["appraisal"], [0.78, 0.52, 0.45, 0.62])
        self.assertEqual(record["hints"], [0.42, 0.28, 0.30])

    def test_flat_recovery_of_truncated_output(self):
        record = self.parse('{"label": "angry", "confidence": 0.9, "rationale": "because of the tone and')
        self.assertEqual(record["parse_mode"], "flat")
        self.assertEqual(record["label"], "angry")
        self.assertEqual(record["confidence_raw"], 0.9)
        self.assertEqual(record["rationale"], "because of the tone and")
        self.assertEqual(record["appraisal"], [-0.76, 0.78, 0.64, -0.70])

    def test_invalid_label_and_missing_confidence(self):
        record = self.parse('{"label": "contempt", "confidence": 0.9}')
        self.assertFalse(record["valid"])
        record = self.parse('{"label": "neutral", "confidence": NaN}')
        self.assertEqual(record["confidence_raw"], 0.5)
        record = self.parse('{"label": "neutral"}')
        self.assertEqual(record["confidence_raw"], 0.5)
        self.assertEqual(record["rationale"], "")
        self.assertFalse(self.parse("no structure at all")["valid"])

    def test_label_aliases_follow_inventory(self):
        self.assertEqual(self.parse('{"label": "sadness", "confidence": 0.9}')["label"], "sad")
        self.assertEqual(self.parse('{"label": "anger", "confidence": 0.9}')["label"], "angry")
        self.assertEqual(self.parse('{"label": "joy", "confidence": 0.9}')["label"], None)
        meld = parse_response('{"label": "angry", "confidence": 0.9}', LABELS["MELD"], 0.5)
        self.assertEqual(meld["label"], "anger")

    def test_partial_fields_and_bad_hints(self):
        record = self.parse(
            '{"label": "excited", "confidence": 2, "appraisal": {"valence": 0.2, "arousal": "x"}, '
            '"modality_hint": {"text": -1, "audio": 0, "visual": 0}}'
        )
        self.assertEqual(record["confidence_raw"], 1.0)
        self.assertEqual(record["appraisal"], [0.2, 0.84, 0.58, 0.68])
        self.assertEqual(record["hints"], [0.35, 0.38, 0.27])


class CacheFields(unittest.TestCase):
    def test_prior_and_vector_layout(self):
        record = dict(
            label="sad",
            confidence=0.1,
            appraisal=[-0.1, 0.2, 0.3, 0.4],
            hints=[0.5, 0.3, 0.2],
            support=[0.9, 0.8, 0.7, 0.6],
            cues=[0.0, 0.0, 0.0],
        )
        vector = cognitive_vector(record, LABEL_NAMES)
        self.assertEqual(len(vector), 21)
        floor = 1 / 6 + 1e-6
        self.assertAlmostEqual(vector[1], floor, places=9)
        self.assertAlmostEqual(vector[0], (1 - floor) / 5, places=9)
        self.assertEqual(int(np.argmax(vector[:6])), 1)
        self.assertAlmostEqual(sum(vector[:6]), 1.0, places=9)
        self.assertEqual(vector[6:10], record["appraisal"])
        self.assertEqual(vector[10:13], record["hints"])
        self.assertEqual(vector[13], 0.1)
        self.assertEqual(vector[14:18], record["support"])
        self.assertEqual(len(cognitive_vector(dict(record, label="fear"), LABELS["MELD"])), 22)

    def test_support_fields(self):
        examples = [
            dict(score=0.5, multimodal_score=0.2, label="sad"),
            dict(score=0.1, multimodal_score=-0.2, label="happy"),
        ]
        self.assertEqual(support_fields(examples, "sad"), [0.75, 0.65, 0.5, 0.5])

    def test_vad_cues(self):
        self.assertEqual(vad_cues([0.5, 0.4, 0.2, 0.0])[0], 0.2)
        self.assertEqual(vad_cues([-0.5, -0.4, 0.2, 0.0])[1], 0.2)
        self.assertEqual(vad_cues([-0.5, 0.5, -0.8, 0.0])[2], -0.2)


class CacheLoading(unittest.TestCase):
    def test_valid_invalid_and_shuffled_records(self):
        import tempfile

        from ecra.cache import load_cache

        features = synthetic_features({"d0": 2, "d1": 1})
        record = dict(
            vid="d0",
            turn_id=1,
            valid=True,
            label="sad",
            confidence=0.9,
            appraisal=[0.1, 0.2, 0.3, 0.4],
            hints=[0.5, 0.3, 0.2],
            support=[0.6, 0.5, 0.4, 0.2],
            cues=[0.0, 0.0, 0.0],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.jsonl"
            path.write_text(json.dumps(record) + "\n" + json.dumps(dict(vid="d1", turn_id=0, valid=False)) + "\n")
            config = small_config()
            cache = load_cache(path, features, config)
            config["shuffle_cache"] = True
            shuffled = load_cache(path, features, config)
        self.assertEqual(cache["d0"]["valid"].tolist(), [0.0, 1.0])
        self.assertEqual(cache["d1"]["valid"].tolist(), [0.0])
        self.assertTrue(torch.equal(cache["d0"]["cognitive"][0], torch.zeros(21)))
        self.assertAlmostEqual(float(cache["d0"]["cognitive"][1, 13]), 0.9, places=6)
        self.assertEqual(float(sum(shuffled[v]["valid"].sum() for v in shuffled)), 1.0)
        self.assertEqual(float(shuffled["d0"]["valid"][1]), 0.0)

    def test_shuffled_cache_moves_every_record(self):
        from ecra.cache import shuffle_records

        cache = {f"d{i}": dict(cognitive=torch.arange(3 * i, 3 * i + 3).float().unsqueeze(-1), valid=torch.ones(3)) for i in range(4)}
        original = {vid: value["cognitive"].clone() for vid, value in cache.items()}
        shuffle_records(cache, 42)
        for vid in cache:
            self.assertTrue((cache[vid]["cognitive"] != original[vid]).all())
        values = sorted(float(x) for vid in cache for x in cache[vid]["cognitive"].flatten())
        self.assertEqual(values, [float(x) for x in range(12)])


class Calibration(unittest.TestCase):
    def test_temperature_recovers_scaling(self):
        rng = np.random.RandomState(0)
        confidence = np.clip(rng.uniform(0.5, 0.999, 20000), 1e-6, 1 - 1e-6)
        true_probability = apply_temperature(confidence, 3.0)
        correct = (rng.uniform(size=confidence.size) < true_probability).astype(float)
        self.assertAlmostEqual(fit_temperature(confidence, correct), 3.0, delta=0.2)

    def test_out_of_fold_and_mean_assignment(self):
        config = small_config()
        vids = [f"d{i}" for i in range(20)]
        features = synthetic_features({vid: 4 for vid in vids})
        splits = dict(train=vids[:15], val=vids[15:17], test=vids[17:])
        raw = []
        for split, group in splits.items():
            for vid in group:
                for turn in range(4):
                    label = LABEL_NAMES[int(features["labels"][vid][turn])]
                    response = json.dumps(dict(label=label if turn % 2 else "neutral", confidence=0.95))
                    examples = [dict(score=0.5, multimodal_score=0.1, label="sad")] * 5
                    raw.append(dict(vid=vid, turn_id=turn, split=split, response=response, examples=examples))
        records, report = calibrate_records(raw, features, splits, config)
        self.assertEqual(len(report["temperatures"]), 5)
        for record in records:
            values = [
                float(apply_temperature(np.asarray(record["confidence_in"]), t))
                for t in report["temperatures"]
            ]
            if record["split"] == "train":
                self.assertIn(round(record["confidence"], 10), [round(v, 10) for v in values])
                self.assertEqual(record["confidence"], record["confidence_oof"])
            else:
                self.assertAlmostEqual(record["confidence"], float(np.mean(values)), places=10)

    def test_test_labels_do_not_enter_calibration(self):
        config = small_config()
        vids = [f"d{i}" for i in range(20)]
        features = synthetic_features({vid: 4 for vid in vids})
        splits = dict(train=vids[:15], val=vids[15:17], test=vids[17:])
        raw = []
        for split, group in splits.items():
            for vid in group:
                for turn in range(4):
                    response = json.dumps(dict(label="happy", confidence=0.9))
                    examples = [dict(score=0.5, multimodal_score=0.1, label="sad")] * 5
                    raw.append(dict(vid=vid, turn_id=turn, split=split, response=response, examples=examples))
        first = calibrate_records(raw, features, splits, config)[1]["temperatures"]
        for vid in splits["val"] + splits["test"]:
            features["labels"][vid] = [(int(x) + 1) % 6 for x in features["labels"][vid]]
        second = calibrate_records(raw, features, splits, config)[1]["temperatures"]
        self.assertEqual(first, second)


class Retrieval(unittest.TestCase):
    def setUp(self):
        self.config = small_config()
        self.features = synthetic_features()
        self.train = [f"d{i}" for i in range(15)]

    def test_excludes_own_dialogue_and_uses_training_bank(self):
        retrieval = DualCueRetrieval(self.features, self.train, self.config)
        _, _, examples = retrieval.retrieve("d0", 2)
        self.assertEqual(len(examples), 5)
        self.assertTrue(all(example["vid"] != "d0" for example in examples))
        _, _, examples = retrieval.retrieve("d19", 2)
        self.assertTrue(all(example["vid"] in self.train for example in examples))

    def test_query_is_causal(self):
        retrieval = DualCueRetrieval(self.features, self.train, self.config)
        first = retrieval.retrieve("d19", 2)
        self.features["sentences"]["d19"][3] = "completely different future words"
        self.features["audio"]["d19"][3] = self.features["audio"]["d19"][3] + 9.0
        self.features["visual"]["d19"][3] = self.features["visual"]["d19"][3] + 9.0
        second = retrieval.retrieve("d19", 2)
        self.assertEqual(first, second)
        self.assertEqual(first[0].count("\n"), 2)
        self.assertTrue(first[0].endswith(self.features["sentences"]["d19"][2]))
        self.assertEqual(retrieval.retrieve("d19", 5)[0].count("\n"), 3)

    def test_combined_score(self):
        retrieval = DualCueRetrieval(self.features, self.train, self.config)
        _, _, examples = retrieval.retrieve("d19", 2)
        for example in examples:
            self.assertAlmostEqual(
                example["score"],
                0.7 * example["text_score"] + 0.3 * example["multimodal_score"],
                places=9,
            )
            self.assertTrue(example["context"])
        scores = [example["score"] for example in examples]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_statistics_are_standardized_with_training_values(self):
        retrieval = DualCueRetrieval(self.features, self.train, self.config)
        self.assertEqual(retrieval.mean.shape, (8,))
        norms = np.linalg.norm(retrieval.mm_matrix, axis=1)
        self.assertTrue(np.allclose(norms, 1.0))

    def test_prompt_contents(self):
        retrieval = DualCueRetrieval(self.features, self.train, self.config)
        query, stats, examples = retrieval.retrieve("d19", 2)
        messages = make_messages(query, stats, examples, "IEMOCAP", [[0, 4], [3, 5], [2, 1]])
        text = messages[1]["content"]
        self.assertIn("happy/excited, angry/frustrated, neutral/sad", text)
        self.assertIn(query, text)
        self.assertEqual(text.count("gold label:"), 5)
        for key in ("label", "confidence", "rationale", "appraisal", "modality_hint"):
            self.assertIn(key, text)


class ArtifactResources(unittest.TestCase):
    def test_schema_matches_parser_and_inventories(self):
        from ecra.cache import APPRAISAL_KEYS, HINT_KEYS

        schema = json.loads((ROOT / "resources" / "annotation_schema.json").read_text())
        self.assertEqual(set(schema["required"]), {"label", "confidence", "rationale", "appraisal", "modality_hint"})
        self.assertEqual(tuple(schema["properties"]["appraisal"]["required"]), APPRAISAL_KEYS)
        self.assertEqual(tuple(schema["properties"]["modality_hint"]["required"]), HINT_KEYS)
        self.assertEqual(set(schema["properties"]["label"]["enum"]), set(LABELS["IEMOCAP"]) | set(LABELS["MELD"]))

    def test_defaults_cover_every_label(self):
        from ecra.cache import CLASS_DEFAULTS

        for label in set(LABELS["IEMOCAP"]) | set(LABELS["MELD"]):
            appraisal, hints = CLASS_DEFAULTS[label]
            self.assertEqual(len(appraisal), 4)
            self.assertAlmostEqual(sum(hints), 1.0, places=6)

    def test_documentation_contains_exact_prompts(self):
        documentation = (ROOT / "docs" / "ANNOTATION.md").read_text()
        for name in ("system", "user", "example"):
            template = (ROOT / "resources" / "prompts" / f"{name}.txt").read_text().rstrip("\n")
            self.assertIn("```text\n" + template + "\n```", documentation)

    def test_prompt_requests_every_schema_field(self):
        template = (ROOT / "resources" / "prompts" / "user.txt").read_text()
        for key in ("label", "confidence", "rationale", "appraisal", "modality_hint", "valence", "arousal", "dominance", "certainty", "text", "audio", "visual"):
            self.assertIn(key, template)


class Diagnostics(unittest.TestCase):
    def test_margin_quartile_harm(self):
        from ecra.engine import margin_quartile_harm

        rows = [dict(vid="d", turn_id=i, reference_margin=float(i)) for i in range(8)]
        labels = np.zeros(8, dtype=int)
        final = np.array([1, 1, 0, 1, 0, 0, 0, 0])
        pool = np.ones(8, dtype=bool)
        self.assertEqual(margin_quartile_harm(rows, pool, final, labels), [100.0, 50.0, 0.0, 0.0])
        self.assertIsNone(margin_quartile_harm(rows, np.zeros(8, dtype=bool), final, labels))

    def test_summary_reports_training_admission_jaccard(self):
        import argparse
        import tempfile

        from ecra.cli import command_summarize

        metrics = dict(accuracy=1.0, weighted_f1=1.0, macro_f1=1.0, class_f1=[1.0], reference=dict(accuracy=1.0, weighted_f1=1.0, macro_f1=1.0))
        sets = {42: [0, 1, 2], 43: [1, 2, 3], 44: [0, 1, 2]}
        with tempfile.TemporaryDirectory() as directory:
            for seed, admitted in sets.items():
                run = Path(directory) / "runs" / str(seed)
                run.mkdir(parents=True)
                (run / "test_metrics.json").write_text(json.dumps(metrics))
                (run / "best.json").write_text(json.dumps(dict(score=1.0, epoch=1, admission=dict(admission_rate=0.1, reentry_rate=0.0))))
                (run / "train_admission.json").write_text(json.dumps(admitted))
            args = argparse.Namespace(work=directory, name=None, base_only=False)
            command_summarize(args, small_config())
            summary = json.loads((Path(directory) / "runs" / "summary.json").read_text())
        self.assertEqual(summary["train_admitted_jaccard"]["values"], [0.5, 1.0, 0.5])


class CommandLine(unittest.TestCase):
    def test_evaluate_uses_checkpoint_configuration(self):
        import argparse
        import pickle
        import tempfile

        from ecra.cli import command_evaluate, command_train

        lengths = {f"d{i}": 5 for i in range(8)}
        features = synthetic_features(lengths)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = [
                {vid: [f"{vid}_{turn}" for turn in range(n)] for vid, n in lengths.items()},
                features["speakers"],
                features["labels"],
                features["text"],
                {},
                {},
                {},
                features["audio"],
                features["visual"],
                features["sentences"],
                [f"d{i}" for i in range(6)],
                ["d6", "d7"],
            ]
            with open(root / "features.pkl", "wb") as handle:
                pickle.dump(raw, handle)
            (root / "splits.json").write_text(
                json.dumps(dict(train=["d0", "d1", "d2", "d3"], val=["d4", "d5"], test=["d6", "d7"]))
            )
            appraisal = [0.1, 0.2, 0.3, 0.4]
            records = [
                dict(
                    vid=vid,
                    turn_id=turn,
                    valid=True,
                    label=LABEL_NAMES[turn % 6],
                    confidence=0.95,
                    appraisal=appraisal,
                    hints=[0.5, 0.3, 0.2],
                    support=[0.9, 0.8, 0.7, 0.9],
                    cues=vad_cues(appraisal),
                )
                for vid, n in lengths.items()
                for turn in range(n)
            ]
            (root / "cache.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            config = small_config()
            config.update(features=str(root / "features.pkl"), epochs=1, seeds=[42])
            args = argparse.Namespace(work=directory, seeds=None, base_only=False, name=None, device="cpu")
            command_train(args, dict(config, use_residual=False))
            run = root / "runs" / "42"
            trained = json.loads((run / "test_metrics.json").read_text())
            args.checkpoint, args.split = str(run / "best.pt"), "test"
            command_evaluate(args, config)
            evaluated = json.loads((run / "test_metrics.json").read_text())
        self.assertEqual(trained, evaluated)


class EndToEnd(unittest.TestCase):
    def test_short_fit_restores_best_checkpoint(self):
        config = small_config()
        config["epochs"] = 3
        lengths = {f"d{i}": 5 for i in range(6)}
        features = synthetic_features(lengths)
        cache = {}
        for vid, length in lengths.items():
            cache[vid] = dict(
                cognitive=synthetic_batch(config, lengths=(length,), seed=int(vid[1:]))["cognitive"][0],
                valid=torch.ones(length),
            )
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            model, best = fit(
                features,
                ["d0", "d1", "d2", "d3"],
                ["d4", "d5"],
                config,
                cache,
                [[0, 4]],
                42,
                "cpu",
                destination=directory,
            )
            files = sorted(path.name for path in Path(directory).iterdir())
            admitted = json.loads((Path(directory) / "train_admission.json").read_text())
        self.assertEqual(files, ["best.json", "best.pt", "history.jsonl", "train_admission.json"])
        self.assertEqual(len(admitted), 20)
        self.assertGreaterEqual(best["score"], 0.0)
        self.assertIn(best["epoch"], [1, 2, 3])
        self.assertIsNotNone(best["admission"])

    def test_seed_reproducibility(self):
        config = small_config()
        config["epochs"] = 1
        features = synthetic_features({f"d{i}": 5 for i in range(6)})
        scores = []
        for _ in range(2):
            model, best = fit(features, ["d0", "d1", "d2", "d3"], ["d4", "d5"], config, None, [], 7, "cpu", base_only=True)
            scores.append(float(model.classifier.weight.sum()))
        self.assertEqual(scores[0], scores[1])


class ConsensusAndSkipAgreements(unittest.TestCase):
    def test_seeds_match_paper(self):
        for name in ("iemocap", "meld", "m3ed"):
            config = load_config(ROOT / "configs" / f"{name}.json")
            self.assertEqual(config["seeds"], [42, 43, 44, 45, 46])
            self.assertFalse(config["skip_agreements"])
            self.assertEqual(config["fusion_mode"], "ecra")

    def test_skip_agreements_exact_fallback(self):
        cfg = small_config()
        cfg["skip_agreements"] = True
        model = ECRA(cfg).eval()
        batch = synthetic_batch(cfg, admitted=True, seed=1)
        with torch.no_grad():
            out = model(batch)
        agree = out["agreement"] & batch["mask"]
        self.assertTrue((out["eta"][agree] == 0).all())
        if agree.any():
            self.assertTrue(torch.allclose(out["logits"][agree], out["base_logits"][agree]))

    def test_fusion_modes_forward(self):
        for mode in ("e2e_gate", "e2e_eta_gate", "trust_mlp"):
            cfg = small_config()
            cfg["fusion_mode"] = mode
            model = ECRA(cfg).eval()
            batch = synthetic_batch(cfg, admitted=True, seed=2)
            with torch.no_grad():
                out = model(batch)
            self.assertEqual(out["logits"].shape[:2], batch["mask"].shape)

    def test_backbones_and_freeze(self):
        for bb in ("sdt", "pcgnet"):
            cfg = small_config()
            cfg["backbone"] = bb
            cfg["freeze_backbone"] = (bb == "sdt")
            model = ECRA(cfg).eval()
            batch = synthetic_batch(cfg, admitted=True, seed=3)
            with torch.no_grad():
                out = model(batch)
            self.assertEqual(out["logits"].shape[:2], batch["mask"].shape)
            if bb == "sdt":
                self.assertFalse(any(p.requires_grad for p in model.branches.parameters()))

    def test_consensus_module_metrics(self):
        from ecra.consensus import (
            break_even_stats,
            cluster_bootstrap_wf1_diff,
            consensus_breaking_breakdown,
            exact_sign_flip_pvalue,
            exact_sign_test_pvalue,
            margin_quartile_analysis,
            replay_policies,
            value_of_agreement,
        )

        rows = []
        for i in range(40):
            agree = i < 20
            ref_pred = 0
            llm_lbl = 0 if agree else 1
            final_pred = 1 if (agree and i == 0) or (not agree and i < 28) else 0
            lbl = 0 if (agree and i < 18) or (not agree and i >= 28) else 1
            rows.append(
                dict(
                    vid=f"d{i % 5}",
                    turn_id=i,
                    label=lbl,
                    reference_prediction=ref_pred,
                    prediction=final_pred,
                    llm_label=llm_lbl,
                    agreement=agree,
                    admitted=True,
                    gamma=0.9,
                    rho=0.75,
                    tau=0.79,
                    reference_margin=float(i) * 0.1,
                    reference_max_prob=0.6,
                    reference_entropy=0.8,
                    base_probs=[0.7, 0.3],
                )
            )
        cb = consensus_breaking_breakdown(rows)
        self.assertIn("consensus_breaking_share", cb)
        self.assertGreater(cb["agree"]["count"], 0)
        self.assertGreater(cb["disagree"]["count"], 0)

        mq = margin_quartile_analysis(rows)
        self.assertEqual(len(mq["quartiles"]), 4)
        self.assertAlmostEqual(value_of_agreement([-2, -3, 1], [5, 1, 2]), 3.0)

        pol = replay_policies(rows)
        for key in ("reference_only", "direct_llm", "default_ecra", "skip_high_margins", "skip_agreements", "logit_interpolation"):
            self.assertIn(key, pol)

        skip_preds = [r["prediction"] if not r["agreement"] else r["reference_prediction"] for r in rows]
        ci = cluster_bootstrap_wf1_diff(rows, skip_preds, n_draws=200, seed=42)
        self.assertLessEqual(ci["ci_low"], ci["ci_high"])
        self.assertTrue(0.0 <= exact_sign_flip_pvalue([0.5, 0.3, 0.4, -0.1, 0.2]) <= 1.0)
        self.assertAlmostEqual(
            exact_sign_test_pvalue([1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1]),
            134 / 2048,
            places=10,
        )


class PaperStrictAlignment(unittest.TestCase):
    def _make_rich_rows(self, n=60, seed=42, base_shift=0.0):
        rng = np.random.RandomState(seed)
        rows = []
        n_classes = 4
        for i in range(n):
            y = int(i % n_classes)
            base_z = rng.randn(n_classes) * 0.5
            if i % 3 != 0:
                base_z[y] += 1.8 + base_shift
            else:
                base_z[(y + 1) % n_classes] += 1.8 + base_shift
            base_z_exp = np.exp(base_z - base_z.max())
            base_p = base_z_exp / base_z_exp.sum()
            b = int(base_z.argmax())
            agree = i % 2 == 0
            llm = b if agree else int((b + 1 + (i % (n_classes - 1))) % n_classes)
            if not agree and i % 4 == 1:
                llm = y
            rel_z = base_z.copy()
            if agree and i % 10 == 0:
                rel_z[(b + 1) % n_classes] = rel_z[b] + 2.0
            elif not agree and llm == y and i % 6 == 1:
                rel_z[y] = rel_z[b] + 2.0
            elif not agree and i % 8 == 3:
                rel_z[(b + 2) % n_classes] = rel_z[b] + 2.0
            eta = 0.7 if i % 5 != 0 else 0.5
            final_z = (1.0 - eta) * base_z + eta * rel_z
            f = int(final_z.argmax())
            rel_exp = np.exp(rel_z - rel_z.max())
            rel_p = rel_exp / rel_exp.sum()
            gamma = float(rng.uniform(0.85, 0.98))
            rho = float(rng.uniform(0.60, 0.95))
            tau = gamma * (0.5 + 0.5 * rho)
            prior = [(1.0 - gamma) / (n_classes - 1)] * n_classes
            prior[llm] = gamma
            s_top = np.sort(base_z)
            margin = float(s_top[-1] - s_top[-2])
            ent = float(-np.sum(base_p * np.log(np.clip(base_p, 1e-12, 1.0))))
            rows.append(
                dict(
                    vid=f"d{i % 10}",
                    series=f"s{i % 5}",
                    turn_id=i,
                    label=y,
                    reference_prediction=b,
                    prediction=f,
                    llm_label=llm,
                    llm_prior=prior,
                    agreement=(b == llm),
                    admitted=True,
                    valid=True,
                    gamma=gamma,
                    rho=rho,
                    tau=tau,
                    eta=eta,
                    xi=eta / max(tau, 1e-6),
                    proposal_distance=float(np.linalg.norm(rel_z - base_z) + 0.1),
                    reference_margin=margin,
                    reference_max_prob=float(base_p.max()),
                    reference_entropy=ent,
                    base_probs=base_p.tolist(),
                    base_logits=base_z.tolist(),
                    rel_logits=rel_z.tolist(),
                    rel_probs=rel_p.tolist(),
                    appraisal=[0.1, -0.2, 0.3, 0.4],
                    hints=[0.5, 0.3, 0.2],
                )
            )
        return rows

    def test_reliability_ablation_drops_features_and_sets_trust(self):
        cfg = small_config()
        batch = synthetic_batch(cfg, admitted=True, seed=5)
        batch["cognitive"][..., cfg_c := len(LABELS["IEMOCAP"]) + 7] = 0.91

        cfg_no_sup = dict(cfg, use_support=False, use_confidence=True)
        m_no_sup = ECRA(cfg_no_sup).eval()
        captured = {}

        def _capture(_mod, inp, _out):
            captured["cog"] = inp[0].clone()

        hook = m_no_sup.psi.register_forward_hook(_capture)
        with torch.no_grad():
            out_sup = m_no_sup(batch)
        hook.remove()
        self.assertTrue(torch.allclose(out_sup["tau"], out_sup["gamma"]))
        self.assertTrue((captured["cog"][..., cfg_c + 1 : cfg_c + 5] == 0).all())

        cfg_no_conf = dict(cfg, use_support=True, use_confidence=False)
        m_no_conf = ECRA(cfg_no_conf).eval()
        captured.clear()
        hook = m_no_conf.psi.register_forward_hook(_capture)
        with torch.no_grad():
            out_conf = m_no_conf(batch)
        hook.remove()
        self.assertTrue(torch.allclose(out_conf["tau"], out_conf["rho"]))
        self.assertTrue((captured["cog"][..., cfg_c] == 0).all())
        prior_peaks = out_conf["fields"]["prior"].max(dim=-1).values
        self.assertTrue(torch.allclose(prior_peaks, torch.full_like(prior_peaks, 0.5)))

    def test_minimal_ecra_vad_hints_ablation(self):
        cfg = dict(small_config(), use_vad_hints=False)
        batch = synthetic_batch(cfg, admitted=True, seed=6)
        model = ECRA(cfg).train()
        confusable = confusable_matrix([[0, 4]], model.classes, "cpu")
        from ecra.data import class_vad_prototypes

        protos = torch.tensor(class_vad_prototypes("IEMOCAP"))
        out = model(batch)
        self.assertTrue((out["fields"]["appraisal"] == 0).all())
        self.assertTrue((out["fields"]["hints"] == 0).all())
        self.assertTrue((out["fields"]["cues"] == 0).all())
        loss, parts = total_loss(out, batch, cfg, confusable, class_vad_prototypes=protos)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("aff", parts)
        target = source_target(out["fields"], out["gamma"], out["rho"], use_vad_hints=False)
        self.assertTrue(torch.allclose(target[..., :3] / (1 - target[..., 3:]).clamp_min(1e-6), torch.full_like(target[..., :3], 1 / 3), atol=1e-5))

    def test_frozen_backbone_stays_in_eval_mode_after_train(self):
        cfg = dict(small_config(), backbone="sdt", freeze_backbone=True)
        model = ECRA(cfg)
        model.train(True)
        self.assertFalse(model.branches.training)
        self.assertFalse(model.projections.training)
        self.assertFalse(model.sdt_branch_gates.training)
        self.assertFalse(model.sdt_last_gate.training)
        self.assertFalse(model.classifier.training)
        self.assertTrue(model.psi.training)

    def test_pcgnet_has_no_dead_parameters(self):
        cfg = dict(small_config(), backbone="pcgnet")
        model = ECRA(cfg).train()
        self.assertFalse(hasattr(model, "pcgnet_cross"))
        batch = synthetic_batch(cfg, admitted=True, seed=7)
        confusable = confusable_matrix([[0, 4]], model.classes, "cpu")
        loss, _ = total_loss(model(batch), batch, cfg, confusable)
        loss.backward()
        for name, param in model.pcgnet_gru.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertGreater(float(param.grad.abs().sum()), 0.0, name)

    def test_extra_fusion_and_admission_modes(self):
        for extra in (
            dict(fusion_mode="no_trust_scaling"),
            dict(fusion_mode="fixed_cap", fixed_cap=0.02),
            dict(fusion_mode="logit_fusion", logit_kappa=0.4),
            dict(admission_mode="soft"),
            dict(admission_mode="straight_through"),
            dict(trust_mode="continuous"),
        ):
            cfg = dict(small_config(), **extra)
            model = ECRA(cfg).train()
            batch = synthetic_batch(cfg, admitted=True, seed=8)
            confusable = confusable_matrix([[0, 4]], model.classes, "cpu")
            out = model(batch)
            loss, _ = total_loss(out, batch, cfg, confusable)
            self.assertTrue(torch.isfinite(loss), str(extra))
            loss.backward()
            if extra.get("fusion_mode") == "fixed_cap":
                self.assertTrue((out["eta"] <= 0.02 + 1e-6).all())

    def test_proposition_3_consensus_preserving_and_counterexample(self):
        from ecra.model import consensus_preserving_step

        base_z = torch.tensor([[3.0, 2.0, 0.0], [1.0, 2.5, 0.0]])
        rel_z = torch.tensor([[0.0, 5.0, 0.0], [4.0, 0.0, 0.0]])
        eta = torch.tensor([0.8, 0.8])
        agree = torch.tensor([True, False])
        eta_cp = consensus_preserving_step(base_z, rel_z, eta, agree, eps=1e-4)
        self.assertAlmostEqual(float(eta_cp[0]), (1.0 - 1e-4) / 6.0, places=5)
        self.assertAlmostEqual(float(eta_cp[1]), 0.8, places=6)
        z_final = (1.0 - eta_cp[0]) * base_z[0] + eta_cp[0] * rel_z[0]
        self.assertEqual(int(z_final.argmax()), 0)

        W = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        h_base = torch.tensor([1.0, 0.2])
        z_b = W @ h_base
        m_1 = float(z_b[0] - z_b[1])
        diff = W[1] - W[0]
        for fixed_eta in (0.01, 0.1, 0.5, 1.0):
            t = m_1 / (fixed_eta * float(diff.dot(diff))) + 0.1
            h_rel = h_base + t * diff
            z_f = (1.0 - fixed_eta) * z_b + fixed_eta * (W @ h_rel)
            self.assertGreater(float(z_f[1]), float(z_f[0]))

    def test_propositions_1_2_4_and_replay_no_leakage(self):
        from ecra.consensus import (
            better_llm_bounds,
            breaking_condition_diagnostics,
            conditional_calibration_audit,
            fit_and_eval_learned_gate,
            fit_and_eval_two_label_router,
            forecast_skip_accuracy,
            four_quadrant_outcomes,
            margin_quartile_analysis,
            matched_rate_disagreement_adoption,
            midpoint_decomposition,
            odds_and_lambda,
            recognizer_degradation_sweep,
            replay_policies,
            validation_check_error_bound,
        )

        tr = self._make_rich_rows(80, seed=1)
        va = self._make_rich_rows(40, seed=2)
        te = self._make_rich_rows(60, seed=3)

        ol = odds_and_lambda(te)
        self.assertGreaterEqual(ol["lambda_ratio"], ol["lambda_lower_bound"] - 1e-9)

        bb = better_llm_bounds(te)
        self.assertIn("net_loss_lower_bound_per_turn", bb)
        self.assertIn("consensus_breaking_share_formula", bb)

        bc = breaking_condition_diagnostics(te)
        self.assertEqual(bc["both_endpoints_strict_flipped"], 0)
        self.assertTrue(bc["consensus_preserving_matches_skip"])

        md = midpoint_decomposition(ol["agree"], ol["disagree"])
        self.assertAlmostEqual(
            md["initial_accuracy_term"] + md["rate_term"], md["utility_gap"], places=8
        )

        fq = four_quadrant_outcomes(te)
        self.assertEqual(sum(g["count"] for g in fq.values()), ol["disagree"]["count"])

        eb = validation_check_error_bound(9, 0.8)
        self.assertLessEqual(eb["exact_prob"], eb["hoeffding_bound"])
        self.assertAlmostEqual(eb["exact_prob"], 0.01958, places=4)

        fc = forecast_skip_accuracy(ol["agree"], ol["agree"]["count"], len(te))
        self.assertIn("pred_delta_acc", fc)

        mq = margin_quartile_analysis(te, min_cell=1)
        self.assertIsNotNone(mq["standardized_margin"])
        self.assertIsNotNone(mq["standardized_joint"])

        pol1 = replay_policies(te, val_rows=va)
        self.assertEqual(pol1["logit_interpolation"]["kappa_selected_on"], "validation")
        self.assertIn("consensus_preserving", pol1)
        self.assertIn("third_class_fallback", pol1)
        self.assertIn("step_size_replays", pol1)
        te_flipped = [dict(r, label=(r["label"] + 1) % 4) for r in te]
        pol2 = replay_policies(te_flipped, val_rows=va)
        self.assertEqual(pol1["logit_interpolation"]["kappa"], pol2["logit_interpolation"]["kappa"])

        expected_dims = {"a": 3, "b": 5, "b+": 18, "c": 6, "full": 18}
        for lvl, dim in expected_dims.items():
            res = fit_and_eval_learned_gate(tr, te, val_rows=va, level=lvl, seed=42, epochs=2)
            self.assertEqual(res["feature_dim"], dim, lvl)

        for mtype in ("linear", "mlp"):
            for fset, dim in (("3scalar", 3), ("full", 20)):
                res = fit_and_eval_two_label_router(
                    tr, te, val_rows=va, model_type=mtype, feature_set=fset, seed=42, epochs=2
                )
                self.assertEqual(res["feature_dim"], dim, f"{mtype}_{fset}")

        mr = matched_rate_disagreement_adoption(va, te)
        self.assertIn("gamma_threshold", mr)
        self.assertIn("p_llm_threshold", mr)

        cc = conditional_calibration_audit(tr, te, n_splits=5, seed=42)
        gd = cc["gap_decomposition"]
        self.assertAlmostEqual(
            gd["built_in_term_pp"] + gd["both_wrong_term_pp"], gd["gap_pp"], places=8
        )

        sw = recognizer_degradation_sweep(
            te, ol["agree"], noise_scales=(0.0, 0.5, 1.0, 2.0), seed=42, val_rows=va
        )
        self.assertEqual(len(sw["levels"]), 4)
        self.assertEqual(sw["total_levels"], 4)
        self.assertIn("val_sign_correct", sw)
        self.assertIn("val_mae_pp", sw)
        self.assertIn("p_val", sw["levels"][0])
        self.assertIn("val_pred_delta_acc", sw["levels"][0])

    def test_corrupt_cache_jieba_and_prompt_variants(self):
        from ecra.cache import corrupt_cache_records
        from ecra.data import compute_confusable_pairs, speaker_index

        features = synthetic_features({"d0": 3, "d1": 3, "d2": 3})
        records = [
            dict(
                vid=f"d{d}",
                turn_id=t,
                split="train" if d < 2 else "test",
                valid=True,
                label=LABEL_NAMES[int(features["labels"][f"d{d}"][t])],
                confidence_raw=0.9,
                confidence_in=0.9,
                confidence=0.88,
                appraisal=[0.1, 0.2, 0.3, 0.4],
                hints=[0.4, 0.3, 0.3],
                support=[0.8, 0.7, 0.6, 0.6],
                cues=vad_cues([0.1, 0.2, 0.3, 0.4]),
                examples=[
                    dict(score=0.5, multimodal_score=0.2, label=LABEL_NAMES[(int(features["labels"][f"d{d}"][t]) + 1) % 6])
                ] * 3
                + [
                    dict(score=0.4, multimodal_score=0.1, label=LABEL_NAMES[(int(features["labels"][f"d{d}"][t]) + 2) % 6])
                ] * 2,
            )
            for d in range(3)
            for t in range(3)
        ]
        for mode in ("label_only", "consistent", "evidence_aligned"):
            corr = corrupt_cache_records(records, features, "IEMOCAP", mode=mode, fraction=1.0, seed=2026)
            te_corr = [r for r in corr if r["split"] == "test"]
            self.assertTrue(all(r.get("corrupted") for r in te_corr))
            if mode == "evidence_aligned":
                for r in te_corr:
                    gold = LABEL_NAMES[int(features["labels"][r["vid"]][r["turn_id"]])]
                    self.assertNotEqual(r["label"], gold)
                    self.assertEqual(r["confidence"], 0.95)
                    self.assertAlmostEqual(r["support"][3], 0.6, places=6)

        pairs = compute_confusable_pairs([0, 4, 3, 5, 2, 1], [4, 0, 5, 3, 1, 2], "IEMOCAP", top_k=3)
        self.assertEqual(len(pairs), 3)

        self.assertEqual(speaker_index([0, 0, 0], num_speakers=3), 3)
        self.assertEqual(speaker_index("UNKNOWN", num_speakers=2), 2)

        m3ed_cfg = dict(small_config(), dataset="M3ED", tokenizer="jieba_char")
        retrieval = DualCueRetrieval(
            features, ["d0", "d1"], m3ed_cfg, word_segmenter=lambda s: s.split()
        )
        q, st, ex = retrieval.retrieve("d2", 1)
        self.assertEqual(len(ex), 5)

        no_av = make_messages(q, st, ex, "IEMOCAP", [[0, 4]], prompt_variant="no_av")[1]["content"]
        self.assertNotIn("Audio-visual statistics", no_av)
        reord = make_messages(q, st, ex, "IEMOCAP", [[0, 4]], prompt_variant="reordered")[1]["content"]
        self.assertLess(reord.find("Retrieved labeled examples"), reord.find("Choose exactly one emotion label"))

    def test_external_model_evaluation_matches_mkfm_protocol(self):
        from ecra.consensus import evaluate_external_predictions

        t_rows = self._make_rich_rows(40, seed=10)
        v_rows = self._make_rich_rows(30, seed=11)
        strip = lambda rs: [
            {k: r[k] for k in ("vid", "label", "reference_prediction", "prediction", "llm_label")}
            for r in rs
        ]
        rep = evaluate_external_predictions(
            [strip(t_rows), strip(t_rows)],
            val_runs=[strip(v_rows), strip(v_rows)],
            n_draws=50,
            seed=42,
        )
        self.assertEqual(rep["n_seeds"], 2)
        self.assertIn("/", rep["val_seeds_harm_gt_repair"])
        self.assertAlmostEqual(rep["skip_wf1"] - rep["default_wf1"], rep["delta_wf1"], places=8)
        self.assertIsNotNone(rep["skip_minus_default_ci"])
        self.assertEqual(
            rep["skip_minus_default_ci"]["n_clusters"],
            len({r["vid"] for r in t_rows}),
        )

    def test_consistency_loss_and_backbone_checkpoint(self):
        import tempfile

        cfg = dict(small_config(), lambda_con=1.0)
        batch = synthetic_batch(cfg, admitted=True, seed=9)
        model = ECRA(cfg).train()
        confusable = confusable_matrix([[0, 4]], model.classes, "cpu")
        loss, parts = total_loss(model(batch), batch, cfg, confusable)
        self.assertIn("con", parts)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        lengths = {f"d{i}": 4 for i in range(6)}
        features = synthetic_features(lengths)
        cache = {
            vid: dict(
                cognitive=synthetic_batch(cfg, lengths=(length,), seed=int(vid[1:]))["cognitive"][0],
                valid=torch.ones(length),
            )
            for vid, length in lengths.items()
        }
        with tempfile.TemporaryDirectory() as directory:
            base_dir = Path(directory) / "base_runs"
            base_model, _ = fit(
                features, ["d0", "d1", "d2", "d3"], ["d4", "d5"],
                dict(cfg, epochs=1), None, [], 42, "cpu", destination=base_dir / "42", base_only=True,
            )
            frz_cfg = dict(cfg, epochs=1, freeze_backbone=True, backbone_checkpoint=str(base_dir))
            frz_model, _ = fit(
                features, ["d0", "d1", "d2", "d3"], ["d4", "d5"],
                frz_cfg, cache, [[0, 4]], 42, "cpu",
            )
            self.assertTrue(torch.equal(frz_model.classifier.weight, base_model.classifier.weight))

    def test_accept_reject_harm_json_splits_and_uniform_configs(self):
        import tempfile

        from ecra.consensus import accept_reject_harm_breakdown
        from ecra.data import make_splits

        rows = self._make_rich_rows(40, seed=12)
        for i, r in enumerate(rows):
            r["rho"] = 0.70 if i % 2 == 0 else 0.40
            r["gamma"] = 0.90 if i % 2 == 0 else 0.70
        ar = accept_reject_harm_breakdown(rows, delta_rho=0.60, delta_gamma=0.85)
        self.assertIn("would_admit", ar)
        self.assertIn("would_reject", ar)
        self.assertGreater(
            ar["would_admit"]["agree"]["n"] + ar["would_admit"]["disagree"]["n"], 0
        )
        self.assertGreater(
            ar["would_reject"]["agree"]["n"] + ar["would_reject"]["disagree"]["n"], 0
        )

        features = dict(
            development=["Ses01_0", "Ses01_1", "Ses02_0", "Ses02_1", "Ses03_0"],
            test=["Ses05_0"],
        )
        with tempfile.TemporaryDirectory() as directory:
            part_file = Path(directory) / "splits.json"
            part_file.write_text(
                json.dumps(
                    dict(
                        train=["Ses01_0", "Ses01_1", "Ses02_0"],
                        val=["Ses02_1", "Ses03_0"],
                        test=["Ses05_0"],
                    )
                ),
                encoding="utf-8",
            )
            sp = make_splits(features, dict(partitions=str(part_file), split_seed=42))
            self.assertEqual(sp["val"], ["Ses02_1", "Ses03_0"])

        loso = make_splits(features, dict(partitions=None, split_seed=42, test_session="Ses01"))
        self.assertEqual(loso["test"], ["Ses01_0", "Ses01_1"])
        self.assertNotIn("Ses01_0", loso["train"] + loso["val"])

        keys = [
            list(load_config(ROOT / "configs" / f"{name}.json").keys())
            for name in ("iemocap", "meld", "m3ed")
        ]
        self.assertEqual(keys[0], keys[1])
        self.assertEqual(keys[1], keys[2])


if __name__ == "__main__":
    unittest.main()
