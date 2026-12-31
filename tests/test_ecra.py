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

    def test_appendix_f_annotation_uses_plural_hints_and_unsigned_certainty(self):
        record = self.parse(json.dumps(dict(
            label="sad", confidence=0.8,
            appraisal=dict(valence=-0.75, arousal=-0.2, dominance=-0.5, certainty=-0.3),
            modality_hints=dict(text=0.2, audio=0.7, visual=0.1),
        )))
        self.assertEqual(record["appraisal"], [-0.75, -0.2, -0.5, 0.0])
        self.assertTrue(np.allclose(record["hints"], [0.2, 0.7, 0.1]))
        self.assertFalse(record["used_field_defaults"])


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
    def test_defaults_use_observed_fields_from_training_dialogues(self):
        vids = [f"d{i}" for i in range(7)]
        features = synthetic_features({vid: 2 for vid in vids})
        splits = dict(train=vids[:5], val=vids[5:6], test=vids[6:])
        examples = [dict(score=0.5, multimodal_score=0.1, label="sad")]
        raw = []
        for split, group in splits.items():
            for vid in group:
                reply = dict(label="happy", confidence=0.9)
                if split != "test":
                    reply["appraisal"] = {"valence": 0.25 if split == "train" else -1.0}
                    reply["modality_hint"] = {"text": 2, "audio": 1, "visual": 1}
                raw.append(dict(vid=vid, turn_id=0, split=split,
                                response=json.dumps(reply), examples=examples))
        records, report = calibrate_records(raw, features, splits, small_config())
        self.assertEqual(records[-1]["appraisal"][0], 0.25)
        self.assertEqual(records[-1]["hints"], [0.5, 0.25, 0.25])
        self.assertEqual(report["splits"]["test"]["used_field_defaults"], 1)
        self.assertEqual(report["field_defaults"]["happy"][0][0], 0.25)

        with self.assertRaisesRegex(ValueError, "ineligible dialogue"):
            leaked = dict(raw[-1], examples=[dict(examples[0], vid=vids[5])])
            calibrate_records(raw[:-1] + [leaked], features, splits, small_config())
        with self.assertRaisesRegex(ValueError, "differs from splits.json"):
            stale = dict(raw[-1], split="train")
            calibrate_records(raw[:-1] + [stale], features, splits, small_config())
        with self.assertRaisesRegex(ValueError, "Duplicate annotation"):
            calibrate_records(raw + [raw[-1]], features, splits, small_config())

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
        history, _, target = query.rpartition("\n")
        speaker, _, utterance = target.partition(": ")
        self.assertIn(f"Dialogue history (speaker: text): {history}.", text)
        self.assertIn(f'Target turn — Speaker: {speaker}, Text: "{utterance}"', text)
        self.assertEqual(text.count("similarity:"), 5)
        for key in ('"label"', '"confidence"', '"appraisal"', '"modality_hints"'):
            self.assertIn(key, text)
        self.assertNotIn('"rationale"', text)


class ArtifactResources(unittest.TestCase):
    def test_schema_matches_parser_and_inventories(self):
        from ecra.cache import APPRAISAL_KEYS, HINT_KEYS

        schema = json.loads((ROOT / "resources" / "annotation_schema.json").read_text())
        self.assertEqual(set(schema["required"]), {"label", "confidence", "appraisal", "modality_hints"})
        self.assertEqual(tuple(schema["properties"]["appraisal"]["required"]), APPRAISAL_KEYS)
        self.assertEqual(tuple(schema["properties"]["modality_hints"]["required"]), HINT_KEYS)
        self.assertEqual(schema["properties"]["appraisal"]["properties"]["certainty"]["minimum"], 0)
        self.assertEqual(set(schema["properties"]["label"]["enum"]), set(LABELS["IEMOCAP"]) | set(LABELS["MELD"]))

    def test_defaults_cover_every_label(self):
        from ecra.cache import CLASS_DEFAULTS

        for label in set(LABELS["IEMOCAP"]) | set(LABELS["MELD"]):
            appraisal, hints = CLASS_DEFAULTS[label]
            self.assertEqual(len(appraisal), 4)
            self.assertAlmostEqual(sum(hints), 1.0, places=6)

    def test_documentation_contains_exact_prompts(self):
        documentation = (ROOT / "docs" / "ANNOTATION.md").read_text(encoding="utf-8")
        for name in ("system", "user", "example", "mkfm"):
            template = (ROOT / "resources" / "prompts" / f"{name}.txt").read_text(encoding="utf-8").rstrip("\n")
            self.assertIn("```text\n" + template + "\n```", documentation)

    def test_prompt_requests_every_schema_field(self):
        template = (ROOT / "resources" / "prompts" / "user.txt").read_text(encoding="utf-8")
        for key in ("label", "confidence", "appraisal", "modality_hints", "valence", "arousal", "dominance", "certainty", "text", "audio", "visual"):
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
        from ecra.cache import read_jsonl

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
            clean = read_jsonl(run / "test_predictions.jsonl")
            args.skip_agreements = True
            command_evaluate(args, config)
            skipped = read_jsonl(run / "skip_agreements" / "test_predictions.jsonl")
            self.assertEqual(read_jsonl(run / "test_predictions.jsonl"), clean)
            for before, after in zip(clean, skipped):
                expected = before["reference_prediction"] if before["agreement"] else before["prediction"]
                self.assertEqual(after["prediction"], expected)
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
    def test_proposal_sources_hold_the_gate_and_step_fixed(self):
        cfg = small_config()
        model = ECRA(cfg).eval()
        batch = synthetic_batch(cfg, lengths=(4,))
        fields = model.unpack(batch["cognitive"])
        means = {name: fields[name].mean(dim=(0, 1)) for name in ("appraisal", "hints", "cues")}
        with torch.no_grad():
            states, stacked, _, base, _ = model.encode_with_aux(batch)
            inputs = (states, stacked, base, model.classifier(base))
            cognitive = batch["cognitive"]
            valid = batch["valid"]
            base_out = model.fuse_from_encoded(*inputs, cognitive, valid)
            label_only = model.fuse_from_encoded(*inputs, cognitive, valid, proposal_field_means=means)
            modalities_only = model.fuse_from_encoded(*inputs, cognitive, valid, modalities_only=True)
            for output in (label_only, modalities_only):
                self.assertTrue(torch.equal(output["admitted"], base_out["admitted"]))
                self.assertTrue(torch.equal(output["eta"], base_out["eta"]))
            self.assertTrue(torch.all(modalities_only["beta"][..., 3] == 0))

            modified = cognitive.clone()
            modified_fields = model.unpack(modified)
            for name in means:
                modified_fields[name].zero_()
            changed_label_only = model.fuse_from_encoded(*inputs, modified, valid, proposal_field_means=means)
            self.assertTrue(torch.equal(label_only["rel_logits"], changed_label_only["rel_logits"]))
            modified.zero_()
            changed_modalities_only = model.fuse_from_encoded(*inputs, modified, valid, modalities_only=True)
            self.assertTrue(torch.equal(modalities_only["rel_logits"], changed_modalities_only["rel_logits"]))

    def test_sampled_annotations_form_five_complete_resumable_sets(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from ecra.cache import read_jsonl, write_jsonl
        from ecra.generation import sample_annotation_sets

        cfg = dict(small_config(), generation_batch_size=10)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            prompts = directory / "prompts.jsonl"
            write_jsonl(prompts, [dict(vid="d0", turn_id=i, split="train", examples=[], messages=[])
                                  for i in range(3)])

            def respond(tokenizer, model, items, config, device, **settings):
                self.assertEqual(settings, dict(do_sample=True, temperature=0.7, top_p=0.95, num_return_sequences=5))
                responses = torch.rand(len(items) * 5).tolist()
                return [str(float(value)) for value in responses], [False] * len(responses)

            with patch("ecra.generation.load_generator", return_value=(None, None)), patch("ecra.generation.respond", respond):
                complete = sample_annotation_sets(cfg, prompts, directory, "cpu")
                partial_file = directory / "sampled_responses.jsonl"
                write_jsonl(partial_file, read_jsonl(partial_file)[:1])
                resumed = sample_annotation_sets(cfg, prompts, directory, "cpu")
            self.assertEqual(complete, resumed)
            self.assertEqual(len(complete), 5)
            for records in complete:
                self.assertEqual([row["turn_id"] for row in records], [0, 1, 2])
                self.assertTrue(all("samples" not in row for row in records))
            self.assertEqual(len({records[0]["response"] for records in complete}), 5)

    def test_proposal_route_closes_without_changing_admission_or_step(self):
        cfg = dict(small_config(), use_admission=False, fusion_mode="no_trust_scaling")
        model = ECRA(cfg).eval()
        batch = synthetic_batch(cfg, lengths=(4,))
        with torch.no_grad():
            states, stacked, _, base, _ = model.encode_with_aux(batch)
            logits = model.classifier(base)
            inputs = (states, stacked, base, logits, batch["cognitive"], batch["valid"])
            ordinary = model.fuse_from_encoded(*inputs)
            constant = model.fuse_from_encoded(*inputs, proposal_reliability=(0.55, torch.zeros(4)))
        self.assertTrue(torch.equal(ordinary["eta"], constant["eta"]))
        self.assertTrue(torch.equal(ordinary["admitted"], constant["admitted"]))
        self.assertFalse(torch.allclose(ordinary["rel_logits"], constant["rel_logits"]))

    def test_selective_inference_matches_dense_and_skips_proposal_work(self):
        from unittest.mock import patch

        cfg = small_config()
        model = ECRA(cfg).eval()
        batch = synthetic_batch(cfg, lengths=(3,))
        with torch.no_grad():
            states, stacked, _, base, _ = model.encode_with_aux(batch)
            logits = model.classifier(base)
            prior = batch["cognitive"][..., :model.classes]
            prior.zero_().scatter_(-1, logits.argmax(-1, keepdim=True), 1)
            prior[0, 1] = prior[0, 1].roll(1)
            inputs = (states, stacked, base, logits, batch["cognitive"], batch["valid"])
            dense = model.fuse_from_encoded(*inputs)["logits"]
            self.assertTrue(torch.allclose(dense, model.predict_fused_logits(*inputs), atol=1e-6))
            model.skip_agreements = True
            skipped = model.fuse_from_encoded(*inputs)["logits"]
            with patch.object(model.psi, "forward", wraps=model.psi.forward) as proposed:
                sparse = model.predict_fused_logits(*inputs, skip_agreements=True)
            self.assertEqual(proposed.call_args.args[0].shape[0], 1)
            self.assertTrue(torch.allclose(sparse, skipped, atol=1e-6))

    def test_pooled_calibration_splits_by_valid_admission_and_agreement(self):
        from ecra.consensus import pooled_calibration_by_group

        cases = [(0, 0, 0, .9, True, True), (0, 1, 0, .8, True, True),
                 (1, 1, 0, .7, False, True), (1, 0, 0, .6, False, True),
                 (1, 1, 1, 0., False, False)]
        rows = [dict(reference_prediction=b, llm_label=l, label=y, gamma=g, admitted=a, valid=v)
                for b, l, y, g, a, v in cases]
        report = pooled_calibration_by_group([rows, rows])
        self.assertEqual(report["blocked_all"]["count"], 4)
        self.assertEqual(report["admitted_all"]["accuracy_pct"], 50)
        self.assertAlmostEqual(report["admitted_disagree"]["brier"], .64)
        self.assertAlmostEqual(report["blocked_agree"]["ece_pct"], 70)
        self.assertAlmostEqual(report["blocked_disagree"]["mean_gamma"], .6)

    def test_wf1_permutation_swaps_whole_dialogues_across_seeds(self):
        from ecra.consensus import paired_multiseed_cluster_bootstrap_wf1_diff

        rows = [dict(vid=f"d{i}", label=i % 2, prediction=i % 2) for i in range(4)]
        baseline = [1 - row["label"] for row in rows]
        draws = 100
        swaps = np.random.default_rng(42).integers(0, 2, size=(draws, 4))
        extreme = np.sum((swaps.sum(axis=1) == 0) | (swaps.sum(axis=1) == 4))
        result = paired_multiseed_cluster_bootstrap_wf1_diff(
            [rows, rows], [baseline, baseline], n_draws=draws, n_permutations=draws,
        )
        self.assertEqual(result["mean"], 100)
        self.assertEqual(result["permutation_pvalue"], (extreme + 1) / (draws + 1))

    def test_label_conflict_oracle_and_third_label_counts(self):
        from ecra.consensus import fusion_output_outcomes, label_conflict_oracle

        cases = [(0, 0, 1, 0), (0, 1, 1, 0), (0, 1, 2, 2), (0, 0, 1, 1)]
        rows = [dict(admitted=True, reference_prediction=b, llm_label=l, prediction=f, label=y)
                for b, l, f, y in cases]
        result = fusion_output_outcomes([rows, rows])
        self.assertEqual(result["llm_label"]["all"], dict(repairs=0.0, harms=1.0, net=-1.0))
        self.assertEqual(result["neither_label"]["agree"], dict(repairs=1.0, harms=1.0, net=0.0))
        self.assertEqual(result["neither_label"]["disagree"]["repairs"], 1.0)
        self.assertEqual(label_conflict_oracle(2, 5, 2), dict(skip_net=3, oracle_net=2, skip_to_oracle_ratio=1.5))

    def test_llm_comparison_intersects_turn_ids_and_pairs_seeds(self):
        from ecra.consensus import compare_llm_variants

        rows = [dict(vid="dialogue", turn_id=i, label=0, reference_prediction=0,
                     llm_label=llm, prediction=pred, admitted=True)
                for i, (llm, pred) in enumerate(((0, 0), (1, 1), (0, 1)))]
        alternate = [dict(rows[2], admitted=False, prediction=0), dict(rows[1], llm_label=0, prediction=0),
                     dict(rows[0], prediction=1)]
        report = compare_llm_variants({"small": {42: rows}, "large": {42: alternate}}, "small", draws=10)
        small, large = [report["variants"][name]["summary"] for name in ("small", "large")]
        self.assertEqual(small["same_turns_count"], 2)
        self.assertEqual(small["same_turns_a_pct"], 50.0)
        self.assertEqual(large["same_turns_a_pct"], 100.0)
        self.assertEqual(large["predicted_share_pct"], 100.0)
        self.assertEqual(large["same_turns_share_pct"], 100.0)
        contrasts = report["variants"]["large"]["agreement_harm_rate_minus_baseline_pp"]
        self.assertEqual(contrasts["shared_agreements"], dict(estimate=100.0, ci95=[100.0, 100.0]))
        self.assertEqual(contrasts["all_admitted_agreements"], dict(estimate=0.0, ci95=[0.0, 0.0]))

    def test_llm_tables_pool_rates_and_keep_per_seed_counts(self):
        from ecra.consensus import compare_llm_variants

        first = [dict(vid="d", turn_id=i, label=0, reference_prediction=0,
                      llm_label=int(i != 0), prediction=1, admitted=True) for i in range(4)]
        second = [dict(row, admitted=(i == 0), prediction=int(i == 0))
                  for i, row in enumerate(first)]
        runs = {42: first, 43: second}
        result = compare_llm_variants({"small": runs, "large": runs}, "small", draws=10)
        variant = result["variants"]["small"]
        summary = variant["summary"]
        self.assertEqual(summary["a_pct"], 40.0)
        self.assertEqual(summary["same_turns_a_pct"], 40.0)
        self.assertEqual([run["a_pct"] for run in variant["per_seed"]], [25.0, 100.0])
        self.assertEqual(summary["share_pct"], 40.0)
        self.assertEqual(summary["same_turns_share_pct"], 40.0)
        self.assertEqual(summary["n_agree_at_risk"], 1.0)
        self.assertEqual(variant["pooled_rates"]["a_pct"], 40.0)
        self.assertEqual(variant["pooled_rates"]["share_pct"], 40.0)
        self.assertEqual(variant["pooled_rates"]["same_turns_share_pct"], 40.0)

    def test_validation_policy_risk_distinguishes_two_decisions(self):
        from ecra.consensus import validation_policy_risk

        rows = [dict(vid="d", label=0, reference_prediction=b, llm_label=b, prediction=1, admitted=True)
                for b in (0, 1)]
        degraded = (np.array([True, True]), np.array([0, 1]), np.array([0, 0]))
        result = validation_policy_risk([rows], [[degraded]], test_delta_acc=0.4, draws=10)
        self.assertEqual(result["forecast"], dict(wrong_choice_pct=0.0, expected_loss_pp=0.0))
        self.assertEqual(result["direct_acc"], dict(wrong_choice_pct=100.0, expected_loss_pp=0.4))
        self.assertEqual(result["direct_wf1"], dict(wrong_choice_pct=100.0, expected_loss_pp=0.4))

        rows = [dict(vid="d", label=y, reference_prediction=b, llm_label=b, prediction=0, admitted=True)
                for y, b in ((0, 1), (0, 0), (1, 1))]
        result = validation_policy_risk([rows], [None], test_delta_acc=0.4, test_delta_wf1=0.65, draws=10)
        self.assertEqual(result["forecast"], result["direct_acc"])
        self.assertEqual(result["direct_acc"]["wrong_choice_pct"], 100.0)
        self.assertEqual(result["direct_acc"]["expected_loss_wf1_pp"], 0.65)
        self.assertEqual(result["direct_wf1"]["wrong_choice_pct"], 0.0)
        self.assertEqual(result["direct_wf1"]["expected_loss_wf1_pp"], 0.0)
        self.assertFalse(result["clean_skip_selected"])
        self.assertEqual(result["clean_validation_reversal_pct"], 0.0)

    def test_filter_and_skip_net_contrasts_use_repairs_and_harms(self):
        from ecra.consensus import filter_replay_analysis

        cases = [(0, 0, 1, .9), (1, 0, 0, .9), (0, 0, 1, .7), (1, 0, 0, .7), (0, 1, 1, .7)]
        rows = [dict(vid="d", label=0, reference_prediction=b, llm_label=l,
                     prediction=f, gamma=gamma, rho=.7) for b, l, f, gamma in cases]
        analysis = filter_replay_analysis([rows], draws=10)
        report = analysis["filter_and_skip"]
        self.assertEqual(report["net_correct_per_run"],
                         dict(all_fuse=-1.0, all_skip=1.0, admitted_fuse=0.0, admitted_skip=1.0))
        self.assertEqual(report["contrasts"]["combined_minus_filtering"], dict(estimate=1.0, ci95=[1.0, 1.0]))
        self.assertEqual(report["net_correct_by_policy_per_run"]["all"], dict(fuse=-1, veto=0, skip=1))
        self.assertAlmostEqual(report["combined_share_of_separate_gains_pct"], 100 * 2 / 3)
        filtered = report["policies"]["admitted_fuse"]
        self.assertEqual(filtered["coverage_pct"], 40)
        self.assertEqual(filtered["weighted_f1"], 75)
        self.assertEqual((filtered["repairs_per_run"], filtered["harms_per_run"]), (1, 1))
        self.assertEqual(report["contrasts"]["combined_minus_skipping"]["ci95"], [0, 0])
        self.assertAlmostEqual(report["wf1_contrasts"]["combined_minus_filtering"]["mean"], 100 * 8 / 9 - 75)
        self.assertEqual(analysis["agreement_gap_bonferroni"]["alpha"], .05 / 3)

    def test_step_permutations_preserve_or_break_the_admission_link(self):
        from ecra.consensus import alternative_filters_replay

        rows = [dict(vid="d", label=0, reference_prediction=0, llm_label=0,
                     prediction=int(admitted), gamma=.9 if admitted else .7, rho=.7,
                     base_logits=[1, 0], rel_logits=[0, 1], eta=.75 if admitted else .25)
                for admitted in (True, False) for _ in range(8)]
        report = alternative_filters_replay([rows], draws=10, step_permutations=100)
        across = report["ecra_permuted_across"]
        within = report["ecra_permuted_within"]
        self.assertEqual(within["delta_q_agree"], 100.0)
        self.assertEqual(across["permutations_per_checkpoint"], 100)
        self.assertLess(abs(across["delta_q_agree"]), 10.0)
        self.assertEqual(across["a_pct"], report["ecra"]["a_pct"])
        gap = report["learned_minus_permuted_across_delta_q_agree"]
        self.assertAlmostEqual(gap["estimate"], 100 - across["delta_q_agree"])
        self.assertEqual(gap["ci95"], [gap["estimate"], gap["estimate"]])

    def test_by_emotion_groups_undone_repairs_and_harms_by_gold(self):
        from ecra.consensus import agreement_skipping_by_emotion

        cases = [(0, 0, 1, 0, True), (1, 1, 0, 0, True), (0, 0, 1, 2, True),
                 (2, 2, 1, 2, True), (2, 2, 0, 2, False), (1, 0, 0, 0, True), (1, 1, 1, 1, False)]
        rows = [dict(reference_prediction=b, llm_label=l, prediction=f, label=y, admitted=a)
                for b, l, f, y, a in cases]
        result = agreement_skipping_by_emotion([rows, rows], ["happy", "excited", "neutral"], [(0, 1)])
        by_emotion = result["emotions"]
        self.assertEqual(by_emotion["happy"]["harms_to_partner_per_run"], 1)
        self.assertEqual(by_emotion["happy"]["repairs_given_up_per_run"], 1)
        self.assertEqual(by_emotion["neutral"]["harms_avoided_per_run"], 1)
        self.assertIsNone(by_emotion["neutral"]["confusable_partner"])
        self.assertEqual(result["all_emotions"], dict(
            repairs_given_up_per_run=1, harms_avoided_per_run=2, harms_to_partner_per_run=1,
            n_emotions=3, n_emotions_improved=2, n_emotions_declined=1,
        ))
        self.assertEqual(result["partner_flip_chance"], dict(
            all_harms=dict(observed_pct=50.0, uniform_chance_pct=25.0, class_prior_chance_pct=12.5),
            harms_with_partner=dict(observed_pct=100.0, uniform_chance_pct=50.0, class_prior_chance_pct=25.0),
        ))

    def test_corpus_filter_gaps_use_independent_cluster_draws_and_inverse_variance(self):
        from ecra.consensus import filter_replay_analysis, pooled_corpus_agreement_harm_gap

        def rows(admitted_harms, blocked_harms):
            return [
                dict(vid=f"d{i}", series=f"s{i}", label=0, reference_prediction=0,
                     prediction=harm, llm_label=0, gamma=gamma, rho=0.7, admitted=True)
                for gamma, harms in ((0.9, admitted_harms), (0.7, blocked_harms))
                for i, harm in enumerate(harms)
            ]

        a = rows([1, 1, 1, 0], [0, 1, 0, 0])
        b = rows([0, 0, 0, 1], [0, 0, 0, 0])
        corpora = {"IEMOCAP": ([a, a], "vid"), "MELD": ([a, a], "vid"), "M3ED": ([b, b], "series")}
        report = pooled_corpus_agreement_harm_gap(corpora, draws=500, seed=42)
        first = report["corpora"]["IEMOCAP"]
        key = "q on agreements, admitted - blocked"
        self.assertEqual(first["estimate_pp"], filter_replay_analysis([a, a], draws=10)["contrasts"][key]["estimate"])
        self.assertEqual(first["estimate_pp"], 50.0)
        self.assertEqual(first["n_clusters"], 4)
        self.assertEqual(first["n_seeds"], 2)
        self.assertEqual(report["corpora"]["M3ED"]["estimate_pp"], 25.0)
        self.assertNotEqual(first["bootstrap_variance_pp2"], report["corpora"]["MELD"]["bootstrap_variance_pp2"])
        entries = list(report["corpora"].values())
        expected = sum(e["estimate_pp"] / e["bootstrap_variance_pp2"] for e in entries)
        expected /= sum(1 / e["bootstrap_variance_pp2"] for e in entries)
        self.assertAlmostEqual(report["estimate_pp"], expected)
        single_seed = pooled_corpus_agreement_harm_gap({"IEMOCAP": ([a], "vid")}, draws=500, seed=42)
        self.assertEqual(first["bootstrap_variance_pp2"], single_seed["corpora"]["IEMOCAP"]["bootstrap_variance_pp2"])

    def test_mkfm_elicitation_keeps_external_predictions(self):
        from unittest.mock import patch

        from ecra.generation import generate_mkfm_labels

        example = dict(context="A: Hello", utterance="Great!", acs_text="They got good news.",
                       vid="d", label=0, reference_prediction=1, prediction=2)
        with patch("ecra.generation.load_generator", return_value=(None, None)), patch(
            "ecra.generation.respond", return_value=(["{\"label\": \"happy\", \"confidence\": 0.4}"], [False]),
        ) as respond_mock:
            rows = generate_mkfm_labels([example], small_config(), "cpu")
        self.assertEqual(rows, [dict(example, llm_label=0, valid=True, confidence=0.4)])
        prompt = respond_mock.call_args.args[2][0]["messages"][0]["content"]
        self.assertIn('the target utterance "Great!", and the generated commonsense description They got good news.', prompt)
        self.assertNotIn("reference_prediction", prompt)

    def test_matched_retraining_uses_the_intersection_and_pooled_counts(self):
        from ecra.consensus import matched_retraining_harm_rates

        replay = [dict(vid="d", turn_id=i, label=0, reference_prediction=0, llm_label=llm,
                       prediction=1, admitted=True, gamma=gamma, rho=.7)
                  for i, (llm, gamma) in enumerate(((0, .9), (1, .9), (0, .9), (0, .7), (1, .9)))]
        ecra = [dict(row, prediction=0) for row in replay]
        ecra[0]["admitted"] = False
        ecra[2]["reference_prediction"] = 1
        ecra[4]["prediction"] = 1
        report = matched_retraining_harm_rates([replay], [ecra[::-1]], draws=10)
        agree, disagree = (report["groups"][group] for group in ("agree", "disagree"))
        self.assertEqual(agree["count"], 0)
        self.assertIsNone(agree["ci95"])
        self.assertEqual(disagree["count"], 2)
        self.assertEqual(disagree["replay_harms"], 2)
        self.assertEqual(disagree["ecra_harms"], 1)
        self.assertEqual(disagree["delta_q_pp"], -50.0)
        self.assertEqual(disagree["ci95"], [-50.0, -50.0])
        self.assertEqual(report["replay_admitted"]["agree"]["total_ref_ok"], 2)

    def test_cross_corpus_uses_source_rates_and_target_agreement_accuracy(self):
        from ecra.consensus import cross_corpus_break_even

        def rows(right_pred, wrong_pred):
            return [dict(label=0, reference_prediction=b, llm_label=b, prediction=f, admitted=True)
                    for b, f in ((0, right_pred), (1, wrong_pred))]

        harmful, helpful = rows(1, 1), rows(0, 0)
        report = cross_corpus_break_even({"A": ([harmful], [helpful]), "B": ([helpful], [harmful])})
        self.assertEqual(report["B"]["observed_delta_acc"], 50.0)
        self.assertEqual(report["B"]["sources"]["A"],
                         dict(val_ceiling_pct=0.0, forecast_delta_acc=50.0, sign_correct=True))
        self.assertFalse(report["B"]["sources"]["B"]["sign_correct"])

    def test_weighted_f1_first_order_includes_wrong_to_wrong_changes(self):
        from ecra.consensus import weighted_f1_change_terms

        gold = np.array([0, 0, 1, 1, 2, 2])
        fused = np.array([0, 1, 1, 1, 2, 0])
        skipped = np.array([0, 0, 1, 1, 2, 1])
        result = weighted_f1_change_terms(gold, fused, skipped, 3)
        self.assertAlmostEqual(result["repair_pp"], 100 / 6 * (0.5 * 1.5 + 0.4 * 0.8))
        self.assertAlmostEqual(result["wrong_to_wrong_pp"], 100 / 6 * (0.5 * 0.5 - 0.4 * 0.8))
        self.assertEqual(result["harm_pp"], 0)

    def test_external_skip_scores_full_test_set(self):
        from ecra.consensus import evaluate_external_predictions

        agreement = dict(vid="a", label=0, reference_prediction=0, llm_label=0, prediction=1)
        invalid = dict(vid="b", label=0, reference_prediction=1, prediction=0, valid=False)
        report = evaluate_external_predictions([[agreement, invalid]], val_runs=[[agreement]], n_draws=10)
        self.assertAlmostEqual(report["default_wf1"], 100 * 2 / 3)
        self.assertEqual(report["skip_wf1"], 100.0)
        self.assertEqual(report["agreement_share_pct"], 50.0)
        self.assertEqual(report["skip_minus_default_ci"]["n_clusters"], 2)
        self.assertEqual(report["forecast_delta_acc"], 50.0)
        self.assertEqual(report["observed_delta_acc"], 50.0)

    def test_asr_features_replace_only_test_text_and_compute_corpus_wer(self):
        from ecra.data import replace_test_transcripts

        features = synthetic_features({"train": 2, "test": 2})
        features["utterance_ids"] = {"train": ["train1", "train2"], "test": ["test1", "test2"]}
        features["sentences"]["test"] = ["Hi there.", "I can't see you."]
        asr = dict(utterance_ids={"test": ["test1", "test2"]}, sentences={"test": ["hi", "I can see you"]},
                   text={"test": np.zeros_like(features["text"]["test"])})
        adjusted, wer = replace_test_transcripts(features, asr, ["test"])
        self.assertIs(adjusted["text"]["train"], features["text"]["train"])
        self.assertIs(adjusted["audio"], features["audio"])
        self.assertEqual(adjusted["sentences"]["test"], asr["sentences"]["test"])
        self.assertEqual(wer["word_errors"], 2)
        self.assertEqual(wer["reference_words"], 6)

    def test_oof_rebuilds_retrieval_and_calibration_per_fold(self):
        import argparse
        import tempfile
        from unittest.mock import patch

        from ecra.cache import read_jsonl, write_jsonl
        from ecra.cli import command_oof

        features = synthetic_features({f"d{i}": 3 for i in range(10)})
        train = [f"d{i}" for i in range(8)]
        splits = dict(train=train, val=["d8"], test=["d9"])
        seen = set()

        def generate(config, fold_work, device, generator):
            fold = json.loads((fold_work / "splits.json").read_text(encoding="utf-8"))
            records = read_jsonl(fold_work / "prompts.jsonl")
            seen.update(fold["test"])
            self.assertTrue(set(fold["train"]).isdisjoint(fold["test"]))
            for row in records:
                self.assertNotEqual(row["vid"], "d9")
                self.assertTrue(all(e["vid"] in fold["train"] for e in row["examples"]))
                row["response"] = json.dumps(dict(label=row["examples"][0]["label"], confidence=0.9))
            write_jsonl(fold_work / "raw_cache.jsonl", records)

        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            (work / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
            args = argparse.Namespace(work=work, name=None, base_only=False, seeds=[42], device="cpu")
            with patch("ecra.cli.load_features", return_value=features), patch("ecra.cli.generate_annotations", side_effect=generate):
                command_oof(args, dict(small_config(), epochs=1))
            rows = read_jsonl(work / "runs" / "42" / "oof_predictions.jsonl")
            for fold in (work / "runs" / "oof_folds").iterdir():
                cached = read_jsonl(fold / "cache.jsonl")
                self.assertTrue(all("confidence_oof" not in r for r in cached if r["split"] == "test"))
            self.assertEqual(seen, set(train))
            self.assertEqual({(r["vid"], r["turn_id"]) for r in rows}, {(vid, i) for vid in train for i in range(3)})
            self.assertEqual(len(rows), 24)

    def test_m3ed_visual_pca_is_fitted_on_training_dialogues(self):
        from ecra.data import prepare_m3ed_visual

        features = synthetic_features({"train": 6, "test": 3})
        features["series"] = {"train": "series1", "test": "series2"}
        config = dict(small_config(), dataset="M3ED", visual_dim=2)
        transformed = prepare_m3ed_visual(features, ["train"], config, require_raw=True)
        shifted = dict(features, visual=dict(features["visual"], test=features["visual"]["test"] + 100))
        adjusted = prepare_m3ed_visual(shifted, ["train"], config, require_raw=True)
        self.assertEqual(transformed["visual"]["test"].shape, (3, 2))
        np.testing.assert_array_equal(adjusted["visual"]["train"], transformed["visual"]["train"])

    def test_validation_threshold_can_admit_a_previously_rejected_turn(self):
        from ecra.engine import select_admission_thresholds

        row = dict(label=1, reference_prediction=0, prediction=0, unfiltered_prediction=1,
                   valid=True, admitted=False, rho=0.5, gamma=0.8)
        selected = select_admission_thresholds([row], rho_grid=(0.6, 0.5), gamma_grid=(0.8,))
        self.assertEqual(selected["delta_rho"], 0.5)
        self.assertEqual(selected["weighted_f1"], 100.0)

    def test_validation_thresholds_average_seed_f1(self):
        from ecra.engine import select_admission_thresholds

        row = dict(label=0, valid=True, admitted=False, rho=0.5, gamma=0.9)
        repair = dict(row, reference_prediction=1, prediction=1, unfiltered_prediction=0)
        harm = dict(row, reference_prediction=0, prediction=0, unfiltered_prediction=1)
        runs = [[repair], [harm] * 4]
        grid = dict(rho_grid=(0.6, 0.5), gamma_grid=(0.85,))
        self.assertEqual(select_admission_thresholds(runs, **grid)["delta_rho"], 0.6)
        runs[1] += [dict(harm, unfiltered_prediction=0)] * 2
        selected = select_admission_thresholds(runs, **grid)
        self.assertEqual(selected["delta_rho"], 0.5)
        self.assertEqual(selected["weighted_f1_by_seed"], [100.0, 50.0])
        self.assertEqual(select_admission_thresholds(runs[0] + runs[1], **grid)["delta_rho"], 0.6)

    def test_validation_breakeven_needs_the_requested_series(self):
        from ecra.consensus import validation_breakeven_ci

        rows = [dict(vid="d", label=0, reference_prediction=0, prediction=1, llm_label=0, admitted=True)]
        with self.assertRaisesRegex(ValueError, "Missing series"):
            validation_breakeven_ci([rows], cluster_key="series", draws=10)

    def test_filter_coverage_is_defined_over_turns_at_risk(self):
        from ecra.consensus import filter_replay_analysis

        rows = [dict(vid=str(i), label=0, reference_prediction=b, prediction=f, llm_label=0,
                     valid=True, gamma=gamma, rho=0.9)
                for i, (b, f, gamma) in enumerate(((1, 1, 0.99), (0, 0, 0.91), (0, 1, 0.81), (0, 0, 0.7)))]
        report = filter_replay_analysis([rows], coverages=(0.60,), draws=10)
        self.assertEqual(report["coverage"]["60%"]["q"], 50.0)

    def test_margin_quartile_resampling_keeps_seeds_of_a_cluster_paired(self):
        from ecra.consensus import pooled_margin_quartile_analysis

        common = dict(vid="d0", admitted=True, reference_prediction=0, reference_margin=0.1)
        rows = [dict(common, label=0, prediction=1, llm_label=0),
                dict(common, label=1, prediction=1, llm_label=1)]
        report = pooled_margin_quartile_analysis(
            [rows, rows], [[0.2, 0.4, 0.6]] * 2, draws=10, min_cell=1
        )
        first = report["quartiles"][0]
        self.assertEqual(first["standardized_joint"], dict(estimate=200.0, ci95=[200.0, 200.0]))
        self.assertEqual(first["combined_net_per_run"]["estimate"], 0.0)
        self.assertEqual(report["voa_per_run"], dict(estimate=1.0, ci95=[1.0, 1.0]))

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
                    retrieved_labels=[y, (y + 1) % n_classes, (y + 1) % n_classes, b, llm],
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
        cfg = dict(small_config(), backbone="sdt", freeze_backbone=True, dropout=0.5)
        model = ECRA(cfg)
        model.train(True)
        self.assertFalse(model.branches.training)
        self.assertFalse(model.projections.training)
        self.assertFalse(model.input_dropout.training)
        self.assertFalse(model.sdt_branch_gates.training)
        self.assertFalse(model.sdt_last_gate.training)
        self.assertFalse(model.classifier.training)
        self.assertTrue(model.psi.training)
        batch = synthetic_batch(cfg, seed=7)
        with torch.no_grad():
            train_reference = model(batch)["base_logits"]
            eval_reference = model.eval()(batch)["base_logits"]
        self.assertTrue(torch.equal(train_reference, eval_reference))

    def test_pcgnet_has_no_dead_parameters(self):
        cfg = dict(small_config(), backbone="pcgnet")
        model = ECRA(cfg).train()
        self.assertFalse(hasattr(model, "branches"))
        self.assertTrue(hasattr(model, "pcgnet_gru"))
        self.assertTrue(hasattr(model, "pcgnet_persona"))
        self.assertTrue(hasattr(model, "pcgnet_graph"))
        self.assertTrue(hasattr(model, "pcgnet_shift_head"))
        self.assertTrue(hasattr(model, "pcgnet_contrast_proj"))

        batch = synthetic_batch(cfg, lengths=(8, 6), admitted=True, seed=7)
        confusable = confusable_matrix([[0, 4]], model.classes, "cpu")
        out = model(batch)
        self.assertIn("pcgnet_shift_logits", out)
        loss, parts = total_loss(out, batch, cfg, confusable)
        self.assertIn("shift", parts)
        self.assertIn("shift_con", parts)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                if "persona.weight" not in name and "speaker.weight" not in name and "position.weight" not in name:
                    self.assertGreater(float(param.grad.abs().sum()), 0.0, name)

        # Strict causal & padding invariance for causal PCGNet
        model.eval()
        changed = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
        for mod in MODALITIES:
            changed[mod][0, 4:] += 5.0
        changed["speaker"][0, 4:] = 1 - changed["speaker"][0, 4:]
        changed["cognitive"][0, 4:] = 0.0
        with torch.no_grad():
            first = model(batch)
            second = model(changed)
        for key in ("h_base", "base_logits", "logits", "pcgnet_shift_logits"):
            self.assertTrue(torch.allclose(first[key][0, :4], second[key][0, :4], atol=1e-5), key)

        short = {k: (v[1:, :6] if torch.is_tensor(v) else v[1:]) for k, v in batch.items()}
        with torch.no_grad():
            alone = model(short)
        self.assertTrue(torch.allclose(first["logits"][1, :6], alone["logits"][0], atol=1e-5))

        model.set_backbone_frozen(True)
        self.assertFalse(any(p.requires_grad for p in model.pcgnet_graph.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.pcgnet_persona.parameters()))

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
        self.assertNotIn("Audio summary", no_av)
        self.assertNotIn("Visual summary", no_av)
        reord = make_messages(q, st, ex, "IEMOCAP", [[0, 4]], prompt_variant="reordered")[1]["content"]
        self.assertLess(reord.find("Top-5 retrieved training examples"), reord.find("Allowed labels"))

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

    def test_filter_replay_log_odds_and_coverage_sweep(self):
        import subprocess
        import sys
        import tempfile

        from ecra.consensus import filter_replay_analysis

        r1 = self._make_rich_rows(80, seed=21)
        r2 = self._make_rich_rows(80, seed=22)
        for rows in (r1, r2):
            for i, r in enumerate(rows):
                r["rho"] = 0.75 if i % 2 == 0 else 0.45
                r["gamma"] = 0.90 if i % 2 == 0 else 0.70
                r["reference_prediction"] = r["label"]
                r["llm_label"] = r["label"] if i % 3 != 0 else (r["label"] + 1) % 4
                r["agreement"] = r["reference_prediction"] == r["llm_label"]
                r["prediction"] = (r["label"] + 1) % 4 if (i % 7 == 0) else r["label"]

        rep = filter_replay_analysis([r1, r2], delta_gamma=0.85, delta_rho=0.60, draws=200, seed=42)
        self.assertEqual(rep["seeds"], 2)
        self.assertIn("q, admitted - all", rep["contrasts"])
        self.assertIn("share, admitted - all", rep["contrasts"])
        self.assertIn("q on agreements, admitted - blocked", rep["contrasts"])
        self.assertEqual(set(rep["coverage"].keys()), {"100%", "80%", "60%", "thresholds", "20%"})

        lo = rep["log_odds_decomposition"]
        self.assertAlmostEqual(
            lo["delta_selection"]["estimate"] + lo["delta_rate"]["estimate"],
            lo["delta_logit"]["estimate"],
            places=8,
        )
        self.assertAlmostEqual(
            math.exp(lo["delta_logit"]["estimate"]),
            lo["odds_multiplier"]["estimate"],
            places=8,
        )
        self.assertAlmostEqual(
            math.exp(lo["delta_selection"]["estimate"]),
            lo["selection_factor"]["estimate"],
            places=8,
        )

        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "all_records_xi"
            for sd, rows in ((42, r1), (43, r2)):
                d = run_dir / str(sd)
                d.mkdir(parents=True)
                (d / "test_predictions.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
                )
            out_file = Path(directory) / "out.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "filter_intervals.py"),
                    "--run-dir",
                    str(run_dir),
                    "--bootstrap-draws",
                    "100",
                    "--output",
                    str(out_file),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(out_file.exists())
            cli_rep = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertIn("log_odds_decomposition", cli_rep)
            self.assertIn("q, admitted - all", cli_rep["contrasts"])
            self.assertEqual(cli_rep["harm_rate_gap_decomposition"], rep["harm_rate_gap_decomposition"])

    def test_harm_rate_gap_decomposition_pools_only_valid_turns_at_risk(self):
        from ecra.consensus import filter_replay_analysis

        def rows_for_seed(counts):
            groups = [(0.90, 0), (0.90, 1), (0.70, 0), (0.70, 1)]
            rows = []
            for (gamma, llm_label), (count, harms) in zip(groups, counts):
                for i in range(count):
                    rows.append(dict(vid=f"d{len(rows) // 2}", label=0, reference_prediction=0,
                                     llm_label=llm_label, prediction=int(i < harms), valid=True, gamma=gamma, rho=0.75))
            rows.extend([
                dict(vid="d5", label=0, reference_prediction=0, llm_label=0, prediction=1,
                     valid=False, gamma=0.90, rho=0.75),
                dict(vid="d5", label=0, reference_prediction=1, llm_label=0, prediction=0,
                     valid=True, gamma=0.90, rho=0.75),
            ])
            return rows

        runs = [rows_for_seed([(7, 2), (1, 1), (1, 0), (1, 1)]),
                rows_for_seed([(1, 0), (1, 0), (1, 0), (7, 2)])]
        report = filter_replay_analysis(runs, draws=30, compute_wf1_contrasts=False)
        gap = report["harm_rate_gap_decomposition"]
        expected = dict(mix_pp=-18.75, agreement_risk_pp=12.5, disagreement_risk_pp=6.25,
                        overall_gap_pp=0.0, agreement_share_of_risk_increase_pct=100 * 2 / 3)
        for name, value in expected.items():
            self.assertAlmostEqual(gap[name], value)
        self.assertAlmostEqual(gap["overall_gap_pp"], report["contrasts"]["q, admitted - blocked"]["estimate"])
        self.assertAlmostEqual(report["expected_q_admitted"] - report["expected_q_blocked"], -12.0)

        no_admitted_disagreements = [[r for r in rows if r["gamma"] < 0.85 or r["llm_label"] == 0] for rows in runs]
        sparse_gap = filter_replay_analysis(no_admitted_disagreements, draws=30, compute_wf1_contrasts=False)[
            "harm_rate_gap_decomposition"
        ]
        self.assertIsNone(sparse_gap["mix_pp"])
        self.assertIsNone(sparse_gap["disagreement_risk_pp"])
        self.assertIsNotNone(sparse_gap["overall_gap_pp"])

    def test_predict_share_from_llm_accuracy_matches_table2(self):
        from ecra.consensus import predict_share_from_llm_accuracy

        iem = predict_share_from_llm_accuracy([78.4, 79.9, 82.1, 86.4], 75.8, 60.9)
        for got, exp in zip(iem["predicted_shares_pct"], [64.3, 66.4, 69.5, 75.9]):
            self.assertAlmostEqual(got, exp, delta=0.1)

        meld = predict_share_from_llm_accuracy([78.1, 79.8, 81.8, 85.6], 76.2, 58.6)
        for got, exp in zip(meld["predicted_shares_pct"], [61.2, 63.6, 66.5, 72.4]):
            self.assertAlmostEqual(got, exp, delta=0.1)

    def test_joint_degradation_sweep_and_10_draws(self):
        from ecra.consensus import odds_and_lambda, recognizer_degradation_sweep

        va = self._make_rich_rows(40, seed=31)
        te = self._make_rich_rows(60, seed=32)
        ol = odds_and_lambda(va)
        retrieved = {
            (r["vid"], r["turn_id"]): [(r["label"] + 1) % 4] * 3 + [(r["label"] + 2) % 4] * 2
            for r in te + va
        }
        sw = recognizer_degradation_sweep(
            te,
            ol["agree"],
            val_rows=va,
            retrieved_labels=retrieved,
        )
        self.assertEqual(sw["total_levels"], 5)
        self.assertEqual(sw["n_draws"], 10)
        self.assertEqual(sw["perturbation_seeds"], list(range(2026, 2036)))
        self.assertEqual(sw["levels"][0]["noise_scale"], 0.0)
        self.assertEqual(sw["levels"][0]["corruption_rate"], 0.0)
        self.assertEqual(sw["levels"][0]["obs_delta_acc_sd"], 0.0)
        self.assertEqual(sw["levels"][4]["noise_scale"], 2.0)
        self.assertEqual(sw["levels"][4]["corruption_rate"], 0.50)
        for lvl in sw["levels"]:
            for key in (
                "agree_count",
                "wrong_agreements",
                "repairs",
                "harms",
                "obs_delta_acc_sd",
                "p_val",
                "val_pred_delta_acc",
            ):
                self.assertIn(key, lvl)

    def test_combined_degradation_report_excludes_clean_levels(self):
        from ecra.cli import combine_degradation_reports

        def sweep(corpus, mode):
            levels = [
                dict(level=f"L{i}", noise_scale=noise, corruption_rate=rate, p=100 - 4 * i, obs_delta_wf1=3.5 - i,
                     val_pred_delta_acc=-0.08 if (corpus, mode, i) ==
                     ("IEMOCAP", "checkpoint_full", 3) else 0.12, obs_delta_acc=0.10)
                for i, (noise, rate) in enumerate(zip([0, .5, 1, 1.5, 2], [0, .1, .2, .35, .5]), 1)
            ]
            return dict(dataset=corpus, recompute_mode=mode, seeds=[42, 43],
                        perturbation_seeds=list(range(2026, 2036)), levels=levels,
                        corruption_target="non_gold", val_ceiling_pct=88.2, p_cross_pct=81.1)

        inputs = {corpus: [sweep(corpus, mode) for mode in ("logit_gate_only", "checkpoint_full")]
                  for corpus in ("IEMOCAP", "MELD")}
        report = combine_degradation_reports(inputs)
        self.assertEqual(report["n_conditions"], 16)
        self.assertEqual(report["n_sign_correct"], 15)
        fixed = report["corpora"]["IEMOCAP"]["logit_gate_only"]
        self.assertEqual(fixed["p_cross_pct"], 86.0)
        self.assertIsNone(fixed["p_cross_acc_pct"])
        errors = [row for row in report["conditions"] if row["sign_correct"] is False]
        self.assertEqual([(row["level"], row["wrong_choice_cost_acc_pp"]) for row in errors], [("L3", 0.1)])
        inputs["MELD"][1]["corruption_target"] = "non_cached"
        with self.assertRaises(ValueError):
            combine_degradation_reports(inputs)

    def test_degradation_crossings_and_no_gold_forecast_use_paper_metrics(self):
        from ecra.cli import combine_degradation_reports
        from ecra.consensus import degradation_crossing_pct

        levels = [dict(p=90.6, obs_delta_acc=0.18, obs_delta_wf1=0.23),
                  dict(p=84.4, obs_delta_acc=-0.06, obs_delta_wf1=-0.03)]
        self.assertAlmostEqual(degradation_crossing_pct(levels), 85.11538, places=5)
        self.assertAlmostEqual(degradation_crossing_pct(levels, "obs_delta_acc"), 85.95, places=5)

        def sweep(corpus, mode="logit_gate_only", target="non_gold", keep_noise=True, keep_cache=True):
            rows = []
            for i, (noise, rate) in enumerate(zip([0, .5, 1, 1.5, 2], [0, .1, .2, .35, .5]), 1):
                forecast = -0.08 if corpus == "IEMOCAP" and target == "non_cached" and i == 3 else 0.12
                rows.append(dict(level=f"L{i}", noise_scale=noise if keep_noise else 0, p=100 - 4 * i,
                                 corruption_rate=rate if keep_cache else 0,
                                 obs_delta_acc=0.10, val_pred_delta_acc=0.95 if i == 1 else forecast,
                                 obs_delta_wf1=0.1 - (i - 1) * 0.03))
            return dict(dataset=corpus, recompute_mode=mode, seeds=[42], perturbation_seeds=[2026],
                        corruption_target=target, val_ceiling_pct=88.2, levels=rows)

        corpora = ("IEMOCAP", "MELD")
        joint = {name: [sweep(name), sweep(name, "checkpoint_full")] for name in corpora}
        controls = {name: dict(recognizer_only=sweep(name, keep_cache=False), cache_only=sweep(name, keep_noise=False),
                               no_gold=sweep(name, target="non_cached"),
                               no_gold_layer_rerun=sweep(name, "checkpoint_full", "non_cached")) for name in corpora}
        report = combine_degradation_reports(joint, controls)
        self.assertEqual(report["n_conditions"], 16)
        self.assertEqual(report["no_gold_layer_rerun_forecast"],
                         dict(n_conditions=8, n_forecast_available=8, n_sign_correct=7))
        rerun = report["controls"]["IEMOCAP"]["no_gold_layer_rerun"]
        forecast = rerun["degraded_validation_forecast"]
        self.assertAlmostEqual(forecast["mae_pp"], 0.06)
        self.assertEqual(forecast["wrong_sign_levels"], ["L3"])

    def test_fixed_layer_cache_only_sweep_preserves_fused_predictions(self):
        from ecra.consensus import odds_and_lambda, recognizer_degradation_sweep

        val = self._make_rich_rows(40, seed=31)
        test = self._make_rich_rows(60, seed=32)
        stats = odds_and_lambda(val)["agree"]
        kwargs = dict(noise_scales=(0, 0), corruption_rates=(0, 1), val_rows=val,
                      corruption_target="non_cached", perturbation_seeds=(2026,),
                      return_draw_predictions=True)
        sweep = recognizer_degradation_sweep(test, stats, **kwargs)
        clean = sweep["draw_predictions"]["L1"][0][1]
        self.assertEqual(sweep["draw_predictions"]["L2"][0][1], clean)
        self.assertNotEqual(sweep["levels"][0]["agree_count"], sweep["levels"][1]["agree_count"])
        relabeled = [dict(row, label=(row["label"] + 1) % 4) for row in test]
        rerun = recognizer_degradation_sweep(relabeled, stats, **kwargs)
        self.assertEqual([r["pred_delta_acc"] for r in sweep["levels"]],
                         [r["pred_delta_acc"] for r in rerun["levels"]])

    def test_conditional_calibration_same_secra_and_brier_bound(self):
        from ecra.consensus import conditional_calibration_audit

        tr = self._make_rich_rows(80, seed=41)
        te = self._make_rich_rows(80, seed=42)
        cc = conditional_calibration_audit(tr, te, n_splits=5, seed=42, delta_gamma=0.85)
        self.assertEqual(cc["recalibration_source"], "test_admitted")
        recal = cc["recalibration_5fold"]
        for key in ("raw_gamma", "gamma_only", "gamma_plus_agree", "full"):
            self.assertIn(key, recal)
        raw = recal["raw_gamma"]
        self.assertGreaterEqual(raw["brier_disagree"], raw["brier_disagree_lower_bound"] - 1e-12)
        self.assertAlmostEqual(
            raw["brier_disagree"], cc["gap_decomposition"]["raw_brier_disagree"], places=10
        )

    def test_multiseed_bootstrap_series_tests_and_selection_diagnostics(self):
        from ecra.consensus import (
            disagreement_selection_diagnostics,
            paired_multiseed_cluster_bootstrap_wf1_diff,
            series_exact_tests,
        )

        r1 = self._make_rich_rows(60, seed=51)
        r2 = self._make_rich_rows(60, seed=52)
        skip_runs = [
            [
                dict(
                    r,
                    prediction=(
                        r["prediction"]
                        if (r["admitted"] and not r["agreement"])
                        else r["reference_prediction"]
                    ),
                )
                for r in rows
            ]
            for rows in (r1, r2)
        ]
        def_preds = [[r["prediction"] for r in rows] for rows in (r1, r2)]

        ci = paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs, def_preds, cluster_key="series", n_draws=200, seed=42
        )
        self.assertEqual(ci["n_seeds"], 2)
        self.assertLessEqual(ci["ci_low"], ci["ci_high"])

        st = series_exact_tests(skip_runs, def_preds, cluster_key="series")
        self.assertEqual(st["n_series"], 5)
        self.assertEqual(st["series_by_size"], sorted(
            st["series_turn_counts"], key=lambda sid: (st["series_turn_counts"][sid], sid)
        ))
        self.assertAlmostEqual(
            sum(st["per_series_predictions_changed_per_run"].values()),
            sum(row["prediction"] != pred for rows, preds in zip(skip_runs, def_preds)
                for row, pred in zip(rows, preds)) / len(skip_runs),
        )
        self.assertTrue(0.0 <= st["sign_flip_pvalue"] <= 1.0)
        self.assertTrue(0.0 <= st["sign_test_pvalue"] <= 1.0)
        self.assertIsNotNone(st["leave_one_out_min"])

        ds = disagreement_selection_diagnostics(r1)
        self.assertGreaterEqual(ds["two_label_oracle_gain_acc"], ds["ecra_dis_gain_acc"] - 1e-9)
        self.assertTrue(0.0 <= ds["repairs_adopting_llm_pct"] <= 100.0)

    def test_appraisal_hint_permutation_and_disjoint_bank_support(self):
        from ecra.cache import recompute_support_with_bank, split_training_halves
        from ecra.engine import evaluate_appraisal_hint_permutation

        cfg = small_config()
        lengths = {f"d{i}": 6 for i in range(6)}
        features = synthetic_features(lengths)
        cache = {
            vid: dict(
                cognitive=synthetic_batch(cfg, lengths=(length,), seed=int(vid[1:]))["cognitive"][0],
                valid=torch.ones(length),
            )
            for vid, length in lengths.items()
        }
        orig_clone = {v: cache[v]["cognitive"].clone() for v in cache}
        model = ECRA(cfg).eval()
        res = evaluate_appraisal_hint_permutation(
            model, features, list(lengths.keys()), cfg, cache, "cpu", n_permutations=4, seed=42
        )
        self.assertEqual(res["n_permutations"], 4)
        self.assertEqual(len(res["per_permutation_harm_rates"]), 4)
        for v in cache:
            self.assertTrue(torch.equal(cache[v]["cognitive"], orig_clone[v]))

        h1, h2 = split_training_halves(list(lengths.keys()), seed=42)
        self.assertEqual(len(set(h1) & set(h2)), 0)
        self.assertEqual(set(h1) | set(h2), set(lengths.keys()))

        ret2 = DualCueRetrieval(features, h2, cfg)
        recs = [
            dict(vid="d0", turn_id=0, valid=True, label="happy", confidence=0.9, support=[0, 0, 0, 0])
        ]
        updated = recompute_support_with_bank(recs, ret2)
        self.assertEqual(len(updated[0]["support"]), 4)
        self.assertTrue(all(ex["vid"] in h2 for ex in updated[0]["examples"]))
        self.assertEqual(updated[0]["label"], "happy")

    def test_cli_replay_filter_replay_and_sweep_end_to_end(self):
        import argparse
        import tempfile

        from ecra.cli import command_filter_replay, command_replay, command_sweep

        cfg = small_config()
        r1 = self._make_rich_rows(60, seed=61)
        r2 = self._make_rich_rows(60, seed=62)
        va1 = self._make_rich_rows(40, seed=63)
        va2 = self._make_rich_rows(40, seed=64)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            for sd, tr_r, va_r, te_r in ((42, r1, va1, r1), (43, r2, va2, r2)):
                d = work / "runs" / str(sd)
                d.mkdir(parents=True)
                (d / "oof_predictions.jsonl").write_text(
                    "".join(json.dumps(x) + "\n" for x in tr_r), encoding="utf-8"
                )
                (d / "val_predictions.jsonl").write_text(
                    "".join(json.dumps(x) + "\n" for x in va_r), encoding="utf-8"
                )
                (d / "test_predictions.jsonl").write_text(
                    "".join(json.dumps(x) + "\n" for x in te_r), encoding="utf-8"
                )

            args_rep = argparse.Namespace(
                work=directory,
                name="runs",
                base_only=False,
                cluster_key="series",
                bootstrap_draws=50,
            )
            command_replay(args_rep, cfg)
            agg = json.loads((work / "runs" / "replay_aggregate.json").read_text(encoding="utf-8"))
            self.assertIn("skip_minus_ecra", agg["paired_contrasts"])
            self.assertIn("gate_c_minus_b", agg["paired_contrasts"])
            self.assertIn("skip_minus_mlp_router_full", agg["paired_contrasts"])
            self.assertIn("series_exact_tests", agg)

            args_fr = argparse.Namespace(
                work=directory,
                name="runs",
                base_only=False,
                cluster_key="vid",
                bootstrap_draws=50,
                output=None,
            )
            command_filter_replay(args_fr, cfg)
            fr = json.loads((work / "runs" / "filter_replay.json").read_text(encoding="utf-8"))
            self.assertIn("log_odds_decomposition", fr)

            args_sw = argparse.Namespace(
                work=directory,
                name="runs",
                base_only=False,
                cache_file=None,
                cluster_key="vid",
                bootstrap_draws=50,
                noise_scales=[0.0, 1.0, 2.0],
                corruption_rates=[0.0, 0.20, 0.50],
                perturbation_seeds=[2026, 2027],
            )
            predictions = work / "runs" / "42" / "test_predictions.jsonl"
            with_evidence = predictions.read_text(encoding="utf-8")
            without_evidence = [{key: value for key, value in row.items() if key != "retrieved_labels"} for row in r1]
            predictions.write_text("".join(json.dumps(row) + "\n" for row in without_evidence), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing retrieved labels"):
                command_sweep(args_sw, cfg)
            predictions.write_text(with_evidence, encoding="utf-8")
            command_sweep(args_sw, cfg)
            sw = json.loads((work / "runs" / "crossover_sweep.json").read_text(encoding="utf-8"))
            self.assertIn("per_seed", sw)
            self.assertIn("summary", sw)
            self.assertEqual(len(sw["summary"]["levels"]), 3)
            self.assertIn("obs_delta_wf1_ci95", sw["summary"]["levels"][0])
            risk = sw["summary"]["levels"][0]["validation_policy_risk"]
            for name in ("forecast", "direct_acc", "direct_wf1"):
                self.assertIn("expected_loss_wf1_pp", risk[name])

    def test_readme_matches_paper_title_and_artifacts(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(
            "When Reliable LLM Annotations Lead to Harmful Fusion in Multimodal Emotion Recognition",
            readme,
        )
        for token in (
            "filter-replay",
            "permute-fields",
            "recompute-support",
            "filter_intervals.py",
            "run_heldout.sh",
            "replay-step-table",
            "benchmark.py",
            "Table 25",
            "psutil",
        ):
            self.assertIn(token, readme)

    def test_final_paper_metrics_and_shell_scripts(self):
        import argparse
        import tempfile

        from ecra.cache import EXAMPLE_FIELDS, recompute_support_with_bank
        from ecra.cli import command_replay, command_sweep, command_summarize_safeguards
        from ecra.consensus import (
            filter_replay_analysis,
            pooled_margin_quartile_analysis,
            replay_policies,
            validation_check_error_bound,
        )
        from ecra.engine import evaluate_appraisal_hint_permutation

        # 1. Appendix C exact validation check error probabilities using pooled validation ratios (Table 9: 16/19, 28/32, 57/67 -> 12.0/2.9/0.1%)
        self.assertAlmostEqual(100 * validation_check_error_bound(4, 16 / 19)["exact_prob"], 12.0, delta=0.05)
        self.assertAlmostEqual(100 * validation_check_error_bound(6, 28 / 32)["exact_prob"], 2.9, delta=0.05)
        self.assertAlmostEqual(100 * validation_check_error_bound(13, 57 / 67)["exact_prob"], 0.12, delta=0.02)

        # 2. Filter replay exposes repair-kept, harm-avoided, and admitted-at-risk shares by group
        r1 = self._make_rich_rows(60, seed=91)
        r2 = self._make_rich_rows(60, seed=92)
        for rows in (r1, r2):
            for i, r in enumerate(rows):
                r["rho"] = 0.75 if i % 2 == 0 else 0.45
                r["gamma"] = 0.90 if i % 2 == 0 else 0.70
        fr = filter_replay_analysis([r1, r2], draws=50, seed=42)
        for key in (
            "avoided_harms_agree_pct",
            "avoided_harms_disagree_pct",
            "repairs_kept_pct",
            "repairs_kept_agree_pct",
            "repairs_kept_disagree_pct",
            "admitted_at_risk_agree_pct",
            "admitted_at_risk_disagree_pct",
        ):
            self.assertIn(key, fr)

        # 3. Skip high margins exposes undone/kept repair and harm counts
        pol = replay_policies(r1)
        shm = pol["skip_high_margins"]
        for key in ("undone_repairs", "undone_harms", "repairs_kept", "harms_kept"):
            self.assertIn(key, shm)
            self.assertGreaterEqual(shm[key], 0)

        # 4. Pooled margin quartile analysis exposes unstandardized contrast, overlap %, and Q1-Q2 shares
        cuts = [np.quantile([r["reference_margin"] for r in r1], [0.25, 0.50, 0.75]).tolist()] * 2
        pmq = pooled_margin_quartile_analysis([r1, r2], cuts, draws=50, seed=42, min_cell=1)
        self.assertIn("unstandardized_dis_minus_agree", pmq)
        self.assertTrue(0.0 <= pmq["joint_overlap_pct"] <= 100.0)
        self.assertIn("q1_q2_share_of_agree_net_loss_pct", pmq)
        self.assertIn("q1_q2_share_of_disagree_net_gain_pct", pmq)

        # 5. command_replay exposes Table 13 skip_minus_full_gate, Appendix D skip_minus_gamma_threshold,
        #    Table 17 per-emotion CIs, validation-only theta_val, and all pooled diagnostic summaries;
        #    command_sweep exposes sign_correct, wrong_sign_levels, and max_validation_policy_risk
        cfg = small_config()
        va1 = self._make_rich_rows(40, seed=93)
        va2 = self._make_rich_rows(40, seed=94)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            for sd, tr_r, va_r, te_r in ((42, r1, va1, r1), (43, r2, va2, r2)):
                d = work / "runs" / str(sd)
                d.mkdir(parents=True)
                (d / "oof_predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in tr_r), encoding="utf-8")
                (d / "val_predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in va_r), encoding="utf-8")
                (d / "test_predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in te_r), encoding="utf-8")
            command_replay(
                argparse.Namespace(work=directory, name="runs", base_only=False, cluster_key="vid", bootstrap_draws=50),
                cfg,
            )
            agg = json.loads((work / "runs" / "replay_aggregate.json").read_text(encoding="utf-8"))
            self.assertIn("skip_minus_full_gate", agg["paired_contrasts"])
            self.assertIn("skip_minus_gamma_threshold", agg["paired_contrasts"])
            for key in (
                "random_skip_expected",
                "midpoint_decomposition",
                "breaking_condition_pooled",
                "disagreement_selection_pooled",
                "skip_high_margins_undone",
                "policy_means",
                "conditional_calibration_mean",
                "matched_rate_adoption_mean",
                "validation_check_error",
            ):
                self.assertIn(key, agg)
            command_sweep(
                argparse.Namespace(
                    work=directory, name="runs", base_only=False, cache_file=None,
                    cluster_key="vid", bootstrap_draws=50, noise_scales=[0.0, 1.0],
                    corruption_rates=[0.0, 0.2], perturbation_seeds=[2026],
                    corruption_target="non_gold", recompute_mode="logit", output=None, device="cpu",
                ),
                cfg,
            )
            sw = json.loads((work / "runs" / "crossover_sweep.json").read_text(encoding="utf-8"))
            self.assertIn("sign_correct", sw["summary"])
            self.assertIn("wrong_sign_levels", sw["summary"])

        # 6. recompute_support_with_bank writes schema-compliant example fields only
        lengths = {f"d{i}": 4 for i in range(4)}
        features = synthetic_features(lengths)
        ret = DualCueRetrieval(features, ["d1", "d2", "d3"], cfg)
        updated = recompute_support_with_bank(
            [dict(vid="d0", turn_id=0, valid=True, label="happy", confidence=0.9, support=[0, 0, 0, 0])],
            ret,
        )
        self.assertEqual(set(updated[0]["examples"][0].keys()), set(EXAMPLE_FIELDS))

        # 7. evaluate_appraisal_hint_permutation reports pooled numerator/denominator counts
        cache = {
            vid: dict(
                cognitive=synthetic_batch(cfg, lengths=(n,), admitted=True, seed=int(vid[1:]))["cognitive"][0],
                valid=torch.ones(n),
            )
            for vid, n in lengths.items()
        }
        perm = evaluate_appraisal_hint_permutation(
            ECRA(cfg).eval(), features, list(lengths), cfg, cache, "cpu", n_permutations=3, seed=42
        )
        self.assertEqual(perm["total_correct_agreement_evals"], 3 * perm["agree_correct_count"])
        self.assertIn("total_added_harms", perm)

        # 8. run_heldout.sh guards empty GENERATOR_ARGS under set -u
        heldout_sh = (ROOT / "scripts" / "run_heldout.sh").read_text(encoding="utf-8")
        self.assertIn('${GENERATOR_ARGS[@]+"${GENERATOR_ARGS[@]}"}', heldout_sh)

    def test_heldout_session_summary_uses_four_policy_folds_and_five_baseline_folds(self):
        import argparse
        import tempfile

        from ecra.cache import write_jsonl
        from ecra.cli import command_summarize_heldout

        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            for session in (f"Ses{i:02d}" for i in range(1, 6)):
                rows = [
                    dict(vid=f"{session}F_demo", turn_id=i, label=0,
                         prediction=pred, reference_prediction=0, llm_label=llm,
                         reference_margin=margin, admitted=True)
                    for i, (pred, llm, margin) in enumerate(((1, 0, 0.1), (0, 1, 0.2)))
                ]
                for run, records in (("runs", rows), ("base_runs", list(reversed(rows)))):
                    path = work / session / run / "42" / "test_predictions.jsonl"
                    path.parent.mkdir(parents=True)
                    write_jsonl(path, records)
            args = argparse.Namespace(work=root, seeds=[42], bootstrap_draws=8, output=None)
            command_summarize_heldout(args, small_config())
            report = json.loads((work / "heldout_sessions.json").read_text(encoding="utf-8"))
            self.assertEqual(report["ecra_minus_standalone_sdt"]["n_sessions"], 5)
            self.assertEqual(report["ecra_minus_standalone_sdt"]["mean"], 0.0)
            self.assertEqual(report["skip_agreements_minus_ecra"]["n_sessions"], 4)
            self.assertGreater(report["skip_agreements_minus_ecra"]["mean"], 0.0)
            self.assertEqual(report["skip_high_margins_minus_ecra"]["mean"], 0.0)
            wrong_fold = work / "Ses01/base_runs/42/test_predictions.jsonl"
            write_jsonl(wrong_fold, rows)
            with self.assertRaisesRegex(ValueError, "same labeled turns"):
                command_summarize_heldout(args, small_config())

    def test_safeguard_summary_separates_retrained_variants_and_matches_labels(self):
        import argparse
        import tempfile

        from ecra.cache import write_jsonl
        from ecra.cli import command_summarize_safeguards

        rows = [
            dict(vid="d", turn_id=0, label=0, reference_prediction=0, llm_label=0,
                 prediction=1, valid=True, admitted=True, gamma=.9, rho=.7),
            dict(vid="d", turn_id=1, label=0, reference_prediction=0, llm_label=1,
                 prediction=1, valid=True, admitted=True, gamma=.9, rho=.7),
        ]
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            for name in ("ablations/all_records_xi", "ablations/all_records_tau_xi",
                         "ablations/no_trust_scaling", "runs"):
                path = work / name / "42" / "test_predictions.jsonl"
                path.parent.mkdir(parents=True)
                records = [dict(rows[1], prediction=0, admitted=False), rows[0]] if name == "runs" else rows
                write_jsonl(path, records)
            args = argparse.Namespace(work=root, name=None, seeds=[42], output=None)
            command_summarize_safeguards(args, small_config())
            report = json.loads((work / "safeguard_summary.json").read_text(encoding="utf-8"))
            stats = report["separately_trained"]
            self.assertEqual(stats["unfiltered"]["consensus_breaking_share_pct"], 50.0)
            self.assertEqual(stats["ecra"]["consensus_breaking_share_pct"], 100.0)
            self.assertEqual(stats["ecra"]["harms_per_run"], 1.0)
            self.assertEqual(stats["ecra"]["net_correct_by_policy_per_run"], dict(fuse=-1, veto=-1, skip=0))
            self.assertEqual(report["matched_retraining"]["groups"]["agree"]["count"], 1)
            self.assertEqual(report["matched_retraining"]["groups"]["disagree"]["count"], 0)
            write_jsonl(path, [dict(rows[0], label=1), rows[1]])
            with self.assertRaisesRegex(ValueError, "different labeled test turns"):
                command_summarize_safeguards(args, small_config())

    def test_series_bootstrap_requires_series_ids(self):
        from ecra.consensus import filter_replay_analysis

        rows = self._make_rich_rows(20)
        for row in rows:
            row.pop("series", None)
        with self.assertRaisesRegex(ValueError, "Missing series"):
            filter_replay_analysis([rows], cluster_key="series")

    def test_tables_8_9_10_11_analyses(self):
        from ecra.consensus import (
            alternative_filters_replay,
            filter_replay_analysis,
            odds_and_lambda,
            recognizer_degradation_sweep,
            validation_breakeven_ci,
        )

        r1 = self._make_rich_rows(80, seed=71)
        r2 = self._make_rich_rows(80, seed=72)
        for rows in (r1, r2):
            for i, r in enumerate(rows):
                r["rho"] = 0.75 if i % 2 == 0 else 0.45
                r["gamma"] = 0.90 if i % 2 == 0 else 0.70
                r["self_consistency"] = 0.8 if i % 2 == 0 else 0.4

        fr = filter_replay_analysis([r1, r2], delta_gamma=0.85, delta_rho=0.60, draws=100, seed=42)
        for split in ("all", "admitted", "blocked"):
            pr = fr["per_run"][split]
            self.assertAlmostEqual(pr["B_agree"] + pr["B_disagree"], pr["B_total"], places=4)
            self.assertAlmostEqual(pr["B_total"] - pr["H_total"], pr["net"], places=3)
        self.assertAlmostEqual(
            fr["per_run"]["admitted"]["B_total"] + fr["per_run"]["blocked"]["B_total"],
            fr["per_run"]["all"]["B_total"],
            places=4,
        )

        af = alternative_filters_replay([r1, r2], delta_gamma=0.85, delta_rho=0.60, draws=100, seed=42)
        for key in ("none", "ecra", "confidence_only", "support_only", "self_consistency", "ecra_constant_step"):
            self.assertIn(key, af)
            self.assertIn("a_pct", af[key])
            self.assertIn("share_pct", af[key])
        self.assertAlmostEqual(af["ecra"]["a_pct"], af["ecra_constant_step"]["a_pct"], places=8)
        self.assertAlmostEqual(
            af["learned_minus_mean_step_delta_q_agree"]["estimate"],
            af["ecra"]["delta_q_agree"] - af["ecra_constant_step"]["delta_q_agree"],
        )
        for step in ("0.25", "0.50", "0.75"):
            self.assertEqual(af[f"ecra_step_{step}"]["step"], float(step))
            self.assertEqual(af[f"ecra_step_{step}"]["a_pct"], af["ecra"]["a_pct"])

        vb = validation_breakeven_ci([r1, r2], cluster_key="vid", draws=200, seed=42)
        self.assertIsNotNone(vb)
        self.assertEqual(vb["n_seeds"], 2)
        self.assertLessEqual(vb["ci95"][0], vb["ci95"][1])

        ol = odds_and_lambda(r1)
        retrieved = {
            (r["vid"], r["turn_id"]): [(r["llm_label"] + 1) % 4] * 3 + [r["llm_label"]] * 2
            for r in r1
        }
        sw_ng = recognizer_degradation_sweep(
            r1,
            ol["agree"],
            noise_scales=(0.0, 2.0),
            corruption_rates=(0.0, 0.5),
            perturbation_seeds=(2026, 2027),
            retrieved_labels=retrieved,
            corruption_target="non_cached",
        )
        self.assertEqual(sw_ng["corruption_target"], "non_cached")
        self.assertEqual(sw_ng["total_levels"], 2)

    def test_w1_checkpoint_degradation_sweep_recomputes_fusion(self):
        from ecra.consensus import pooled_break_even_stats
        from ecra.engine import evaluate_checkpoint_degradation_sweep

        torch.manual_seed(17)
        cfg = dict(small_config(), support_threshold=0.7)
        lengths = {f"d{i}": 5 for i in range(4)}
        features = synthetic_features(lengths)
        cache = {
            vid: dict(
                cognitive=synthetic_batch(cfg, lengths=(length,), admitted=True, seed=int(vid[1:]))[
                    "cognitive"
                ][0],
                valid=torch.ones(length),
            )
            for vid, length in lengths.items()
        }
        model = ECRA(cfg).eval()
        # Amplify step so cache corruption visibly shifts fused logits and predictions
        with torch.no_grad():
            model.theta_eta.fill_(4.0)
            model.step_gate.bias.fill_(4.0)
            model.theta_rho.copy_(torch.tensor([-10.0, -10.0, -10.0, 10.0]))
        for record in cache.values():
            record["cognitive"][:, model.classes + 11] = 0.9

        retrieved = {
            (vid, t): [(int(features["labels"][vid][t]) + 1) % 6] * 3
            + [(int(features["labels"][vid][t]) + 2) % 6] * 2
            for vid, n in lengths.items()
            for t in range(n)
        }
        val_ag = dict(count=10.0, repairs=1.0, harms=3.0, ref_acc=90.0, repair_rate=20.0, harm_rate=3.0, ceiling=86.95)

        # Cache-only corruption (noise_scale=0.0, corr_rate=1.0) MUST recompute rel_logits, eta, and final logits
        sw_cache_only, clean_rows = evaluate_checkpoint_degradation_sweep(
            model,
            features,
            ["d2", "d3"],
            val_ag,
            cfg,
            cache,
            "cpu",
            val_vids=["d0", "d1"],
            noise_scales=(0.0, 0.0),
            corruption_rates=(0.0, 1.0),
            perturbation_seeds=(2026,),
            retrieved_labels=retrieved,
            corruption_target="non_gold",
            return_draw_predictions=True,
        )
        self.assertEqual(sw_cache_only["recompute_mode"], "checkpoint_full")
        clean_preds = [r["prediction"] for r in clean_rows]
        l1_def_preds = sw_cache_only["draw_predictions"]["L1"][0][1]
        l2_def_preds = sw_cache_only["draw_predictions"]["L2"][0][1]
        # Clean L1 matches exact model forward pass
        self.assertEqual(l1_def_preds, clean_preds)
        self.assertEqual(sw_cache_only["levels"][0]["admitted_count"], 10)
        self.assertEqual(sw_cache_only["levels"][0]["val_admitted_count"], 10)
        self.assertEqual(sw_cache_only["levels"][1]["admitted_count"], 0)
        self.assertEqual(sw_cache_only["levels"][1]["val_admitted_count"], 0)
        self.assertIsNone(sw_cache_only["levels"][1]["p_val"])
        self.assertEqual(l2_def_preds, [r["reference_prediction"] for r in clean_rows])

        # Verify fuse_from_encoded genuinely changes rel_logits and logits when cache label is corrupted
        batch = synthetic_batch(cfg, lengths=(5, 5), admitted=True, seed=99)
        with torch.no_grad():
            states, stacked, mu, h_base, _ = model.encode_with_aux(batch)
            base_z = model.classifier(h_base)
            clean_f = model.fuse_from_encoded(
                states, stacked, h_base, base_z, batch["cognitive"], batch["valid"]
            )
            cog_corr = batch["cognitive"].clone()
            from ecra.cache import corrupt_cognitive_turn_

            for bi in range(2):
                for ti in range(5):
                    old_lbl = int(cog_corr[bi, ti, : model.classes].argmax())
                    corrupt_cognitive_turn_(
                        cog_corr[bi, ti],
                        (old_lbl + 1) % model.classes,
                        model.classes,
                        retrieved_labels=[(old_lbl + 1) % model.classes] * 5,
                    )
            corr_f = model.fuse_from_encoded(
                states,
                stacked,
                h_base,
                base_z,
                cog_corr,
                batch["valid"],
                admitted_override=clean_f["admitted"],
                base_logits_override=base_z,
            )
        self.assertFalse(torch.allclose(clean_f["rel_logits"], corr_f["rel_logits"]))
        self.assertFalse(torch.allclose(clean_f["logits"], corr_f["logits"]))
        self.assertTrue(torch.equal(clean_f["admitted"], corr_f["admitted"]))

        # Also test non_cached target with checkpoint recomputation
        sw_nc, _ = evaluate_checkpoint_degradation_sweep(
            model,
            features,
            ["d2", "d3"],
            val_ag,
            cfg,
            cache,
            "cpu",
            val_vids=["d0", "d1"],
            noise_scales=(0.0, 2.0),
            corruption_rates=(0.0, 0.5),
            perturbation_seeds=(2026, 2027),
            retrieved_labels=retrieved,
            corruption_target="non_cached",
        )
        self.assertEqual(sw_nc["recompute_mode"], "checkpoint_full")
        self.assertEqual(sw_nc["corruption_target"], "non_cached")

    def test_w2_unified_pooled_breakeven_across_all_entry_points(self):
        import argparse
        import tempfile

        from ecra.cli import command_replay, command_sweep
        from ecra.consensus import (
            evaluate_external_predictions,
            pooled_break_even_stats,
            validation_breakeven_ci,
        )

        # Build 5 validation seeds with sparse repairs: 3 seeds with 1 repair, 2 seeds with 0 repairs
        # Per-seed average p* would be <= 60%, whereas pooled p* matches Table 9 (~88%)!
        val_runs = []
        test_runs = []
        for s_idx in range(5):
            v_rows = []
            # 30 correct-ref agreements (1 harm in first 3 seeds, 2 harms in last 2 -> 7 harms / 150)
            for i in range(30):
                harm = i == 0 or (s_idx >= 3 and i == 1)
                v_rows.append(
                    dict(
                        vid=f"v{i % 6}",
                        turn_id=i,
                        label=0,
                        reference_prediction=0,
                        prediction=1 if harm else 0,
                        llm_label=0,
                        retrieved_labels=[0, 0, 0, 1, 1],
                        agreement=True,
                        admitted=True,
                        valid=True,
                        gamma=0.92,
                        rho=0.75,
                        tau=0.80,
                        eta=0.5,
                        xi=0.6,
                        proposal_distance=0.5,
                        reference_margin=1.0,
                        reference_max_prob=0.8,
                        reference_entropy=0.4,
                        base_probs=[0.8, 0.2],
                        base_logits=[1.5, 0.5],
                        rel_logits=[0.2, 1.8] if harm else [1.6, 0.4],
                    )
                )
            # 3 wrong-ref agreements per seed (1 repair only on seeds 0, 1, 2 -> 3 repairs / 15)
            for j in range(3):
                rep = (j == 0) and (s_idx < 3)
                v_rows.append(
                    dict(
                        vid=f"v{j % 6}",
                        turn_id=30 + j,
                        label=1,
                        reference_prediction=0,
                        prediction=1 if rep else 0,
                        llm_label=0,
                        retrieved_labels=[0, 0, 0, 1, 1],
                        agreement=True,
                        admitted=True,
                        valid=True,
                        gamma=0.92,
                        rho=0.75,
                        tau=0.80,
                        eta=0.5,
                        xi=0.6,
                        proposal_distance=0.5,
                        reference_margin=1.0,
                        reference_max_prob=0.8,
                        reference_entropy=0.4,
                        base_probs=[0.8, 0.2],
                        base_logits=[1.5, 0.5],
                        rel_logits=[0.2, 1.8] if rep else [1.6, 0.4],
                    )
                )
            val_runs.append(v_rows)
            test_runs.append(v_rows)

        pooled = pooled_break_even_stats(val_runs, group="agree", admitted_only=True)
        v_ci = validation_breakeven_ci(val_runs, cluster_key="vid", draws=200, seed=42)
        # r = 3/15 = 20%, q = 7/150 = 4.6667% -> pooled p* = 81.08% (NOT <=60%!)
        expected_p_star = 100.0 * (3 / 15) / (3 / 15 + 7 / 150)
        self.assertAlmostEqual(pooled["ceiling"], expected_p_star, places=8)
        self.assertAlmostEqual(v_ci["p_star_pct"], expected_p_star, places=8)
        self.assertGreater(pooled["ceiling"], 75.0)

        ext = evaluate_external_predictions(test_runs, val_runs=val_runs, n_draws=100, seed=42)
        self.assertAlmostEqual(ext["agree_ceiling_pct"], expected_p_star, places=8)
        self.assertAlmostEqual(ext["val_breakeven_ci"]["p_star_pct"], expected_p_star, places=8)

        cfg = small_config()
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            for s_idx, rows in enumerate(val_runs):
                d = work / "runs" / str(42 + s_idx)
                d.mkdir(parents=True)
                txt = "".join(json.dumps(x) + "\n" for x in rows)
                (d / "val_predictions.jsonl").write_text(txt, encoding="utf-8")
                (d / "test_predictions.jsonl").write_text(txt, encoding="utf-8")

            args_sw = argparse.Namespace(
                work=directory,
                name="runs",
                base_only=False,
                cache_file=None,
                cluster_key="vid",
                bootstrap_draws=100,
                noise_scales=[0.0, 1.0],
                corruption_rates=[0.0, 0.2],
                perturbation_seeds=[2026],
                corruption_target="non_gold",
                recompute_mode="logit",
                output=None,
                device="cpu",
            )
            command_sweep(args_sw, cfg)
            sw_out = json.loads((work / "runs" / "crossover_sweep.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(sw_out["summary"]["val_ceiling_pct"], expected_p_star, places=8)
            self.assertEqual(sw_out["summary"]["recompute_mode"], "logit_gate_only")

            args_rep = argparse.Namespace(
                work=directory,
                name="runs",
                base_only=False,
                cluster_key="vid",
                bootstrap_draws=100,
            )
            command_replay(args_rep, cfg)
            agg = json.loads((work / "runs" / "replay_aggregate.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(agg["pooled_val_agreements"]["ceiling"], expected_p_star, places=8)
            self.assertAlmostEqual(agg["validation_breakeven_ci"]["p_star_pct"], expected_p_star, places=8)
            self.assertIn("macro_f1_skip_minus_ecra", agg)
            self.assertIn("paired_contrasts_bonferroni", agg)

    def test_w4_external_filter_replay_cremad_probe_causal_audit_and_stats(self):
        from ecra.consensus import (
            compare_variant_log_odds,
            cremad_unimodal_consensus_break_rate,
            evaluate_external_predictions,
            fit_frozen_prefusion_reference_head,
            holm_bonferroni_correction,
            paired_multiseed_cluster_bootstrap_metric_diff,
            pooled_session_bootstrap_wf1_diff,
        )
        from ecra.engine import run_causal_audit
        from ecra.generation import compute_self_consistency_score

        # 1. External filter replay (scalar confidence + ECRA gamma/rho)
        t1 = self._make_rich_rows(60, seed=81)
        t2 = self._make_rich_rows(60, seed=82)
        ext_scalar = [
            [
                dict(
                    vid=r["vid"],
                    label=r["label"],
                    reference_prediction=r["reference_prediction"],
                    prediction=r["prediction"],
                    llm_label=r["llm_label"],
                    confidence=r["gamma"],
                )
                for r in rows
            ]
            for rows in (t1, t2)
        ]
        rep = evaluate_external_predictions(
            ext_scalar, n_draws=100, seed=42, filter_score_key="confidence", filter_coverage=0.5
        )
        self.assertIsNotNone(rep["filter_replay"])
        self.assertEqual(rep["filter_replay"]["score_key"], "confidence")
        self.assertIn("log_odds_decomposition", rep["filter_replay"])

        # 2. Frozen pre-fusion linear reference probe (MKFM+ACS)
        rng = np.random.RandomState(0)
        x_tr = rng.randn(40, 8)
        y_tr = (x_tr[:, 0] > 0).astype(int)
        x_ev = rng.randn(10, 8)
        probe = fit_frozen_prefusion_reference_head(x_tr, y_tr, x_ev, epochs=20, seed=42)
        self.assertEqual(len(probe["predictions"]), 10)

        # 3. CREMA-D unimodal consensus break rate
        self.assertAlmostEqual(cremad_unimodal_consensus_break_rate(80.6, 19.4), 19.4, places=6)
        self.assertAlmostEqual(cremad_unimodal_consensus_break_rate(40.0, 10.0), 20.0, places=6)

        # 4. Self-consistency score computation
        sc = compute_self_consistency_score(
            [
                '{"label": "happy", "confidence": 0.9}',
                '{"label": "happy", "confidence": 0.8}',
                '{"label": "excited", "confidence": 0.7}',
                '{"label": "happy", "confidence": 0.85}',
            ],
            "happy",
            LABEL_NAMES,
        )
        self.assertAlmostEqual(sc, 0.75, places=8)

        # 5. Causal audit on both SDT and causal PCGNet
        for bb in ("sdt", "pcgnet"):
            cfg = dict(small_config(), backbone=bb)
            lengths = {"d0": 5, "d1": 4}
            features = synthetic_features(lengths)
            cache = {
                vid: dict(
                    cognitive=synthetic_batch(cfg, lengths=(n,), admitted=True, seed=1)["cognitive"][0],
                    valid=torch.ones(n),
                )
                for vid, n in lengths.items()
            }
            model = ECRA(cfg).eval()
            audit = run_causal_audit(model, features, ["d0", "d1"], cfg, cache, "cpu", seed=42)
            self.assertTrue(audit["passed"], bb)
            self.assertEqual(audit["n_changed_predictions"], 0, bb)

        # 6. Cross-variant log-odds, Macro-F1 bootstrap, stratified LOSO bootstrap, Holm correction
        lo = compare_variant_log_odds([t1, t2], [t1, t2])
        self.assertAlmostEqual(lo["total_odds_multiplier"], 1.0, places=8)

        def_preds = [[r["prediction"] for r in rows] for rows in (t1, t2)]
        mf1_ci = paired_multiseed_cluster_bootstrap_metric_diff(
            [t1, t2], def_preds, metric="macro_f1", n_draws=100, seed=42
        )
        self.assertEqual(mf1_ci["metric"], "macro_f1")
        self.assertAlmostEqual(mf1_ci["mean"], 0.0, places=8)

        loso = pooled_session_bootstrap_wf1_diff(
            [[t1], [t2]], [[def_preds[0]], [def_preds[1]]], n_draws=100, seed=42
        )
        self.assertEqual(loso["n_sessions"], 2)
        self.assertEqual(len(loso["per_session"]), 2)

        holm = holm_bonferroni_correction([0.0001, 0.0002, 0.04], alpha=0.05)
        self.assertTrue(holm["all_significant"])
        self.assertAlmostEqual(holm["adjusted_pvalues"][0], 0.0003, places=8)

        # 7. Logit fusion matches Appendix E (1 - kappa) z_base + kappa log p_llm directly
        cfg_lf = dict(small_config(), fusion_mode="logit_fusion", logit_kappa=0.4)
        m_lf = ECRA(cfg_lf).eval()
        batch_lf = synthetic_batch(cfg_lf, admitted=True, seed=12)
        with torch.no_grad():
            out_lf = m_lf(batch_lf)
        self.assertTrue(
            torch.allclose(out_lf["eta"][out_lf["admitted"]], torch.full_like(out_lf["eta"][out_lf["admitted"]], 0.4))
        )

    def test_strict_paper_alignment_fixes(self):
        import argparse
        import tempfile
        from unittest.mock import patch

        from ecra.cli import command_replay, command_sweep
        from ecra.consensus import (
            agreement_skipping_by_emotion,
            pooled_margin_quartile_analysis,
        )
        from ecra.engine import evaluate_checkpoint_degradation_sweep
        from ecra.generation import append_label_to_acs_text, generate_mkfm_labels

        # 1. Table 17: per-emotion paired cluster-bootstrap 95% CIs
        r1 = self._make_rich_rows(60, seed=101)
        r2 = self._make_rich_rows(60, seed=102)
        by_em = agreement_skipping_by_emotion(
            [r1, r2], ["c0", "c1", "c2", "c3"], [(0, 1), (2, 3)],
            cluster_key="vid", draws=100, seed=42,
        )
        for lbl in ("c0", "c1", "c2", "c3"):
            ci = by_em["emotions"][lbl]["delta_f1_ci95"]
            self.assertEqual(len(ci), 2)
            self.assertLessEqual(ci[0], ci[1])
            self.assertIn("ci_excludes_zero", by_em["emotions"][lbl])

        # 2. Table 12: margin quartiles expose total_count_per_run and share_of_admitted_pct
        cuts = [np.quantile([r["reference_margin"] for r in r1], [0.25, 0.50, 0.75]).tolist()] * 2
        pmq = pooled_margin_quartile_analysis([r1, r2], cuts, draws=50, seed=42, min_cell=1)
        self.assertAlmostEqual(sum(q["share_of_admitted_pct"] for q in pmq["quartiles"]), 100.0, places=6)
        for q in pmq["quartiles"]:
            self.assertAlmostEqual(
                q["total_count_per_run"], q["agree_count_per_run"] + q["disagree_count_per_run"], places=6
            )

        # 3. Appendix C: command_replay validation_check_error uses pooled validation ratio only (no test leakage)
        cfg = small_config()
        va1 = self._make_rich_rows(40, seed=103)
        va2 = self._make_rich_rows(40, seed=104)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            for sd, tr_r, va_r, te_r in ((42, r1, va1, r1), (43, r2, va2, r2)):
                d = work / "runs" / str(sd)
                d.mkdir(parents=True)
                (d / "oof_predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in tr_r), encoding="utf-8")
                (d / "val_predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in va_r), encoding="utf-8")
                (d / "test_predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in te_r), encoding="utf-8")
            args_rep = argparse.Namespace(work=directory, name="runs", base_only=False, cluster_key="vid", bootstrap_draws=50)
            command_replay(args_rep, cfg)
            agg1 = json.loads((work / "runs" / "replay_aggregate.json").read_text(encoding="utf-8"))
            self.assertIn("theta_val", agg1["validation_check_error"])
            self.assertNotIn("theta_test", agg1["validation_check_error"])
            self.assertIn("delta_f1_ci95", agg1["agreement_skipping_by_emotion"]["emotions"]["happy"])
            for lvl in ("a", "b", "b+", "c", "full"):
                self.assertIn("gain_capture_pct", agg1["policy_means"]["learned_gates"][lvl])

            # Flip test labels and verify validation_check_error is invariant
            for sd, te_r in ((42, r1), (43, r2)):
                flipped = [dict(r, label=(r["label"] + 1) % 4) for r in te_r]
                (work / "runs" / str(sd) / "test_predictions.jsonl").write_text(
                    "".join(json.dumps(x) + "\n" for x in flipped), encoding="utf-8"
                )
            command_replay(args_rep, cfg)
            agg2 = json.loads((work / "runs" / "replay_aggregate.json").read_text(encoding="utf-8"))
            self.assertEqual(agg1["validation_check_error"], agg2["validation_check_error"])

        # 4. Appendix C & Tables 10-11: checkpoint layer-rerun sweep returns validation_draws and validation_policy_risk
        lengths = {f"d{i}": 5 for i in range(4)}
        features = synthetic_features(lengths)
        cache = {
            vid: dict(
                cognitive=synthetic_batch(cfg, lengths=(n,), admitted=True, seed=int(vid[1:]))["cognitive"][0],
                valid=torch.ones(n),
            )
            for vid, n in lengths.items()
        }
        model = ECRA(cfg).eval()
        retrieved = {
            (vid, t): [(int(features["labels"][vid][t]) + 1) % 6] * 3 + [(int(features["labels"][vid][t]) + 2) % 6] * 2
            for vid, n in lengths.items()
            for t in range(n)
        }
        val_ag = dict(count=10.0, repairs=1.0, harms=3.0, ref_acc=90.0, repair_rate=20.0, harm_rate=3.0, ceiling=86.95)
        sw_ckpt, _ = evaluate_checkpoint_degradation_sweep(
            model, features, ["d2", "d3"], val_ag, cfg, cache, "cpu",
            val_vids=["d0", "d1"], noise_scales=(0.0, 1.0), corruption_rates=(0.0, 0.2),
            perturbation_seeds=(2026,), retrieved_labels=retrieved,
            return_draw_predictions=True, return_validation_draws=True,
        )
        self.assertIn("validation_draws", sw_ckpt)
        self.assertEqual(set(sw_ckpt["validation_draws"].keys()), {"L1", "L2"})

        # 5. SDT has no dead base_gate parameter and e2e_gate defaults e2e_use_cache_fields=True
        sdt_model = ECRA(dict(cfg, backbone="sdt")).train()
        self.assertFalse(hasattr(sdt_model, "base_gate"))
        e2e_cfg = dict(cfg, fusion_mode="e2e_gate")
        e2e_cfg.pop("e2e_use_cache_fields", None)
        self.assertTrue(ECRA(e2e_cfg).e2e_use_cache_fields)

        # 6. Appendix E: MKFM 'Label in the text' appends exact sentence
        self.assertEqual(
            append_label_to_acs_text("They got good news.", "happy"),
            "They got good news. The speaker's emotion is happy.",
        )
        example = dict(context="A: Hi", utterance="Great!", acs_text="They got good news.",
                       vid="d", label=0, reference_prediction=1, prediction=2)
        with patch("ecra.generation.load_generator", return_value=(None, None)), patch(
            "ecra.generation.respond", return_value=(['{"label": "happy", "confidence": 0.9}'], [False]),
        ):
            annotated = generate_mkfm_labels([example], cfg, "cpu", append_label_to_acs=True)
        self.assertEqual(
            annotated[0]["acs_text_with_label"],
            "They got good news. The speaker's emotion is happy.",
        )

    def test_final_paper_code_consistency(self):
        import argparse
        import tempfile
        from unittest.mock import MagicMock

        from ecra.cache import fit_field_defaults
        from ecra.cli import command_eval_external, command_replay
        from ecra.consensus import (
            _gate_features,
            _router_features,
            agreement_skipping_by_emotion,
            alternative_filters_replay,
            evaluate_external_predictions,
            fusion_output_outcomes,
            margin_quartile_analysis,
            paired_multiseed_cluster_bootstrap_metric_diff,
            pooled_margin_quartile_analysis,
            validation_check_error_bound,
            validation_policy_risk,
        )
        from ecra.generation import respond

        cfg = small_config()

        # 1. e2e_gate has no unused beta/source_gate/L_rel, while keeping L_llm and L_aff
        e2e_cfg = dict(cfg, fusion_mode="e2e_gate")
        e2e_model = ECRA(e2e_cfg).train()
        self.assertFalse(hasattr(e2e_model, "source_gate"))
        self.assertFalse(hasattr(e2e_model, "hint_gate"))
        self.assertFalse(hasattr(e2e_model, "vad_gate"))
        batch = synthetic_batch(e2e_cfg, admitted=True, seed=7)
        confusable = confusable_matrix([[0, 4]], e2e_model.classes, "cpu")
        out = e2e_model(batch)
        self.assertNotIn("beta", out)
        loss, parts = total_loss(out, batch, e2e_cfg, confusable)
        self.assertNotIn("rel", parts)
        self.assertIn("llm", parts)
        self.assertIn("aff", parts)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        # 2. Appendix F fit_field_defaults clamps fallback certainty to [0, 1]
        clamped = fit_field_defaults([], LABEL_NAMES, clamp_certainty=True)
        for lbl in LABEL_NAMES:
            self.assertGreaterEqual(clamped[lbl][0][3], 0.0)
            self.assertLessEqual(clamped[lbl][0][3], 1.0)
        legacy = fit_field_defaults([], LABEL_NAMES, clamp_certainty=False)
        self.assertLess(legacy["angry"][0][3], 0.0)

        # 3. generation.respond passes temperature=None under greedy decoding
        fake_tok = MagicMock()
        fake_tok.pad_token_id = 0
        fake_tok.eos_token_id = 1
        fake_tok.apply_chat_template.return_value = "chat"
        fake_tok.return_value = MagicMock(
            to=lambda dev: {"input_ids": torch.tensor([[1, 2]])}
        )
        fake_tok.batch_decode.return_value = ['{"label": "happy"}']
        fake_model = MagicMock()
        fake_model.generate.return_value = torch.tensor([[1, 2, 3, 1]])
        respond(fake_tok, fake_model, [dict(messages=[])], cfg, "cpu", do_sample=False, temperature=0.0)
        self.assertIsNone(fake_model.generate.call_args.kwargs["temperature"])
        respond(fake_tok, fake_model, [dict(messages=[])], cfg, "cpu", do_sample=True, temperature=0.7, top_p=0.95)
        self.assertEqual(fake_model.generate.call_args.kwargs["temperature"], 0.7)

        # 4. Exact binomial model for theta <= 0.5 and exact_prob_pct
        b_half = validation_check_error_bound(4, 0.5)
        self.assertAlmostEqual(b_half["exact_prob"], 11.0 / 16.0, places=9)
        self.assertAlmostEqual(b_half["exact_prob_pct"], 100.0 * 11.0 / 16.0, places=9)
        self.assertEqual(b_half["hoeffding_bound"], 1.0)

        # 5. agreement_skipping_by_emotion emits summary counts and validates cluster_key
        r1 = self._make_rich_rows(60, seed=111)
        r2 = self._make_rich_rows(60, seed=112)
        by_em = agreement_skipping_by_emotion(
            [r1, r2], ["c0", "c1", "c2", "c3"], [(0, 1), (2, 3)],
            cluster_key="vid", draws=50, seed=42,
        )
        ae = by_em["all_emotions"]
        self.assertEqual(ae["n_emotions"], 4)
        self.assertIn("n_emotions_improved", ae)
        self.assertIn("n_emotions_significant", ae)
        no_series = [{k: v for k, v in r.items() if k != "series"} for r in r1]
        with self.assertRaises(ValueError):
            agreement_skipping_by_emotion(
                [no_series], ["c0", "c1", "c2", "c3"], [(0, 1)], cluster_key="series", draws=20
            )
        with self.assertRaises(ValueError):
            paired_multiseed_cluster_bootstrap_metric_diff(
                [no_series], [[r["prediction"] for r in no_series]], cluster_key="series", n_draws=20
            )
        with self.assertRaises(ValueError):
            paired_multiseed_cluster_bootstrap_metric_diff(
                [r1], [[r["prediction"] for r in r1[:-1]]], cluster_key="vid", n_draws=20
            )

        # 6. _gate_features / _router_features derive agreement when key is omitted
        stripped = [{k: v for k, v in r.items() if k != "agreement"} for r in r1]
        self.assertTrue(np.allclose(_gate_features(stripped, level="c"), _gate_features(r1, level="c")))
        self.assertTrue(np.allclose(_router_features(stripped, feature_set="full"), _router_features(r1, feature_set="full")))

        # 7. Margin quartiles & fusion_output_outcomes & alternative_filters_replay derived fields
        cuts = [np.quantile([r["reference_margin"] for r in r1], [0.25, 0.50, 0.75]).tolist()] * 2
        mq_single = margin_quartile_analysis(r1, cutpoints=cuts[0], min_cell=1)
        self.assertAlmostEqual(sum(q["share_of_admitted_pct"] for q in mq_single["quartiles"]), 100.0, places=6)
        pmq = pooled_margin_quartile_analysis([r1, r2], cuts, draws=50, seed=42, min_cell=1)
        self.assertIn("standardized_joint_share_of_unstandardized_pct", pmq)
        fo = fusion_output_outcomes([r1, r2])
        self.assertIn("agree_share_of_neither_label_net_loss_pct", fo)
        af = alternative_filters_replay([r1, r2], draws=50, seed=42, step_permutations=5)
        self.assertIn("share_minus_none_pp", af["ecra"])

        # 8. validation_policy_risk emits wrong_choice_wf1_pct; evaluate_external_predictions emits SDs
        vpr = validation_policy_risk([r1, r2], [None, None], 0.4, cluster_key="vid", draws=50, test_delta_wf1=0.4)
        for pol_name in ("forecast", "direct_acc", "direct_wf1"):
            self.assertIn("wrong_choice_wf1_pct", vpr[pol_name])
        ext = evaluate_external_predictions([r1, r2], cluster_key="vid", n_draws=50, seed=42)
        self.assertIn("default_wf1_sd", ext)
        self.assertIn("skip_wf1_sd", ext)

        # 9. command_replay computes router retention from unrounded 5-seed means & eval-external honors --output
        va1 = self._make_rich_rows(40, seed=113)
        va2 = self._make_rich_rows(40, seed=114)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            for sd, tr_r, va_r, te_r in ((42, r1, va1, r1), (43, r2, va2, r2)):
                d = work / "runs" / str(sd)
                d.mkdir(parents=True)
                (d / "oof_predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in tr_r), encoding="utf-8")
                (d / "val_predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in va_r), encoding="utf-8")
                (d / "test_predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in te_r), encoding="utf-8")
            command_replay(
                argparse.Namespace(work=directory, name="runs", base_only=False, cluster_key="vid", bootstrap_draws=50),
                cfg,
            )
            agg = json.loads((work / "runs" / "replay_aggregate.json").read_text(encoding="utf-8"))
            pm = agg["policy_means"]
            ref_m = pm["reference_only"]["weighted_f1"]
            ecra_m = pm["default_ecra"]["weighted_f1"]
            skip_m = pm["skip_agreements"]["weighted_f1"]
            if abs(ecra_m - ref_m) > 1e-12:
                self.assertAlmostEqual(
                    pm["skip_agreements"]["skip_gain_share_of_fusion_gain_pct"],
                    100.0 * (skip_m - ecra_m) / (ecra_m - ref_m),
                    places=9,
                )
            if abs(skip_m - ref_m) > 1e-12:
                mlp_full = pm["two_label_routers"]["mlp_full"]
                self.assertAlmostEqual(
                    mlp_full["retention_pct"],
                    100.0 * (mlp_full["weighted_f1"] - ref_m) / (skip_m - ref_m),
                    places=9,
                )
            self.assertIn("mean_gamma_agree", agg["conditional_calibration_mean"])
            self.assertIn("mean_gamma_disagree", agg["conditional_calibration_mean"])
            self.assertIn("weighted_f1_sd", pm["direct_llm"])
            self.assertIn("weighted_f1_sd", pm["skip_agreements"])
            self.assertAlmostEqual(
                agg["conditional_calibration_mean"]["recalibration_5fold"]["raw_gamma"]["brier_disagree_pooled"],
                agg["calibration_by_group"]["admitted_disagree"]["brier"],
                places=9,
            )

            custom_ext = work / "custom_ext.json"
            command_eval_external(
                argparse.Namespace(
                    work=directory, name="runs", base_only=False, cluster_key="vid",
                    bootstrap_draws=50, filter_score_key=None, filter_coverage=0.40,
                    output=str(custom_ext),
                ),
                cfg,
            )
            self.assertTrue(custom_ext.exists())

    def test_table25_step_replay_and_strict_paper_fixes(self):
        import argparse
        import pickle
        import subprocess
        import sys
        import tempfile
        from unittest.mock import patch

        from ecra.cache import write_jsonl
        from ecra.cli import (
            command_recompute_support,
            command_replay_step_table,
            command_summarize_degradation,
        )
        from ecra.consensus import (
            alternative_filters_replay,
            filter_replay_analysis,
            step_replay_summary,
            validation_required_agreements,
        )
        from ecra.data import make_loader
        from ecra.engine import collect_lifted_filter_predictions, collect_predictions
        from ecra.generation import sample_self_consistency

        # 1. Table 25: lifting ECRA's filter keeps admitted turns identical and gives blocked turns eta = tau * xi
        cfg = small_config()
        cfg = dict(cfg, backbone="sdt", support_threshold=0.60, confidence_threshold=0.85)
        lengths = {f"d{i}": 4 for i in range(6)}
        features = synthetic_features(lengths)
        splits = dict(train=["d0", "d1", "d2"], val=["d3"], test=["d4", "d5"])
        # Build cache with half admitted (gamma=0.92, rho=0.80) and half blocked (gamma=0.60, rho=0.40)
        cache_records = []
        for split, vids in splits.items():
            for vid in vids:
                for t in range(lengths[vid]):
                    high = (t % 2 == 0)
                    lbl_idx = int(features["labels"][vid][t])
                    cache_records.append(
                        dict(
                            vid=vid,
                            turn_id=t,
                            split=split,
                            valid=True,
                            label=LABEL_NAMES[lbl_idx if high else (lbl_idx + (t % 2)) % len(LABEL_NAMES)],
                            confidence=0.92 if high else 0.60,
                            appraisal=[0.4, 0.3, 0.2, 0.8],
                            hints=[0.4, 0.3, 0.3],
                            support=[0.8, 0.8, 0.8, 0.8] if high else [0.4, 0.4, 0.4, 0.4],
                            cues=[0.12, 0.0, 0.0],
                            examples=[],
                        )
                    )
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            feat_path = work / "features.pkl"
            utt_ids = {vid: [f"{vid}_{t}" for t in range(n)] for vid, n in lengths.items()}
            raw_tuple = (
                utt_ids, features["speakers"], features["labels"],
                features["text"], features["text"], features["text"],
                features["text"], features["audio"], features["visual"],
                features["sentences"], splits["train"] + splits["val"], splits["test"],
            )
            with open(feat_path, "wb") as handle:
                pickle.dump(raw_tuple, handle)
            cfg = dict(cfg, features=str(feat_path), seeds=[42])
            (work / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
            write_jsonl(work / "cache.jsonl", cache_records)
            from ecra.cache import load_cache
            cache = load_cache(work / "cache.jsonl", features, cfg, splits=splits)

            # Save both an SDT+ECRA checkpoint and an unfiltered SDT checkpoint
            ecra_model = ECRA(cfg).eval()
            unf_cfg = dict(cfg, use_admission=False, fusion_mode="no_trust_scaling")
            unf_model = ECRA(unf_cfg).eval()

            normal_rows = collect_predictions(ecra_model, make_loader(features, splits["test"], cfg, cache), "cpu")
            lifted_rows = collect_lifted_filter_predictions(ecra_model, features, splits["test"], cfg, cache, "cpu")
            self.assertEqual(len(normal_rows), len(lifted_rows))
            saw_adm = saw_blk = False
            for nr, lr in zip(normal_rows, lifted_rows):
                self.assertEqual(nr["admitted"], lr["admitted"])
                if nr["admitted"]:
                    saw_adm = True
                    self.assertAlmostEqual(nr["eta"], lr["eta"], places=6)
                    self.assertTrue(np.allclose(nr["rel_logits"], lr["rel_logits"], atol=1e-6))
                    self.assertTrue(np.allclose(nr["final_logits"], lr["final_logits"], atol=1e-6))
                else:
                    saw_blk = True
                    self.assertEqual(nr["eta"], 0.0)
                    self.assertAlmostEqual(lr["eta"], lr["tau"] * lr["xi"], places=6)
                    self.assertGreater(lr["eta"], 0.0)
            self.assertTrue(saw_adm and saw_blk)

            # Save checkpoints and run command_replay_step_table end-to-end
            for rel_dir, model_obj, m_cfg in (
                ("runs/42", ecra_model, cfg),
                ("ablations/all_records_xi/42", unf_model, unf_cfg),
            ):
                d = work / rel_dir
                d.mkdir(parents=True)
                torch.save(
                    dict(state=model_obj.state_dict(), config=m_cfg, best={}, base_only=False, seed=42),
                    d / "best.pt",
                )
            command_replay_step_table(
                argparse.Namespace(
                    work=directory, name="runs", cache_file=None, seeds=[42],
                    device="cpu", cluster_key="vid", bootstrap_draws=40,
                    step_permutations=5, output=None,
                ),
                cfg,
            )
            step_rep = json.loads((work / "step_replay.json").read_text(encoding="utf-8"))
            for panel in ("sdt_all_turns", "sdt_ecra_lifted"):
                self.assertIn(panel, step_rep)
                for row_name in ("learned", "constant_mean", "permuted_across"):
                    entry = step_rep[panel][row_name]
                    for key in ("q_agree_admitted", "q_agree_blocked", "delta_q_agree", "B_admitted", "H_admitted", "weighted_f1"):
                        self.assertIn(key, entry)

            # 2. step_replay_summary agrees exactly with alternative_filters_replay & filter_replay_analysis
            r1 = self._make_rich_rows(60, seed=131)
            r2 = self._make_rich_rows(60, seed=132)
            for rows in (r1, r2):
                for i, r in enumerate(rows):
                    r["rho"] = 0.75 if i % 2 == 0 else 0.45
                    r["gamma"] = 0.90 if i % 2 == 0 else 0.70
                    r["eta"] = 0.70 if i % 2 == 0 else 0.25
                    z_b = np.asarray(r["base_logits"])
                    z_r = np.asarray(r["rel_logits"])
                    r["prediction"] = int(((1.0 - r["eta"]) * z_b + r["eta"] * z_r).argmax())
            af = alternative_filters_replay([r1, r2], draws=50, seed=42, step_permutations=5)
            sr = step_replay_summary([r1, r2], draws=50, seed=42, step_permutations=5)
            fr = filter_replay_analysis([r1, r2], draws=50, seed=42)
            self.assertAlmostEqual(sr["learned"]["q_agree_admitted"], af["ecra"]["q_agree_admitted"], places=9)
            self.assertAlmostEqual(sr["learned"]["q_agree_blocked"], af["ecra"]["q_agree_blocked"], places=9)
            self.assertAlmostEqual(sr["learned"]["delta_q_agree"], af["ecra"]["delta_q_agree"], places=9)
            self.assertAlmostEqual(sr["constant_mean"]["delta_q_agree"], af["ecra_constant_step"]["delta_q_agree"], places=9)
            self.assertAlmostEqual(sr["learned"]["B_admitted"], fr["per_run"]["admitted"]["B_total"], places=4)
            self.assertAlmostEqual(sr["learned"]["H_admitted"], fr["per_run"]["admitted"]["H_total"], places=4)
            self.assertAlmostEqual(sr["learned"]["weighted_f1"], fr["filter_and_skip"]["policies"]["admitted_fuse"]["weighted_f1"], places=6)

            # 3. Filter replay exposes Figure 1(b) expected_q_diff & Table 5 random_expected baseline
            self.assertAlmostEqual(fr["expected_q_diff"], fr["expected_q_admitted"] - fr["expected_q_blocked"], places=9)
            re_exp = fr["per_run"]["random_expected"]
            frac = re_exp["keep_fraction_of_valid"]
            self.assertAlmostEqual(re_exp["B_total"], round(frac * fr["per_run"]["all"]["B_total"], 4), delta=1e-3)
            self.assertAlmostEqual(re_exp["H_total"], round(frac * fr["per_run"]["all"]["H_total"], 4), delta=1e-3)
            self.assertIn("repair_enrichment_vs_random", re_exp)
            self.assertIn("harm_enrichment_vs_random", re_exp)

            # 4. Appendix C validation sample size reproduces Table 9 (~270 admitted agreements: 267/221/266)
            for p_ref, r_rate, q_rate, expected_m in (
                (0.9756, 0.1579, 0.0210, 267),
                (0.9590, 0.0741, 0.0222, 221),
                (0.9296, 0.0490, 0.0212, 266),
            ):
                p_h = p_ref * q_rate
                p_chg = p_h + (1.0 - p_ref) * r_rate
                res_m = validation_required_agreements(p_chg, p_h / p_chg, max_error=0.05)
                self.assertEqual(res_m["required_agreements"], expected_m)
                self.assertLessEqual(res_m["error_prob"], 0.05)

            # 5. command_recompute_support defaults bank_half to "second" when --bank-half is None
            command_recompute_support(
                argparse.Namespace(work=directory, cache_file=None, bank_half=None, output=None),
                cfg,
            )
            self.assertTrue((work / "cache_support_second.jsonl").exists())

            # 6. command_summarize_degradation uses validation p* (not test p*) for MKFM+ACS
            deg_work = work / "deg"
            for corpus in ("IEMOCAP", "MELD"):
                cdir = deg_work / corpus / "runs"
                cdir.mkdir(parents=True)
                for fname, mode in (("crossover_sweep.json", "logit_gate_only"), ("crossover_layer_rerun.json", "checkpoint_full")):
                    levels = [
                        dict(level=f"L{i}", noise_scale=n, corruption_rate=r, p=95 - 5 * i,
                             obs_delta_wf1=0.2 - 0.1 * i, val_pred_delta_acc=0.2 - 0.1 * i, obs_delta_acc=0.2 - 0.1 * i)
                        for i, (n, r) in enumerate(zip([0, .5, 1, 1.5, 2], [0, .1, .2, .35, .5]), 1)
                    ]
                    (cdir / fname).write_text(
                        json.dumps(dict(summary=dict(
                            dataset=corpus, recompute_mode=mode, seeds=[42], perturbation_seeds=[2026],
                            corruption_target="non_gold", val_ceiling_pct=88.2, levels=levels,
                        ))),
                        encoding="utf-8",
                    )
                (cdir / "external_consensus_summary.json").write_text(
                    json.dumps(dict(
                        dataset=corpus,
                        agree_ref_acc_pct=87.4,
                        agree_ceiling_pct=80.1,  # test p*
                        val_pooled_agreements=dict(ceiling=72.7),  # validation p*
                        forecast_delta_acc=0.69,
                        observed_delta_acc=0.73,
                        delta_wf1=0.71,
                        skip_minus_default_ci=dict(ci_low=0.31, ci_high=1.12),
                    )),
                    encoding="utf-8",
                )
                (cdir / "asr_replay.json").write_text(
                    json.dumps(dict(
                        dataset=corpus,
                        transcript_quality=dict(wer_pct=12.4),
                        agreements=dict(ref_acc=94.1, ref_ok=341.2, ref_err=21.4),
                        forecast_using_asr_val_reference_accuracy=dict(pred_delta_acc=0.23),
                        forecast_using_asr_reference_accuracy=dict(pred_delta_acc=0.29),
                        observed_delta_acc=0.31,
                        skip_minus_ecra_wf1=dict(mean=0.34, ci_low=0.05, ci_high=0.63),
                    )),
                    encoding="utf-8",
                )
            command_summarize_degradation(
                argparse.Namespace(
                    work=str(deg_work),
                    corpus_run=[f"IEMOCAP={deg_work / 'IEMOCAP' / 'runs'}", f"MELD={deg_work / 'MELD' / 'runs'}"],
                    include_degradation_controls=False,
                    asr_report=[
                        f"IEMOCAP={deg_work / 'IEMOCAP' / 'runs' / 'asr_replay.json'}",
                        f"MELD={deg_work / 'MELD' / 'runs' / 'asr_replay.json'}",
                    ],
                    mkfm_report=[
                        f"IEMOCAP={deg_work / 'IEMOCAP' / 'runs' / 'external_consensus_summary.json'}",
                        f"MELD={deg_work / 'MELD' / 'runs' / 'external_consensus_summary.json'}",
                    ],
                    output=None,
                ),
                cfg,
            )
            deg_sum = json.loads((deg_work / "degradation_summary.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(deg_sum["deployment"]["IEMOCAP"]["ASR"]["val_pred_delta_acc"], 0.23, places=6)
            self.assertEqual(deg_sum["deployment"]["IEMOCAP"]["ASR"]["forecast_source"], "asr_val")
            self.assertAlmostEqual(deg_sum["deployment"]["IEMOCAP"]["MKFM+ACS"]["p_star_pct"], 72.7, places=6)
            self.assertAlmostEqual(deg_sum["deployment"]["IEMOCAP"]["MKFM+ACS"]["val_p_star_pct"], 72.7, places=6)
            self.assertAlmostEqual(deg_sum["deployment"]["IEMOCAP"]["MKFM+ACS"]["test_p_star_pct"], 80.1, places=6)

            # 7. scripts/filter_intervals.py attaches self_consistency.jsonl from work dir
            fi_work = work / "fi"
            fi_run = fi_work / "ablations" / "all_records_xi" / "42"
            fi_run.mkdir(parents=True)
            rows_no_sc = [{k: v for k, v in r.items() if k != "self_consistency"} for r in r1]
            write_jsonl(fi_run / "test_predictions.jsonl", rows_no_sc)
            write_jsonl(
                fi_work / "self_consistency.jsonl",
                [dict(vid=r["vid"], turn_id=r["turn_id"], self_consistency=0.8 if i % 2 == 0 else 0.4)
                 for i, r in enumerate(rows_no_sc)],
            )
            fi_out = fi_work / "fi_report.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "filter_intervals.py"),
                    "--run-dir", str(fi_work / "ablations" / "all_records_xi"),
                    "--bootstrap-draws", "30",
                    "--include-alternative-filters",
                    "--output", str(fi_out),
                ],
                capture_output=True, text=True, check=True,
            )
            fi_rep = json.loads(fi_out.read_text(encoding="utf-8"))
            self.assertIn("self_consistency", fi_rep["alternative_filters"])

            # 8. sample_self_consistency supports deterministic seeding
            sc_work = work / "sc"
            sc_work.mkdir()
            write_jsonl(sc_work / "prompts.jsonl", [dict(vid="d4", turn_id=0, split="test", messages=[])])
            write_jsonl(sc_work / "cache.jsonl", [dict(vid="d4", turn_id=0, split="test", valid=True, label="happy")])
            def _fake_respond(tok, mod, items, c, dev, **kw):
                val = int(torch.randint(0, 2, (1,)).item())
                return ['{"label": "happy"}' if val == 0 else '{"label": "sad"}'] * kw["num_return_sequences"], [False] * kw["num_return_sequences"]
            with patch("ecra.generation.load_generator", return_value=(None, None)), \
                 patch("ecra.generation.respond", side_effect=_fake_respond):
                sc1 = sample_self_consistency(cfg, sc_work, "cpu", n_samples=3, seed=2026)
                (sc_work / "self_consistency.jsonl").unlink()
                sc2 = sample_self_consistency(cfg, sc_work, "cpu", n_samples=3, seed=2026)
                self.assertEqual(sc1, sc2)


if __name__ == "__main__":
    unittest.main()
