import math

import torch
import torch.nn.functional as F

from .model import MODALITIES


def normalize_positive(x):
    x = x.clamp(min=1e-6)
    return x / x.sum(dim=-1, keepdim=True)


def supervised_loss(out, labels, mask, config):
    target = labels[mask]
    logits = out["logits"][mask]
    cls = F.cross_entropy(logits, target)
    uni = sum(
        F.cross_entropy(out["branch_logits"][m][mask], target) for m in MODALITIES
    )
    teacher = torch.softmax(logits.detach() / config["sd_temperature"], dim=-1)
    sd = sum(
        F.kl_div(
            F.log_softmax(out["branch_logits"][m][mask] / config["sd_temperature"], dim=-1),
            teacher,
            reduction="batchmean",
        )
        for m in MODALITIES
    )
    return cls, uni, sd


def source_target(fields, gamma, rho, use_vad_hints=True):
    if not use_vad_hints:
        modality_target = torch.full_like(fields["hints"], 1.0 / 3.0)
        share = (gamma * rho).unsqueeze(-1)
        return torch.cat([(1 - share) * modality_target, share], dim=-1)
    valence, arousal, dominance, certainty = fields["appraisal"].unbind(dim=-1)
    g_pos, g_low, g_ctrl = fields["cues"].unbind(dim=-1)
    cue_scores = torch.stack(
        [
            certainty.abs() + g_low.abs() + F.relu(1 - arousal.abs()),
            arousal.abs() + g_ctrl.abs(),
            F.relu(valence) + g_pos.abs() + dominance.abs(),
        ],
        dim=-1,
    )
    modality_target = F.normalize(fields["hints"] + F.normalize(cue_scores, p=1, dim=-1), p=1, dim=-1)
    strength = (
        (
            valence.abs()
            + arousal.abs()
            + dominance.abs()
            + fields["cues"].abs().sum(dim=-1)
        )
        / 3
    ).clamp(0, 1)
    share = (gamma * rho * strength).unsqueeze(-1)
    return torch.cat([(1 - share) * modality_target, share], dim=-1)


def prior_alignment_loss(out, mask):
    weight = (out["admitted"].float() * out["rho"] * out["gamma"]).detach()[mask]
    kl = F.kl_div(
        F.log_softmax(out["logits"][mask], dim=-1),
        out["fields"]["prior"][mask],
        reduction="none",
    ).sum(dim=-1)
    return (weight * kl).sum() / weight.sum().clamp(min=1.0)


def source_weight_loss(out, mask, use_vad_hints=True):
    weight = (
        out["admitted"].float() * (out["rho"] * out["gamma"]).clamp(0, 1)
    ).detach()[mask]
    target = source_target(
        out["fields"], out["gamma"], out["rho"], use_vad_hints=use_vad_hints
    ).detach()[mask]
    error = (out["beta"][mask] - target).pow(2).sum(dim=-1)
    return (weight * error).sum() / weight.sum().clamp(min=1.0)


def affective_geometry_loss(representations, vad, labels, confusable, temperature, margin):
    if representations.size(0) < 2:
        return representations.sum() * 0.0
    representations = F.normalize(representations, dim=-1, eps=1e-12)
    vad = F.normalize(vad, dim=-1, eps=1e-12)
    cosine = representations @ representations.t()
    kappa = torch.exp(-torch.cdist(vad, vad, p=2))
    others = ~torch.eye(labels.size(0), dtype=torch.bool, device=labels.device)
    same = labels.unsqueeze(0).eq(labels.unsqueeze(1)) & others
    scores = cosine / temperature
    log_probability = scores - torch.logsumexp(
        scores.masked_fill(~others, -math.inf), dim=1, keepdim=True
    )
    positive = -(kappa * log_probability)[same].sum() / same.sum().clamp(min=1)
    pairs = confusable[labels.unsqueeze(1), labels.unsqueeze(0)] & others
    negative = (kappa * F.relu(cosine - margin))[pairs].sum() / pairs.sum().clamp(min=1)
    return positive + negative


def pcgnet_shift_and_contrastive_loss(out, labels, mask, config):
    """Causal emotion-shift detection and shift-aware contrastive losses for PCGNet."""
    valid_shift = mask & out["pcgnet_has_prev_same"]
    zero = out["logits"].sum() * 0.0
    if not valid_shift.any():
        return zero, zero

    prev_labels = labels.gather(1, out["pcgnet_prev_same"])
    shift_targets = (labels != prev_labels).long()
    shift_loss = F.cross_entropy(
        out["pcgnet_shift_logits"][valid_shift], shift_targets[valid_shift]
    )

    reps = out["pcgnet_contrast_repr"][valid_shift]
    if reps.size(0) < 2:
        return shift_loss, zero
    z = F.normalize(reps, dim=-1, eps=1e-12)
    pattern = 2 * labels[valid_shift] + shift_targets[valid_shift]
    others = ~torch.eye(z.size(0), dtype=torch.bool, device=z.device)
    pos = pattern.unsqueeze(0).eq(pattern.unsqueeze(1)) & others
    if not pos.any():
        return shift_loss, zero
    temp = float(config.get("pcgnet_shift_temp", 0.2))
    sim = (z @ z.t()) / temp
    log_prob = sim - torch.logsumexp(sim.masked_fill(~others, -math.inf), dim=1, keepdim=True)
    contrast_loss = -log_prob[pos].sum() / pos.sum().clamp(min=1)
    return shift_loss, contrast_loss


def total_loss(out, batch, config, confusable, class_vad_prototypes=None):
    mask = batch["mask"]
    cls, uni, sd = supervised_loss(out, batch["label"], mask, config)
    parts = dict(cls=cls, uni=uni, sd=sd)
    loss = cls + config["lambda_uni"] * uni + config["lambda_sd"] * sd
    if "pcgnet_shift_logits" in out:
        shift_loss, shift_con = pcgnet_shift_and_contrastive_loss(
            out, batch["label"], mask, config
        )
        parts.update(shift=shift_loss, shift_con=shift_con)
        loss = (
            loss
            + float(config.get("lambda_shift", 0.3)) * shift_loss
            + float(config.get("lambda_shift_con", 0.1)) * shift_con
        )
    if "fields" not in out:
        return loss, parts
    llm = prior_alignment_loss(out, mask)
    parts["llm"] = llm
    loss = loss + config["lambda_llm"] * llm
    use_vad_hints = config.get("use_vad_hints", True)
    if "beta" in out:
        rel = source_weight_loss(out, mask, use_vad_hints=use_vad_hints)
        parts["rel"] = rel
        loss = loss + config["lambda_rel"] * rel
    if config.get("fusion_mode", "ecra") != "logit_fusion":
        selected = mask & out["admitted"]
        if not use_vad_hints and class_vad_prototypes is not None:
            vad = class_vad_prototypes.to(out["h_final"].device)[batch["label"][selected]]
        else:
            vad = out["fields"]["appraisal"][selected][..., :3]
        aff = affective_geometry_loss(
            out["h_final"][selected],
            vad,
            batch["label"][selected],
            confusable,
            config["aff_temperature"],
            config["aff_margin"],
        )
        parts["aff"] = aff
        loss = loss + config["lambda_aff"] * aff
    if config.get("lambda_con", 0.0) > 0.0:
        pick = mask & out["admitted"] & out["agreement"]
        kl = F.kl_div(
            F.log_softmax(out["logits"], dim=-1),
            F.softmax(out["base_logits"], dim=-1).detach(),
            reduction="none",
        ).sum(dim=-1)
        con = (kl * pick).sum() / pick.sum().clamp(min=1)
        parts["con"] = con
        loss = loss + config["lambda_con"] * con
    return loss, parts
