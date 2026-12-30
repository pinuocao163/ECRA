import math

import torch
import torch.nn as nn

from .data import LABELS
from .layers import (
    CausalBranch,
    CausalCrossTaskGraph,
    CausalPersonaRefinement,
    causal_speaker_relations,
)

MODALITIES = ("text", "audio", "visual")


def consensus_preserving_step(base_logits, rel_logits, eta, agreement, eps=1e-4):
    b = base_logits.argmax(dim=-1, keepdim=True)
    z_b = base_logits.gather(-1, b)
    m = z_b - base_logits
    rival_mask = torch.ones_like(m, dtype=torch.bool).scatter_(-1, b, False)
    min_margin = m.masked_fill(~rival_mask, math.inf).min(dim=-1).values
    strict_lead = min_margin > 0.0

    r_b = rel_logits.gather(-1, b)
    d = (rel_logits - r_b) + m
    pos = rival_mask & (d > 0.0)
    ratios = torch.where(pos, m / torch.where(pos, d, torch.ones_like(d)), torch.full_like(m, math.inf))
    eta_star = ratios.min(dim=-1).values
    cap = torch.where(torch.isfinite(eta_star), (1.0 - eps) * eta_star, eta)
    apply_mask = agreement.bool() & strict_lead
    return torch.where(apply_mask, torch.minimum(eta, cap), eta)


class ECRA(nn.Module):
    def __init__(self, config, base_only=False):
        super().__init__()
        hidden = config["hidden_dim"]
        self.classes = len(LABELS[config["dataset"]])
        self.base_only = base_only
        self.support_threshold = config["support_threshold"]
        self.confidence_threshold = config["confidence_threshold"]
        self.use_admission = config["use_admission"]
        self.use_residual = config["use_residual"]
        self.use_support = config["use_support"]
        self.use_confidence = config["use_confidence"]
        self.use_vad_hints = config.get("use_vad_hints", True)
        self.skip_agreements = config.get("skip_agreements", False)
        self.consensus_preserving = config.get("consensus_preserving", False)
        self.consensus_eps = config.get("consensus_eps", 1e-4)
        self.fusion_mode = config.get("fusion_mode", "ecra")
        self.e2e_use_cache_fields = (
            self.fusion_mode == "e2e_gate" and config.get("e2e_use_cache_fields", True)
        )
        self.admission_mode = config.get("admission_mode", "hard")
        self.admission_temp = config.get("admission_temp", 20.0)
        self.trust_mode = config.get("trust_mode", "default")
        self.fixed_cap = config.get("fixed_cap", 0.5)
        self.logit_kappa = config.get("logit_kappa", 0.5)
        self.alpha_trust = config.get("alpha_trust", 0.5)
        self.backbone = config.get("backbone", "sdt")
        self.freeze_backbone = config.get("freeze_backbone", False)
        self.projections = nn.ModuleDict(
            {m: nn.Linear(config[f"{m}_dim"], hidden, bias=False) for m in MODALITIES}
        )
        self.input_dropout = nn.Dropout(config["dropout"])
        self.position = nn.Embedding(config["max_positions"], hidden)
        self.speaker = nn.Embedding(
            config["speakers"] + 1, hidden, padding_idx=config["speakers"]
        )
        if self.backbone != "pcgnet":
            self.branches = nn.ModuleDict(
                {
                    f"{m}_{n}": CausalBranch(
                        hidden,
                        config["heads"],
                        config["ff_dim"],
                        config["layers"],
                        config["dropout"],
                    )
                    for m in MODALITIES
                    for n in MODALITIES
                }
            )
            self.reductions = nn.ModuleDict(
                {m: nn.Linear(3 * hidden, hidden) for m in MODALITIES}
            )
        if self.backbone != "sdt":
            self.base_gate = nn.Linear(3 * hidden, 3)
        if self.backbone == "sdt":
            self.sdt_branch_gates = nn.ModuleDict(
                {f"{m}_{n}": nn.Linear(hidden, hidden, bias=False) for m in MODALITIES for n in MODALITIES}
            )
            self.sdt_last_gate = nn.Linear(hidden, hidden, bias=False)
        elif self.backbone == "pcgnet":
            self.pcgnet_gru = nn.ModuleDict(
                {
                    m: nn.GRU(
                        hidden, hidden, num_layers=1, batch_first=True, bidirectional=False
                    )
                    for m in MODALITIES
                }
            )
            self.pcgnet_persona = nn.ModuleDict(
                {
                    m: CausalPersonaRefinement(hidden, config["speakers"], config["dropout"])
                    for m in MODALITIES
                }
            )
            self.pcgnet_graph = CausalCrossTaskGraph(
                hidden,
                config["dropout"],
                layers=config.get("pcgnet_graph_layers", 2),
                window=config.get("pcgnet_graph_window", 8),
            )
            self.pcgnet_shift_head = nn.Linear(hidden, 2)
            self.pcgnet_contrast_proj = nn.Linear(hidden, hidden)
        self.branch_heads = nn.ModuleDict(
            {
                m: nn.Sequential(
                    nn.ReLU(),
                    nn.Dropout(config["dropout"]),
                    nn.Linear(hidden, self.classes),
                )
                for m in MODALITIES
            }
        )
        self.classifier = nn.Linear(hidden, self.classes)
        if not base_only:
            self.psi = nn.Sequential(
                nn.Linear(self.classes + 15, hidden), nn.ReLU(), nn.LayerNorm(hidden)
            )
            if self.fusion_mode not in ("e2e_gate", "logit_fusion"):
                self.source_gate = nn.Linear(4 * hidden, 4)
                self.hint_gate = nn.Linear(4, 4, bias=False)
                self.vad_gate = nn.Linear(7, 4, bias=False)
            self.theta_rho = nn.Parameter(torch.zeros(4))
            init = config["residual_init"]
            if self.fusion_mode not in ("e2e_gate", "e2e_eta_gate", "logit_fusion"):
                self.theta_eta = nn.Parameter(torch.tensor(math.log(init / (1 - init))))
                if self.fusion_mode != "trust_mlp":
                    self.step_gate = nn.Linear(2, 1)
                    nn.init.zeros_(self.step_gate.weight)
                    nn.init.zeros_(self.step_gate.bias)
            if self.fusion_mode in ("e2e_gate", "e2e_eta_gate"):
                gate_in = 2 * hidden + (self.classes + 15 if self.e2e_use_cache_fields else 12)
                self.e2e_eta_mlp = nn.Sequential(
                    nn.Linear(gate_in, 32), nn.GELU(), nn.Linear(32, 1)
                )
                nn.init.zeros_(self.e2e_eta_mlp[-1].weight)
                nn.init.constant_(self.e2e_eta_mlp[-1].bias, math.log(init / (1 - init)))
                if self.fusion_mode == "e2e_gate":
                    proposal_in = gate_in if self.e2e_use_cache_fields else 2 * hidden
                    self.e2e_delta = nn.Linear(proposal_in, hidden)
            elif self.fusion_mode == "trust_mlp":
                self.trust_mod_mlp = nn.Sequential(
                    nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 1)
                )
                nn.init.zeros_(self.trust_mod_mlp[-1].weight)
                nn.init.zeros_(self.trust_mod_mlp[-1].bias)
        if self.freeze_backbone:
            self.set_backbone_frozen(True)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.set_backbone_frozen(True)
        return self

    def set_backbone_frozen(self, frozen=True):
        modules = [
            self.projections,
            self.input_dropout,
            self.position,
            self.speaker,
            self.branch_heads,
            self.classifier,
        ]
        if hasattr(self, "base_gate"):
            modules.append(self.base_gate)
        if hasattr(self, "branches"):
            modules.extend([self.branches, self.reductions])
        if hasattr(self, "sdt_branch_gates"):
            modules.extend([self.sdt_branch_gates, self.sdt_last_gate])
        if hasattr(self, "pcgnet_gru"):
            modules.extend(
                [
                    self.pcgnet_gru,
                    self.pcgnet_persona,
                    self.pcgnet_graph,
                    self.pcgnet_shift_head,
                    self.pcgnet_contrast_proj,
                ]
            )
        for mod in modules:
            for p in mod.parameters():
                p.requires_grad = not frozen
            if frozen:
                mod.eval()

    def encode_with_aux(self, batch):
        mask = batch["mask"]
        length = mask.size(1)
        positions = self.position(torch.arange(length, device=mask.device)).unsqueeze(0)
        speakers = self.speaker(batch["speaker"])
        embedded = {
            m: self.input_dropout(self.projections[m](batch[m]) + positions + speakers)
            for m in MODALITIES
        }
        future = torch.ones(length, length, dtype=torch.bool, device=mask.device).triu(1)
        blocked = future.unsqueeze(0) | ~mask.unsqueeze(1)
        if self.backbone == "pcgnet":
            prev_same, has_prev_same, addr_idx = causal_speaker_relations(
                batch["speaker"], mask
            )
            states = []
            for m in MODALITIES:
                h_seq, _ = self.pcgnet_gru[m](embedded[m])
                h_ref = self.pcgnet_persona[m](h_seq, batch["speaker"], mask, addr_idx)
                states.append(h_ref)
            stacked = torch.stack(states, dim=-2)
            mu = torch.softmax(self.base_gate(torch.cat(states, dim=-1)), dim=-1)
            h_fused = (mu.unsqueeze(-1) * stacked).sum(dim=-2)
            h_erc, h_esd = self.pcgnet_graph(h_fused, batch["speaker"], mask, prev_same)
            aux = dict(
                pcgnet_esd=h_esd,
                pcgnet_shift_logits=self.pcgnet_shift_head(h_esd),
                pcgnet_contrast_repr=self.pcgnet_contrast_proj(h_erc),
                pcgnet_prev_same=prev_same,
                pcgnet_has_prev_same=has_prev_same,
            )
            return states, stacked, mu, h_erc, aux

        if self.backbone == "sdt":
            states = []
            for m in MODALITIES:
                gated = [
                    torch.sigmoid(self.sdt_branch_gates[f"{m}_{n}"](b_out)) * b_out
                    for n in MODALITIES
                    for b_out in (self.branches[f"{m}_{n}"](embedded[m], embedded[n], blocked),)
                ]
                states.append(self.reductions[m](torch.cat(gated, dim=-1)))
            stacked = torch.stack(states, dim=-2)
            coord_scores = torch.stack([self.sdt_last_gate(s) for s in states], dim=-2)
            coord_w = torch.softmax(coord_scores, dim=-2)
            h_base = (coord_w * stacked).sum(dim=-2)
            mu = coord_w.mean(dim=-1)
            return states, stacked, mu, h_base, {}

        states = [
            self.reductions[m](
                torch.cat(
                    [
                        self.branches[f"{m}_{n}"](embedded[m], embedded[n], blocked)
                        for n in MODALITIES
                    ],
                    dim=-1,
                )
            )
            for m in MODALITIES
        ]
        stacked = torch.stack(states, dim=-2)
        mu = torch.softmax(self.base_gate(torch.cat(states, dim=-1)), dim=-1)
        return states, stacked, mu, (mu.unsqueeze(-1) * stacked).sum(dim=-2), {}

    def encode(self, batch):
        states, stacked, mu, h_base, _ = self.encode_with_aux(batch)
        return states, stacked, mu, h_base

    def unpack(self, cognitive):
        c = self.classes
        return dict(
            prior=cognitive[..., :c],
            appraisal=cognitive[..., c : c + 4],
            hints=cognitive[..., c + 4 : c + 7],
            gamma=cognitive[..., c + 7],
            support_fields=cognitive[..., c + 8 : c + 12],
            cues=cognitive[..., c + 12 : c + 15],
        )

    def support(self, support_fields):
        return (torch.softmax(self.theta_rho, dim=0) * support_fields).sum(dim=-1)

    def admit(self, rho, gamma, valid):
        hard = valid.bool()
        if self.use_admission:
            if self.use_support:
                hard = hard & rho.ge(self.support_threshold)
            if self.use_confidence:
                hard = hard & gamma.ge(self.confidence_threshold)
        if self.admission_mode == "hard" or not self.use_admission:
            return hard, hard.float()
        soft = valid.float()
        if self.use_support:
            soft = soft * torch.sigmoid(self.admission_temp * (rho - self.support_threshold))
        if self.use_confidence:
            soft = soft * torch.sigmoid(self.admission_temp * (gamma - self.confidence_threshold))
        if self.admission_mode == "soft":
            return soft.ge(0.5), soft
        if self.admission_mode == "straight_through":
            gate = soft + (hard.float() - soft).detach()
            return hard, gate
        raise ValueError(f"Unknown admission_mode: {self.admission_mode}")

    def _uniform_peak_prior(self, llm_label, peak=0.5):
        other = (1.0 - peak) / max(self.classes - 1, 1)
        prior = torch.full(
            llm_label.shape + (self.classes,),
            other,
            dtype=torch.float,
            device=llm_label.device,
        )
        prior.scatter_(-1, llm_label.unsqueeze(-1), peak)
        return prior

    def fuse_from_encoded(
        self,
        states,
        stacked,
        h_base,
        base_logits,
        cognitive,
        valid,
        admitted_override=None,
        base_logits_override=None,
        proposal_reliability=None,
        proposal_field_means=None,
        modalities_only=False,
    ):
        if modalities_only and self.fusion_mode != "ecra":
            raise ValueError("the modalities-only proposal requires the ECRA fusion layer")
        fields = self.unpack(cognitive)
        eff_base_logits = base_logits if base_logits_override is None else base_logits_override
        base_pred = eff_base_logits.argmax(dim=-1)
        llm_label = fields["prior"].argmax(dim=-1)
        agreement = base_pred.eq(llm_label)

        prior_eff = (
            fields["prior"]
            if self.use_confidence
            else self._uniform_peak_prior(llm_label, peak=0.5)
        )
        gamma = fields["gamma"] if self.use_confidence else torch.ones_like(fields["gamma"])
        gamma_feat = (
            fields["gamma"] if self.use_confidence else torch.zeros_like(fields["gamma"])
        )
        support_feat = (
            fields["support_fields"]
            if self.use_support
            else torch.zeros_like(fields["support_fields"])
        )
        rho = (
            self.support(fields["support_fields"])
            if self.use_support
            else torch.ones_like(fields["gamma"])
        )
        rho_feat = rho if self.use_support else torch.zeros_like(fields["gamma"])
        appraisal_feat = (
            fields["appraisal"]
            if self.use_vad_hints
            else torch.zeros_like(fields["appraisal"])
        )
        hints_feat = (
            fields["hints"] if self.use_vad_hints else torch.zeros_like(fields["hints"])
        )
        cues_feat = (
            fields["cues"] if self.use_vad_hints else torch.zeros_like(fields["cues"])
        )
        fields_eff = dict(
            prior=prior_eff,
            appraisal=appraisal_feat,
            hints=hints_feat,
            gamma=gamma,
            support_fields=support_feat,
            cues=cues_feat,
        )

        if self.trust_mode == "continuous":
            tau = valid.float() * rho * gamma
        elif self.use_support and self.use_confidence:
            tau = gamma * (1.0 - self.alpha_trust + self.alpha_trust * rho)
        elif self.use_support:
            tau = rho
        elif self.use_confidence:
            tau = gamma
        else:
            tau = torch.ones_like(fields["gamma"])

        if admitted_override is not None:
            admitted = admitted_override.bool()
            admit_gate = admitted.float()
        else:
            admitted, admit_gate = self.admit(rho, gamma, valid)
        if self.skip_agreements:
            admitted = admitted & ~agreement
            admit_gate = admit_gate * (~agreement).float()

        if self.fusion_mode == "logit_fusion":
            log_llm = prior_eff.clamp(min=1e-12).log()
            eta = admit_gate * self.logit_kappa
            if self.consensus_preserving:
                eta = consensus_preserving_step(
                    eff_base_logits, log_llm, eta, agreement, eps=self.consensus_eps
                )
            logits = (1.0 - eta.unsqueeze(-1)) * eff_base_logits + eta.unsqueeze(-1) * log_llm
            return dict(
                logits=logits,
                rel_logits=log_llm,
                h_final=h_base,
                h_rel=h_base,
                delta=torch.zeros_like(h_base),
                eta=eta,
                xi=torch.full_like(eta, self.logit_kappa),
                tau=tau,
                rho=rho,
                gamma=gamma,
                admitted=admitted,
                agreement=agreement,
                llm_label=llm_label,
                fields=fields_eff,
            )

        proposal_prior, proposal_gamma, proposal_support, proposal_tau = prior_eff, gamma_feat, support_feat, tau
        if proposal_reliability is not None:
            mean_gamma, mean_support = proposal_reliability
            proposal_prior = self._uniform_peak_prior(llm_label, max(mean_gamma, 1 / self.classes + 1e-6))
            proposal_gamma = torch.full_like(gamma_feat, mean_gamma)
            proposal_support = mean_support.to(support_feat).expand_as(support_feat)
            proposal_rho = self.support(proposal_support)
            proposal_tau = proposal_gamma * (1 - self.alpha_trust + self.alpha_trust * proposal_rho)

        if proposal_field_means is not None:
            appraisal_feat, hints_feat, cues_feat = (
                proposal_field_means[name].to(value).expand_as(value)
                for name, value in (("appraisal", appraisal_feat), ("hints", hints_feat), ("cues", cues_feat))
            )
        if modalities_only:
            h_c = torch.zeros_like(h_base)
        else:
            cognitive_in = torch.cat(
                [proposal_prior, appraisal_feat, hints_feat, proposal_gamma.unsqueeze(-1), proposal_support, cues_feat],
                dim=-1,
            )
            h_c = self.psi(cognitive_in)
        beta = None
        if self.fusion_mode == "e2e_gate":
            proposal_features = [h_base, h_c]
            if self.e2e_use_cache_fields:
                proposal_features.append(cognitive_in)
            delta = torch.tanh(self.e2e_delta(torch.cat(proposal_features, dim=-1)))
            h_rel = h_base + delta
        else:
            o = self.source_gate(torch.cat(states + [h_c], dim=-1))
            if not modalities_only:
                b = self.hint_gate(
                    torch.cat([hints_feat, proposal_tau.unsqueeze(-1)], dim=-1)
                ) + self.vad_gate(torch.cat([appraisal_feat, cues_feat], dim=-1))
                o = o + b
            blocked = torch.zeros_like(o, dtype=torch.bool)
            blocked[..., 3] = True if modalities_only else ~admitted
            beta = torch.softmax(o.masked_fill(blocked, -math.inf), dim=-1)
            h_rel = (
                beta[..., :3].unsqueeze(-1) * stacked
            ).sum(dim=-2) + beta[..., 3:] * h_c
            delta = h_rel - h_base
        rel_logits = self.classifier(h_rel)

        if self.fusion_mode in ("e2e_gate", "e2e_eta_gate"):
            gate_features = [h_base, h_c]
            if self.e2e_use_cache_fields:
                gate_features.append(cognitive_in)
            else:
                gate_features.extend([
                    rho_feat.unsqueeze(-1),
                    gamma_feat.unsqueeze(-1),
                    hints_feat,
                    appraisal_feat,
                    cues_feat,
                ])
            gate_feat = torch.cat(gate_features, dim=-1)
            xi = torch.sigmoid(self.e2e_eta_mlp(gate_feat)).squeeze(-1)
            eta = admit_gate * xi
        elif self.fusion_mode == "trust_mlp":
            xi = torch.sigmoid(self.theta_eta) * (
                0.5
                + 0.5
                * torch.sigmoid(
                    self.trust_mod_mlp(torch.stack([gamma_feat, rho_feat], dim=-1)).squeeze(-1)
                )
            )
            eta = admit_gate * tau * xi
        elif self.fusion_mode == "no_trust_scaling":
            xi = torch.sigmoid(self.theta_eta) * (
                0.5
                + 0.5
                * torch.sigmoid(
                    self.step_gate(torch.stack([gamma_feat, rho_feat], dim=-1)).squeeze(-1)
                )
            )
            eta = admit_gate * xi
        elif self.fusion_mode == "fixed_cap":
            xi = torch.sigmoid(self.theta_eta) * (
                0.5
                + 0.5
                * torch.sigmoid(
                    self.step_gate(torch.stack([gamma_feat, rho_feat], dim=-1)).squeeze(-1)
                )
            )
            eta = admit_gate * torch.clamp(tau * xi, max=self.fixed_cap)
        else:
            xi = torch.sigmoid(self.theta_eta) * (
                0.5
                + 0.5
                * torch.sigmoid(
                    self.step_gate(torch.stack([gamma_feat, rho_feat], dim=-1)).squeeze(-1)
                )
            )
            eta = admit_gate * tau * xi

        if self.consensus_preserving and self.use_residual:
            eta = consensus_preserving_step(
                eff_base_logits, rel_logits, eta, agreement, eps=self.consensus_eps
            )

        h_final = (
            h_base + eta.unsqueeze(-1) * delta
            if self.use_residual
            else torch.where(admitted.unsqueeze(-1), h_rel, h_base)
        )
        if base_logits_override is None:
            logits = self.classifier(h_final)
        elif self.use_residual:
            fused = (1.0 - eta.unsqueeze(-1)) * eff_base_logits + eta.unsqueeze(-1) * rel_logits
            logits = torch.where(admitted.unsqueeze(-1), fused, eff_base_logits)
        else:
            logits = torch.where(admitted.unsqueeze(-1), rel_logits, eff_base_logits)
        result = dict(
            logits=logits,
            rel_logits=rel_logits,
            h_final=h_final,
            h_rel=h_rel,
            delta=delta,
            eta=eta,
            xi=xi,
            tau=tau,
            rho=rho,
            gamma=gamma,
            admitted=admitted,
            agreement=agreement,
            llm_label=llm_label,
            fields=fields_eff,
        )
        if beta is not None:
            result["beta"] = beta
        return result

    def predict_fused_logits(self, states, stacked, h_base, base_logits, cognitive, valid, skip_agreements=False):
        """Run the fusion head only on turns updated by a hard-admission inference policy."""
        if self.admission_mode != "hard":
            raise ValueError("selective inference requires hard admission")
        fields = self.unpack(cognitive)
        admitted, _ = self.admit(self.support(fields["support_fields"]), fields["gamma"], valid)
        if skip_agreements or self.skip_agreements:
            admitted = admitted & (base_logits.argmax(dim=-1) != fields["prior"].argmax(dim=-1))
        indices = admitted.flatten().nonzero(as_tuple=True)[0]
        if indices.numel() == 0:
            return base_logits
        selected_valid = valid.flatten().index_select(0, indices)
        flat_logits = base_logits.flatten(0, 1)
        fused = self.fuse_from_encoded(
            [state.flatten(0, 1).index_select(0, indices) for state in states],
            stacked.flatten(0, 1).index_select(0, indices), h_base.flatten(0, 1).index_select(0, indices),
            flat_logits.index_select(0, indices), cognitive.flatten(0, 1).index_select(0, indices),
            selected_valid, admitted_override=selected_valid,
        )
        return flat_logits.index_copy(0, indices, fused["logits"]).view_as(base_logits)

    def forward(self, batch, replay_admission=False):
        states, stacked, mu, h_base, aux = self.encode_with_aux(batch)
        out = dict(
            mu=mu,
            h_base=h_base,
            base_logits=self.classifier(h_base),
            branch_logits={
                m: self.branch_heads[m](state) for m, state in zip(MODALITIES, states)
            },
        )
        out.update(aux)
        if self.base_only:
            out.update(logits=out["base_logits"], h_final=h_base)
            return out

        out.update(
            self.fuse_from_encoded(
                states,
                stacked,
                h_base,
                out["base_logits"],
                batch["cognitive"],
                batch["valid"],
            )
        )
        if replay_admission:
            unfiltered = self.fuse_from_encoded(
                states, stacked, h_base, out["base_logits"], batch["cognitive"],
                batch["valid"], admitted_override=batch["valid"],
            )
            out["unfiltered_logits"] = unfiltered["logits"]
        return out
