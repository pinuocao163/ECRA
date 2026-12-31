import copy
import json
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from .cache import corrupt_cognitive_turn_
from .consensus import (
    consensus_breaking_breakdown,
    recognizer_degradation_sweep,
)
from .data import LABELS, class_vad_prototypes, make_loader
from .losses import total_loss
from .model import ECRA, MODALITIES


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def classification_metrics(labels, predictions, classes):
    indices = list(range(classes))
    return dict(
        accuracy=100 * accuracy_score(labels, predictions),
        weighted_f1=100 * f1_score(labels, predictions, average="weighted", zero_division=0),
        macro_f1=100 * f1_score(labels, predictions, average="macro", zero_division=0),
        class_f1=(
            100 * f1_score(labels, predictions, average=None, labels=indices, zero_division=0)
        ).tolist(),
        confusion=confusion_matrix(labels, predictions, labels=indices).tolist(),
    )


def confusable_matrix(pairs, classes, device):
    matrix = torch.zeros(classes, classes, dtype=torch.bool, device=device)
    for a, b in pairs:
        matrix[a, b] = matrix[b, a] = True
    return matrix


def move_batch(batch, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def run_epoch(model, loader, config, confusable, device, optimizer=None, vad_prototypes=None):
    training = optimizer is not None
    model.train(training)
    totals, count = {}, 0
    labels, predictions = [], []
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = move_batch(batch, device)
            out = model(batch)
            loss, parts = total_loss(
                out, batch, config, confusable, class_vad_prototypes=vad_prototypes
            )
            if training:
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss: {parts}")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            size = int(batch["mask"].sum())
            count += size
            totals["loss"] = totals.get("loss", 0.0) + float(loss) * size
            for key, value in parts.items():
                totals[key] = totals.get(key, 0.0) + float(value) * size
            labels.append(batch["label"][batch["mask"]].cpu().numpy())
            predictions.append(out["logits"][batch["mask"]].argmax(dim=-1).cpu().numpy())
    metrics = classification_metrics(
        np.concatenate(labels), np.concatenate(predictions), model.classes
    )
    metrics.update({key: value / count for key, value in totals.items()})
    return metrics


class AdmissionTracker:
    def __init__(self, cache, vids, model):
        self.fields = model.unpack(torch.cat([cache[vid]["cognitive"] for vid in vids]))
        self.valid = torch.cat([cache[vid]["valid"] for vid in vids])
        self.rejected_before = torch.zeros_like(self.valid, dtype=torch.bool)
        self.reentered = torch.zeros_like(self.valid, dtype=torch.bool)
        self.admitted = torch.zeros_like(self.valid, dtype=torch.bool)

    @torch.no_grad()
    def update(self, model):
        device = model.theta_rho.device
        fields = self.fields
        gamma = (
            fields["gamma"].to(device)
            if model.use_confidence
            else torch.ones_like(self.valid, device=device)
        )
        rho = (
            model.support(fields["support_fields"].to(device))
            if model.use_support
            else torch.ones_like(self.valid, device=device)
        )
        admitted, _ = model.admit(rho, gamma, self.valid.to(device))
        admitted = admitted.cpu()
        self.reentered |= admitted & self.rejected_before
        self.rejected_before |= ~admitted & self.valid.bool()
        self.admitted = admitted
        return dict(
            admission_rate=float(admitted.float().sum() / self.valid.sum()),
            reentry_rate=float(self.reentered.float().sum() / self.valid.sum()),
        )


def fit(
    features,
    train_vids,
    val_vids,
    config,
    cache,
    pairs,
    seed,
    device,
    destination=None,
    base_only=False,
    log_prefix="",
):
    seed_everything(seed)
    model = ECRA(config, base_only=base_only).to(device)
    if config.get("freeze_backbone") and not base_only and config.get("backbone_checkpoint"):
        ckpt_path = Path(config["backbone_checkpoint"]) / str(seed) / "best.pt"
        state = torch.load(ckpt_path, map_location=device, weights_only=False)["state"]
        _, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"not a backbone checkpoint: {unexpected}")
        model.set_backbone_frozen(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        trainable, lr=config["lr"], weight_decay=config["weight_decay"]
    )
    train_loader = make_loader(features, train_vids, config, cache, seed=seed)
    val_loader = make_loader(features, val_vids, config, cache)
    classes = len(LABELS[config["dataset"]])
    confusable = confusable_matrix(pairs, classes, device)
    vad_prototypes = (
        torch.tensor(class_vad_prototypes(config["dataset"]), device=device)
        if not config.get("use_vad_hints", True)
        else None
    )
    tracker = None if base_only else AdmissionTracker(cache, train_vids, model)
    best = dict(score=-1.0, epoch=0)
    best_state = None
    best_admitted = None
    history = []
    if destination is not None:
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, config["epochs"] + 1):
        started = time.time()
        train_metrics = run_epoch(
            model, train_loader, config, confusable, device, optimizer, vad_prototypes=vad_prototypes
        )
        train_seconds = time.time() - started
        val_metrics = run_epoch(
            model, val_loader, config, confusable, device, vad_prototypes=vad_prototypes
        )
        entry = dict(
            epoch=epoch,
            seconds=train_seconds,
            train=train_metrics,
            validation=val_metrics,
        )
        if tracker is not None:
            entry["admission"] = tracker.update(model)
        history.append(entry)
        if val_metrics["weighted_f1"] > best["score"]:
            best = dict(
                score=val_metrics["weighted_f1"],
                epoch=epoch,
                admission=entry.get("admission"),
            )
            best_state = copy.deepcopy(
                {key: value.cpu() for key, value in model.state_dict().items()}
            )
            if tracker is not None:
                best_admitted = tracker.admitted.nonzero().flatten().tolist()
        print(
            f"{log_prefix}epoch {epoch}/{config['epochs']} "
            f"train_loss {train_metrics['loss']:.4f} "
            f"train_f1 {train_metrics['weighted_f1']:.2f} "
            f"val_f1 {val_metrics['weighted_f1']:.2f} "
            f"best {best['score']:.2f}@{best['epoch']} "
            f"time {train_seconds:.2f}s"
            + (
                f" admit {entry['admission']['admission_rate']:.4f}"
                if tracker is not None
                else ""
            ),
            flush=True,
        )
    model.load_state_dict(best_state)
    if destination is not None:
        torch.save(
            dict(state=best_state, config=config, best=best, base_only=base_only, seed=seed),
            destination / "best.pt",
        )
        (destination / "best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
        if best_admitted is not None:
            (destination / "train_admission.json").write_text(json.dumps(best_admitted), encoding="utf-8")
        with open(destination / "history.jsonl", "w", encoding="utf-8") as handle:
            for entry in history:
                handle.write(json.dumps(entry) + "\n")
    return model, best


@torch.no_grad()
def collect_predictions(model, loader, device, replay_admission=False):
    model.eval()
    rows = []
    weights = model.classifier.weight.detach()
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch, replay_admission=True) if replay_admission else model(batch)
        positions = batch["mask"].nonzero(as_tuple=False)
        base_logits = out["base_logits"]
        final_logits = out["logits"]
        base_probs = torch.softmax(base_logits, dim=-1)
        base_max_prob = base_probs.max(dim=-1).values
        base_entropy = -(base_probs * base_probs.clamp_min(1e-12).log()).sum(dim=-1)
        top = base_logits.topk(2, dim=-1).values
        margin = top[..., 0] - top[..., 1]
        base_prediction = base_logits.argmax(dim=-1)
        difference = (weights.unsqueeze(0) - weights[base_prediction.view(-1)].unsqueeze(1)).norm(dim=-1)
        difference = difference.max(dim=-1).values.view(base_prediction.shape)
        rel_logits = out.get("rel_logits")
        rel_probs = torch.softmax(rel_logits, dim=-1) if rel_logits is not None else None
        for index, turn in positions.tolist():
            row = dict(
                vid=batch["vid"][index],
                series=batch["series"][index],
                turn_id=turn,
                label=int(batch["label"][index, turn]),
                prediction=int(final_logits[index, turn].argmax()),
                reference_prediction=int(base_prediction[index, turn]),
                reference_margin=float(margin[index, turn]),
                reference_max_prob=float(base_max_prob[index, turn]),
                reference_entropy=float(base_entropy[index, turn]),
                base_probs=base_probs[index, turn].tolist(),
                base_logits=base_logits[index, turn].tolist(),
                final_logits=final_logits[index, turn].tolist(),
                classifier_norm=float(difference[index, turn]),
            )
            if "fields" in out:
                eta = float(out["eta"][index, turn])
                mu = out["mu"][index, turn]
                llm_label = int(out["fields"]["prior"][index, turn].argmax())
                row.update(
                    valid=bool(batch["valid"][index, turn]),
                    llm_label=llm_label,
                    llm_prior=out["fields"]["prior"][index, turn].tolist(),
                    appraisal=out["fields"]["appraisal"][index, turn].tolist(),
                    hints=out["fields"]["hints"][index, turn].tolist(),
                    cues=out["fields"]["cues"][index, turn].tolist(),
                    agreement=(int(base_prediction[index, turn]) == llm_label),
                    gamma=float(out["fields"]["gamma"][index, turn]),
                    rho=float(out["rho"][index, turn]),
                    tau=float(out["tau"][index, turn]),
                    admitted=bool(out["admitted"][index, turn]),
                    eta=eta,
                    xi=float(out["xi"][index, turn]),
                    proposal_distance=float(out["delta"][index, turn].norm()),
                )
                if rel_logits is not None:
                    row["rel_logits"] = rel_logits[index, turn].tolist()
                    row["rel_probs"] = rel_probs[index, turn].tolist()
                if "unfiltered_logits" in out:
                    row["unfiltered_prediction"] = int(out["unfiltered_logits"][index, turn].argmax())
                if "beta" in out:
                    beta = out["beta"][index, turn]
                    effective = (1 - eta) * mu + eta * beta[:3]
                    row["effective_weights"] = effective.tolist() + [eta * float(beta[3])]
                if "self_consistency" in batch:
                    sc_val = float(batch["self_consistency"][index, turn])
                    if np.isfinite(sc_val):
                        row["self_consistency"] = sc_val
            rows.append(row)
    return rows


def margin_quartile_harm(rows, pool, final, labels):
    order = sorted(
        np.flatnonzero(pool),
        key=lambda i: (rows[i]["reference_margin"], str(rows[i]["vid"]), rows[i]["turn_id"]),
    )
    if len(order) < 4:
        return None
    return [
        100 * float((final[chunk] != labels[chunk]).mean())
        for chunk in np.array_split(np.asarray(order), 4)
    ]


def auroc(correct, score):
    return float(roc_auc_score(correct, score)) if 0 < correct.sum() < correct.size else None


def mechanism_metrics(rows, confidence_threshold=0.85):
    labels = np.asarray([r["label"] for r in rows])
    final = np.asarray([r["prediction"] for r in rows])
    reference = np.asarray([r["reference_prediction"] for r in rows])
    metrics = dict(
        beneficial_flips=int(((reference != labels) & (final == labels)).sum()),
        harmful_flips=int(((reference == labels) & (final != labels)).sum()),
        correct_reference=int((reference == labels).sum()),
        correct_final=int((final == labels).sum()),
    )
    if "admitted" not in rows[0]:
        return metrics
    valid = np.asarray([r["valid"] for r in rows])
    admitted = np.asarray([r["admitted"] for r in rows])
    llm = np.asarray([r["llm_label"] for r in rows])
    gamma = np.asarray([r["gamma"] for r in rows])
    rho = np.asarray([r["rho"] for r in rows])
    tau = np.asarray([r["tau"] for r in rows])
    eta = np.asarray([r["eta"] for r in rows])
    distance = np.asarray([r["proposal_distance"] for r in rows])
    margin = np.asarray([r["reference_margin"] for r in rows])
    norm = np.asarray([r["classifier_norm"] for r in rows])
    correct = (llm == labels) & valid
    rejected = valid & ~admitted
    harmful_pool = valid & (llm != labels) & (gamma >= confidence_threshold) & (reference == labels)
    certified_pool = admitted & (reference == labels)
    certified = tau * norm * distance < margin
    metrics.update(
        valid_annotations=int(valid.sum()),
        admitted=int(admitted.sum()),
        admission_rate=100 * float(admitted.sum() / max(valid.sum(), 1)),
        admitted_correct=int((correct & admitted).sum()),
        rejected_correct=int((correct & rejected).sum()),
        rejected=int(rejected.sum()),
        label_accuracy_all=100 * float(correct.sum() / max(valid.sum(), 1)),
        label_accuracy_admitted=100 * float((correct & admitted).sum() / max(admitted.sum(), 1)),
        label_accuracy_rejected=100 * float((correct & rejected).sum() / max(rejected.sum(), 1)),
        auroc_rho=auroc(correct[valid], rho[valid]),
        auroc_gamma=auroc(correct[valid], gamma[valid]),
        auroc_tau=auroc(correct[valid], tau[valid]),
        mean_update_norm=float((eta * distance)[admitted].mean()) if admitted.any() else 0.0,
        confident_wrong_correct_reference=int(harmful_pool.sum()),
        confident_wrong_harmful=int((harmful_pool & (final != labels)).sum()),
        conditional_harm_rate=(
            100 * float((harmful_pool & (final != labels)).sum() / harmful_pool.sum())
            if harmful_pool.any()
            else None
        ),
        certified_share=(
            100 * float((certified_pool & certified).sum() / certified_pool.sum())
            if certified_pool.any()
            else None
        ),
        harm_rate_by_margin_quartile=margin_quartile_harm(rows, certified_pool, final, labels),
        consensus_breaking=consensus_breaking_breakdown(rows),
    )
    return metrics


def evaluate(model, features, vids, config, cache, device, destination=None, name="test"):
    classes = len(LABELS[config["dataset"]])
    rows = collect_predictions(
        model, make_loader(features, vids, config, cache), device,
        replay_admission=(name == "val" and destination is not None),
    )
    labels = [r["label"] for r in rows]
    metrics = classification_metrics(labels, [r["prediction"] for r in rows], classes)
    metrics["reference"] = classification_metrics(
        labels, [r["reference_prediction"] for r in rows], classes
    )
    metrics.update(mechanism_metrics(rows, confidence_threshold=config["confidence_threshold"]))
    if destination is not None:
        destination = Path(destination)
        (destination / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        with open(destination / f"{name}_predictions.jsonl", "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    return metrics, rows


def select_admission_thresholds(
    val_rows,
    rho_grid=(0.40, 0.50, 0.60, 0.70, 0.80),
    gamma_grid=(0.70, 0.75, 0.80, 0.85, 0.90, 0.95),
):
    """Choose thresholds by mean validation W-F1 across seed runs."""
    if not val_rows or not rho_grid or not gamma_grid:
        raise ValueError("threshold selection requires validation predictions and a nonempty grid")
    runs = [val_rows] if isinstance(val_rows[0], dict) else val_rows
    arrays = []
    for seed_rows in runs:
        if not seed_rows:
            raise ValueError("each seed needs validation predictions")
        labels = np.asarray([r["label"] for r in seed_rows])
        base = np.asarray([r["reference_prediction"] for r in seed_rows])
        valid = np.asarray([bool(r.get("valid", False)) for r in seed_rows])
        rho = np.asarray([float(r.get("rho", 0.0)) for r in seed_rows])
        gamma = np.asarray([float(r.get("gamma", 0.0)) for r in seed_rows])
        eligible = valid & (rho >= min(rho_grid)) & (gamma >= min(gamma_grid))
        if any(
            candidate and "unfiltered_prediction" not in row and not row.get("admitted", False)
            for row, candidate in zip(seed_rows, eligible)
        ):
            raise ValueError("validation rows lack unfiltered predictions; rerun checkpoint evaluation on val")
        final = np.asarray([r.get("unfiltered_prediction", r["prediction"]) for r in seed_rows])
        arrays.append((labels, base, valid, rho, gamma, final))

    best = None
    for dr in rho_grid:
        for dg in gamma_grid:
            seed_scores = []
            for labels, base, valid, rho, gamma, final in arrays:
                admit = valid & (rho >= dr) & (gamma >= dg)
                seed_scores.append(100.0 * f1_score(labels, np.where(admit, final, base), average="weighted", zero_division=0))
            score = float(np.mean(seed_scores))
            if best is None or score > best["weighted_f1"]:
                best = dict(delta_rho=float(dr), delta_gamma=float(dg), weighted_f1=score,
                            weighted_f1_by_seed=seed_scores)
    return best


@torch.no_grad()
def evaluate_appraisal_hint_permutation(
    model, features, vids, config, cache, device, n_permutations=10, seed=42
):
    """Permute appraisals and hints (with derived cues) among admitted turns sharing an LLM label.

    Matches Appendix E ('Where the proposal breaks a label'): all other fields (LLM label/prior,
    gamma, support fields, admission, and model weights) stay fixed.
    """
    base_rows = collect_predictions(model, make_loader(features, vids, config, cache), device)
    base_cb = consensus_breaking_breakdown(base_rows)
    base_q_agree = float(base_cb["agree"]["harm_rate"])
    agree_correct_count = sum(
        1
        for row in base_rows
        if row.get("admitted", False)
        and int(row["reference_prediction"]) == int(row.get("llm_label", -1))
        and int(row["reference_prediction"]) == int(row["label"])
    )

    c = model.classes
    groups = {}
    for row in base_rows:
        if row.get("admitted", False):
            groups.setdefault(int(row["llm_label"]), []).append((row["vid"], int(row["turn_id"])))

    rng = np.random.RandomState(seed)
    perm_q_agrees = []
    perm_harms = []
    for _ in range(n_permutations):
        perm_cache = {
            vid: dict(cognitive=entry["cognitive"].clone(), valid=entry["valid"].clone())
            for vid, entry in cache.items()
        }
        for positions in groups.values():
            if len(positions) < 2:
                continue
            order = rng.permutation(len(positions))
            orig_app_hints = [
                cache[v]["cognitive"][t, c : c + 7].clone() for v, t in positions
            ]
            orig_cues = [
                cache[v]["cognitive"][t, c + 12 : c + 15].clone() for v, t in positions
            ]
            for dst_idx, src_idx in enumerate(order.tolist()):
                dv, dt = positions[dst_idx]
                perm_cache[dv]["cognitive"][dt, c : c + 7] = orig_app_hints[src_idx]
                perm_cache[dv]["cognitive"][dt, c + 12 : c + 15] = orig_cues[src_idx]
        perm_rows = collect_predictions(
            model, make_loader(features, vids, config, perm_cache), device
        )
        perm_cb = consensus_breaking_breakdown(perm_rows)
        perm_q_agrees.append(float(perm_cb["agree"]["harm_rate"]))
        perm_harms.append(int(perm_cb["agree"]["harms"]))

    mean_perm_q = float(np.mean(perm_q_agrees)) if perm_q_agrees else base_q_agree
    base_agree_harms = int(base_cb["agree"]["harms"])
    total_added_harms = int(sum(h - base_agree_harms for h in perm_harms))
    total_correct_evals = int(len(perm_harms) * agree_correct_count)
    return dict(
        n_permutations=int(n_permutations),
        agree_correct_count=int(agree_correct_count),
        total_added_harms=total_added_harms,
        total_correct_agreement_evals=total_correct_evals,
        base_agree_harm_rate_pct=base_q_agree,
        permuted_agree_harm_rate_pct=mean_perm_q,
        delta_harms_per_100_correct_agreements=mean_perm_q - base_q_agree,
        base_agree_harms=base_agree_harms,
        permuted_agree_harms_mean=float(np.mean(perm_harms)) if perm_harms else float(base_agree_harms),
        per_permutation_harm_rates=perm_q_agrees,
    )


@torch.no_grad()
def run_causal_audit(
    model, features, vids, config, cache, device, max_dialogues=None, seed=42
):
    """Verify strict causal isolation via truncation and future-turn replacement.

    Matches Appendix F ('Causal baselines'): truncating or replacing future turns must change
    no prediction and leave past logits invariant up to numerical tolerance.
    """
    model.eval()
    vids_list = list(vids)
    if max_dialogues is not None and len(vids_list) > max_dialogues:
        rng_sel = np.random.RandomState(seed)
        chosen = rng_sel.choice(len(vids_list), size=max_dialogues, replace=False)
        vids_list = [vids_list[i] for i in sorted(chosen.tolist())]

    rng = np.random.RandomState(seed)
    max_delta_trunc = 0.0
    max_delta_replace = 0.0
    changed_trunc = 0
    changed_replace = 0
    checked_prefixes = 0

    for vid in vids_list:
        loader = make_loader(features, [vid], config, cache)
        batch = move_batch(next(iter(loader)), device)
        length = int(batch["mask"].sum())
        if length < 2:
            continue
        full_out = model(batch)
        full_logits = full_out["logits"][0, :length]
        full_preds = full_logits.argmax(dim=-1)

        for cut in range(1, length):
            checked_prefixes += 1
            trunc_batch = {
                k: (v[:, :cut] if torch.is_tensor(v) and v.dim() >= 2 else v)
                for k, v in batch.items()
            }
            trunc_logits = model(trunc_batch)["logits"][0, :cut]
            diff_t = float((full_logits[:cut] - trunc_logits).abs().max().item())
            max_delta_trunc = max(max_delta_trunc, diff_t)
            changed_trunc += int((full_preds[:cut] != trunc_logits.argmax(dim=-1)).sum().item())

            rep_batch = {
                k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()
            }
            for mod in MODALITIES:
                noise = torch.tensor(
                    rng.randn(*rep_batch[mod][:, cut:].shape),
                    dtype=rep_batch[mod].dtype,
                    device=device,
                )
                rep_batch[mod][:, cut:] = rep_batch[mod][:, cut:] + 5.0 * noise
            rep_batch["speaker"][:, cut:] = (rep_batch["speaker"][:, cut:] + 1) % max(
                int(config["speakers"]), 1
            )
            if "cognitive" in rep_batch:
                rep_batch["cognitive"][:, cut:] = 0.0
                rep_batch["valid"][:, cut:] = 0.0
            rep_logits = model(rep_batch)["logits"][0, :cut]
            diff_r = float((full_logits[:cut] - rep_logits).abs().max().item())
            max_delta_replace = max(max_delta_replace, diff_r)
            changed_replace += int((full_preds[:cut] != rep_logits.argmax(dim=-1)).sum().item())

    max_delta = max(max_delta_trunc, max_delta_replace)
    changed = changed_trunc + changed_replace
    return dict(
        n_dialogues=len(vids_list),
        n_prefixes_checked=checked_prefixes,
        max_abs_delta_logit=float(max_delta),
        max_abs_delta_truncation=float(max_delta_trunc),
        max_abs_delta_replacement=float(max_delta_replace),
        n_changed_predictions=int(changed),
        passed=(changed == 0 and max_delta < 1e-4),
    )


@torch.no_grad()
def _cache_encoded_batches(model, features, vids, config, cache, device):
    """Encode dialogue batches once so degradation sweeps only re-run the fusion head."""
    model.eval()
    loader = make_loader(features, vids, config, cache)
    encoded_batches = []
    rows = []
    weights = model.classifier.weight.detach()
    flat_offset = 0

    for batch in loader:
        batch = move_batch(batch, device)
        states, stacked, mu, h_base, _ = model.encode_with_aux(batch)
        base_logits = model.classifier(h_base)
        fused_clean = model.fuse_from_encoded(
            states,
            stacked,
            h_base,
            base_logits,
            batch["cognitive"],
            batch["valid"],
        )
        positions = batch["mask"].nonzero(as_tuple=False)
        flat_indices = []
        base_probs = torch.softmax(base_logits, dim=-1)
        top = base_logits.topk(2, dim=-1).values
        margin = top[..., 0] - top[..., 1]
        base_pred = base_logits.argmax(dim=-1)
        rel_logits = fused_clean["rel_logits"]
        diff_w = (weights.unsqueeze(0) - weights[base_pred.view(-1)].unsqueeze(1)).norm(dim=-1)
        diff_w = diff_w.max(dim=-1).values.view(base_pred.shape)

        for idx, turn in positions.tolist():
            flat_indices.append((idx, turn))
            llm_label = int(fused_clean["fields"]["prior"][idx, turn].argmax())
            rows.append(
                dict(
                    vid=batch["vid"][idx],
                    series=batch["series"][idx],
                    turn_id=turn,
                    label=int(batch["label"][idx, turn]),
                    prediction=int(fused_clean["logits"][idx, turn].argmax()),
                    reference_prediction=int(base_pred[idx, turn]),
                    reference_margin=float(margin[idx, turn]),
                    base_probs=base_probs[idx, turn].tolist(),
                    base_logits=base_logits[idx, turn].tolist(),
                    rel_logits=rel_logits[idx, turn].tolist(),
                    final_logits=fused_clean["logits"][idx, turn].tolist(),
                    classifier_norm=float(diff_w[idx, turn]),
                    valid=bool(batch["valid"][idx, turn]),
                    llm_label=llm_label,
                    agreement=(int(base_pred[idx, turn]) == llm_label),
                    gamma=float(fused_clean["fields"]["gamma"][idx, turn]),
                    rho=float(fused_clean["rho"][idx, turn]),
                    tau=float(fused_clean["tau"][idx, turn]),
                    admitted=bool(fused_clean["admitted"][idx, turn]),
                    eta=float(fused_clean["eta"][idx, turn]),
                    xi=float(fused_clean["xi"][idx, turn]),
                )
            )
        encoded_batches.append(
            dict(
                states=states,
                stacked=stacked,
                h_base=h_base,
                base_logits=base_logits,
                cognitive=batch["cognitive"],
                valid=batch["valid"],
                admitted=fused_clean["admitted"],
                positions=flat_indices,
                start=flat_offset,
                end=flat_offset + len(flat_indices),
            )
        )
        flat_offset += len(flat_indices)
    return encoded_batches, rows


def _valid_training_annotation_fields(model, cache, train_vids):
    training = [cache[vid]["cognitive"][cache[vid]["valid"].bool()] for vid in train_vids]
    if not any(len(turns) for turns in training):
        raise ValueError("valid training annotations are required to estimate field means")
    return model.unpack(torch.cat(training))


@torch.no_grad()
def replay_reliability_routes(model, features, splits, config, cache, device):
    """Cross the proposal and step inputs on an all-valid-turn fusion checkpoint."""
    if (model.base_only or model.use_admission or model.skip_agreements or model.consensus_preserving
            or model.fusion_mode != "no_trust_scaling" or not model.use_residual
            or not model.use_support or not model.use_confidence or model.trust_mode != "default"):
        raise ValueError("Table 19 requires the unfiltered SDT checkpoint with learned steps")
    training_fields = _valid_training_annotation_fields(model, cache, splits["train"])
    gamma = float(training_fields["gamma"].mean())
    support = training_fields["support_fields"].mean(dim=0)
    encoded, rows = _cache_encoded_batches(model, features, splits["test"], config, cache, device)
    valid = np.asarray([row["valid"] for row in rows], dtype=bool)
    if not valid.any():
        raise ValueError("Table 19 requires valid test annotations to estimate the mean step")
    mean_step = float(np.mean([row["eta"] for row in rows if row["valid"]]))
    rel_constant = []
    for batch in encoded:
        out = model.fuse_from_encoded(
            batch["states"], batch["stacked"], batch["h_base"], batch["base_logits"],
            batch["cognitive"], batch["valid"], proposal_reliability=(gamma, support),
        )
        logits = out["rel_logits"].cpu().numpy()
        rel_constant.extend(logits[b, t] for b, t in batch["positions"])

    base = np.asarray([row["base_logits"] for row in rows])
    proposal = np.asarray([row["rel_logits"] for row in rows])
    eta = np.asarray([row["eta"] for row in rows])[:, None]
    policies = {"signals_signals": rows}
    for name, rel, step in (
        ("signals_constant", proposal, mean_step),
        ("constant_signals", np.asarray(rel_constant), eta),
        ("constant_constant", np.asarray(rel_constant), mean_step),
    ):
        fused = ((1 - step) * base + step * rel).argmax(axis=-1)
        policies[name] = [dict(row, prediction=int(pred) if valid[i] else row["reference_prediction"])
                          for i, (row, pred) in enumerate(zip(rows, fused))]
    return policies, dict(train_mean_gamma=gamma, train_mean_support=support.tolist(), mean_test_step=mean_step)


@torch.no_grad()
def replay_proposal_sources(model, features, splits, config, cache, device):
    """Replay the three Table 22 proposals on the original admitted turns and steps."""
    if (model.base_only or model.fusion_mode != "ecra" or model.skip_agreements or model.consensus_preserving
            or not model.use_admission or model.admission_mode != "hard" or not model.use_residual
            or not model.use_support or not model.use_confidence or not model.use_vad_hints
            or model.trust_mode != "default"):
        raise ValueError("Table 22 requires standard SDT + ECRA checkpoints")
    training_fields = _valid_training_annotation_fields(model, cache, splits["train"])
    means = {name: training_fields[name].mean(dim=0) for name in ("appraisal", "hints", "cues")}
    encoded, rows = _cache_encoded_batches(model, features, splits["test"], config, cache, device)
    policies = {"full_annotation": rows}
    for name, control in (("label_only", {"proposal_field_means": means}), ("modalities_only", {"modalities_only": True})):
        predictions = []
        for batch in encoded:
            output = model.fuse_from_encoded(
                batch["states"], batch["stacked"], batch["h_base"], batch["base_logits"],
                batch["cognitive"], batch["valid"], admitted_override=batch["admitted"], **control,
            )
            labels = output["logits"].argmax(dim=-1).cpu().tolist()
            predictions.extend(labels[b][t] for b, t in batch["positions"])
        policies[name] = [dict(row, prediction=pred) for row, pred in zip(rows, predictions)]
    return policies, {name: mean.tolist() for name, mean in means.items()}


@torch.no_grad()
def collect_lifted_filter_predictions(model, features, vids, config, cache, device):
    """Collect test predictions with hard admission lifted at inference for Table 25.

    For SDT + ECRA, lifting admission lets every valid turn (including blocked turns) read
    the cache in its proposal and take step eta_i = tau_i * xi_i while leaving admitted turns
    unchanged. For SDT trained on all valid turns, every valid turn keeps its learned step xi_i.
    """
    if (
        model.base_only
        or model.fusion_mode not in ("ecra", "no_trust_scaling")
        or model.skip_agreements
        or model.consensus_preserving
        or not model.use_residual
        or not model.use_support
        or not model.use_confidence
        or model.trust_mode != "default"
    ):
        raise ValueError("Table 25 requires SDT + ECRA or unfiltered SDT checkpoints with residual updates")
    model.eval()
    rows = []
    for batch in make_loader(features, vids, config, cache):
        batch = move_batch(batch, device)
        states, stacked, _, h_base, _ = model.encode_with_aux(batch)
        base_logits = model.classifier(h_base)
        fused = model.fuse_from_encoded(
            states,
            stacked,
            h_base,
            base_logits,
            batch["cognitive"],
            batch["valid"],
            admitted_override=batch["valid"],
        )
        orig_admitted, _ = model.admit(fused["rho"], fused["gamma"], batch["valid"])
        top = base_logits.topk(2, dim=-1).values
        margin = top[..., 0] - top[..., 1]
        base_pred = base_logits.argmax(dim=-1)
        final_logits = fused["logits"]
        rel_logits = fused["rel_logits"]
        for index, turn in batch["mask"].nonzero(as_tuple=False).tolist():
            llm_label = int(fused["fields"]["prior"][index, turn].argmax())
            rows.append(
                dict(
                    vid=batch["vid"][index],
                    series=batch["series"][index],
                    turn_id=turn,
                    label=int(batch["label"][index, turn]),
                    prediction=int(final_logits[index, turn].argmax()),
                    reference_prediction=int(base_pred[index, turn]),
                    reference_margin=float(margin[index, turn]),
                    base_logits=base_logits[index, turn].tolist(),
                    rel_logits=rel_logits[index, turn].tolist(),
                    final_logits=final_logits[index, turn].tolist(),
                    valid=bool(batch["valid"][index, turn]),
                    llm_label=llm_label,
                    agreement=(int(base_pred[index, turn]) == llm_label),
                    gamma=float(fused["fields"]["gamma"][index, turn]),
                    rho=float(fused["rho"][index, turn]),
                    tau=float(fused["tau"][index, turn]),
                    admitted=bool(orig_admitted[index, turn]),
                    eta=float(fused["eta"][index, turn]),
                    xi=float(fused["xi"][index, turn]),
                )
            )
    return rows


@torch.no_grad()
def evaluate_checkpoint_degradation_sweep(
    model,
    features,
    test_vids,
    val_agree_stats,
    config,
    cache,
    device,
    val_vids=None,
    noise_scales=(0.0, 0.5, 1.0, 1.5, 2.0),
    corruption_rates=None,
    perturbation_seeds=tuple(range(2026, 2036)),
    retrieved_labels=None,
    val_retrieved_labels=None,
    corruption_target="non_gold",
    return_draw_predictions=False,
    return_validation_draws=False,
    require_retrieval_evidence=False,
):
    """Jointly degrade reference logits and cached LLM labels with full fusion-layer recomputation.

    Recompute label support and hard admission on both test and validation inputs.
    The clean admitted set determines which turns can be selected for corruption.
    """
    encoded_test, test_rows = _cache_encoded_batches(
        model, features, test_vids, config, cache, device
    )
    encoded_val, val_rows = None, None
    if val_vids is not None:
        encoded_val, val_rows = _cache_encoded_batches(model, features, val_vids, config, cache, device)

    n_classes = model.classes

    def _recompute_fusion(batches, rows, label_map, z_deg_np, llm_deg_np, corrupted_indices):
        corrupted_set = set(int(i) for i in corrupted_indices)
        n_total = len(rows)
        admitted_out = np.empty(n_total, dtype=bool)
        final_z_out = np.empty((n_total, n_classes), dtype=np.float64)

        for eb in batches:
            cog_mod = eb["cognitive"].clone()
            z_mod = eb["base_logits"].clone()
            for local_i, (b_idx, t_idx) in enumerate(eb["positions"]):
                flat_i = eb["start"] + local_i
                z_mod[b_idx, t_idx] = torch.as_tensor(
                    z_deg_np[flat_i], dtype=z_mod.dtype, device=device
                )
                if flat_i in corrupted_set:
                    row = rows[flat_i]
                    neighbors = row.get("retrieved_labels")
                    if not neighbors and label_map is not None:
                        neighbors = label_map.get((str(row["vid"]), int(row["turn_id"])))
                    corrupt_cognitive_turn_(
                        cog_mod[b_idx, t_idx],
                        int(llm_deg_np[flat_i]),
                        n_classes,
                        retrieved_labels=neighbors,
                    )
            fused = model.fuse_from_encoded(
                eb["states"],
                eb["stacked"],
                eb["h_base"],
                eb["base_logits"],
                cog_mod,
                eb["valid"],
                base_logits_override=z_mod,
            )
            admitted_cpu = fused["admitted"].cpu().numpy()
            fin_cpu = fused["logits"].cpu().numpy()
            for local_i, (b_idx, t_idx) in enumerate(eb["positions"]):
                flat_i = eb["start"] + local_i
                admitted_out[flat_i] = admitted_cpu[b_idx, t_idx]
                final_z_out[flat_i] = fin_cpu[b_idx, t_idx]
        return final_z_out, admitted_out

    val_label_map = retrieved_labels if val_retrieved_labels is None else val_retrieved_labels

    return (
        recognizer_degradation_sweep(
            test_rows,
            val_agree_stats,
            noise_scales=noise_scales,
            corruption_rates=corruption_rates,
            perturbation_seeds=perturbation_seeds,
            val_rows=val_rows,
            retrieved_labels=retrieved_labels,
            val_retrieved_labels=val_retrieved_labels,
            corruption_target=corruption_target,
            return_draw_predictions=return_draw_predictions,
            return_validation_draws=return_validation_draws,
            recompute_fn=partial(_recompute_fusion, encoded_test, test_rows, retrieved_labels),
            val_recompute_fn=partial(_recompute_fusion, encoded_val, val_rows, val_label_map) if val_rows else None,
            require_retrieval_evidence=require_retrieval_evidence,
        ),
        test_rows,
    )
