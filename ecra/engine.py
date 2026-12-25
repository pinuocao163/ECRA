import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from .consensus import consensus_breaking_breakdown
from .data import LABELS, class_vad_prototypes, make_loader
from .losses import total_loss
from .model import ECRA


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
def collect_predictions(model, loader, device):
    model.eval()
    rows = []
    weights = model.classifier.weight.detach()
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch)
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
                if "beta" in out:
                    beta = out["beta"][index, turn]
                    effective = (1 - eta) * mu + eta * beta[:3]
                    row["effective_weights"] = effective.tolist() + [eta * float(beta[3])]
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
    rows = collect_predictions(model, make_loader(features, vids, config, cache), device)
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
    from sklearn.metrics import f1_score

    labels = np.asarray([r["label"] for r in val_rows], dtype=np.int64)
    base = np.asarray([r["reference_prediction"] for r in val_rows], dtype=np.int64)
    final = np.asarray([r["prediction"] for r in val_rows], dtype=np.int64)
    valid = np.asarray([bool(r.get("valid", False)) for r in val_rows], dtype=bool)
    rho = np.asarray([float(r.get("rho", 0.0)) for r in val_rows], dtype=np.float64)
    gamma = np.asarray([float(r.get("gamma", 0.0)) for r in val_rows], dtype=np.float64)
    best = dict(delta_rho=0.60, delta_gamma=0.85, weighted_f1=-1.0)
    for dr in rho_grid:
        for dg in gamma_grid:
            admit = valid & (rho >= dr) & (gamma >= dg)
            preds = np.where(admit, final, base)
            score = float(100.0 * f1_score(labels, preds, average="weighted", zero_division=0))
            if score > best["weighted_f1"]:
                best = dict(delta_rho=float(dr), delta_gamma=float(dg), weighted_f1=score)
    return best
