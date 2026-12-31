import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold

from .cache import (
    calibrate_records,
    check_annotation_records,
    corrupt_cache_records,
    load_cache,
    read_jsonl,
    recompute_support_with_bank,
    split_training_halves,
    write_jsonl,
)
from .consensus import (
    accept_reject_harm_breakdown,
    agreement_skipping_by_emotion,
    alternative_filters_replay,
    better_llm_bounds,
    bonferroni_alpha,
    breaking_condition_diagnostics,
    cluster_bootstrap_wf1_diff,
    compare_llm_variants,
    compare_variant_log_odds,
    conditional_calibration_audit,
    consensus_breaking_breakdown,
    cross_corpus_break_even,
    degradation_crossing_pct,
    degradation_forecast_summary,
    disagreement_selection_diagnostics,
    evaluate_external_predictions,
    filter_replay_analysis,
    fit_and_eval_learned_gate,
    fit_and_eval_two_label_router,
    forecast_skip_accuracy,
    four_quadrant_outcomes,
    fusion_output_outcomes,
    holm_bonferroni_correction,
    index_prediction_turns,
    label_conflict_oracle,
    margin_quartile_analysis,
    matched_rate_disagreement_adoption,
    matched_retraining_harm_rates,
    midpoint_decomposition,
    odds_and_lambda,
    paired_multiseed_cluster_bootstrap_metric_diff,
    paired_multiseed_cluster_bootstrap_wf1_diff,
    paired_skip_agreement_gain,
    pooled_break_even_stats,
    pooled_breaking_condition_diagnostics,
    pooled_calibration_by_group,
    pooled_corpus_agreement_harm_gap,
    pooled_disagreement_selection_diagnostics,
    pooled_margin_quartile_analysis,
    pooled_odds_and_lambda,
    pooled_session_bootstrap_wf1_diff,
    recognizer_degradation_sweep,
    replay_policies,
    series_exact_tests,
    step_replay_summary,
    validation_breakeven_ci,
    validation_check_error_bound,
    validation_policy_risk,
    validation_required_agreements,
    validate_cluster_ids,
)
from .data import (
    LABELS, dialogue_split_index, load_config, load_features, make_loader, make_splits,
    prepare_m3ed_visual, replace_test_transcripts, speaker_name,
)
from .engine import (
    classification_metrics,
    collect_lifted_filter_predictions,
    collect_predictions,
    evaluate,
    evaluate_appraisal_hint_permutation,
    evaluate_checkpoint_degradation_sweep,
    fit,
    replay_proposal_sources,
    replay_reliability_routes,
    run_causal_audit,
    select_admission_thresholds,
)
from .generation import (
    SELF_CONSISTENCY_SAMPLES, SELF_CONSISTENCY_TEMPERATURE, generate_annotations, generate_mkfm_labels,
    sample_annotation_sets, sample_self_consistency,
)
from .model import ECRA
from .retrieval import DualCueRetrieval, causal_context, make_messages

EXAMPLE_FIELDS = ("vid", "turn_id", "label", "score", "text_score", "multimodal_score")
LOCAL_PATHS = ("features", "partitions", "generator")
TUNED_LOSS_WEIGHTS = (0.1, 0.2, 0.3, 0.5)
SUMMARY_FIELDS = (
    "beneficial_flips",
    "harmful_flips",
    "admission_rate",
    "label_accuracy_all",
    "label_accuracy_admitted",
    "label_accuracy_rejected",
    "conditional_harm_rate",
    "certified_share",
    "mean_update_norm",
    "auroc_rho",
    "auroc_gamma",
    "auroc_tau",
)


def read_splits(work):
    splits = json.loads((Path(work) / "splits.json").read_text(encoding="utf-8"))
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("splits.json must define train, val, and test dialogues")
    dialogue_split_index(splits)
    return splits


def run_directory(args):
    return Path(args.work) / (args.name or ("base_runs" if args.base_only else "runs"))


def command_splits(args, config):
    features = load_features(config["features"])
    splits = make_splits(features, config)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    for name, vids in splits.items():
        utterances = sum(len(features["labels"][vid]) for vid in vids)
        print(f"{name}: {len(vids)} dialogues, {utterances} utterances")


def _select_bank_vids(splits, config, bank_half="all"):
    train_vids = splits["train"]
    if bank_half == "all":
        return train_vids
    first, second = split_training_halves(train_vids, seed=config["split_seed"])
    if bank_half == "first":
        return first
    if bank_half == "second":
        return second
    raise ValueError(f"Unknown bank_half: {bank_half}")


def command_prompts(args, config):
    features = load_features(config["features"])
    splits = read_splits(args.work)
    features = prepare_m3ed_visual(features, splits["train"], config)
    _write_prompts(
        features, splits, config, args.work,
        prompt_variant=getattr(args, "prompt_variant", "original"),
        bank_half=getattr(args, "bank_half", None) or "all",
    )


def _write_prompts(features, splits, config, work, prompt_variant="original", bank_half="all",
                   target_splits=None):
    pairs = config["confusable_pairs"]
    bank_vids = _select_bank_vids(splits, config, bank_half=bank_half)
    retrieval = DualCueRetrieval(features, bank_vids, config)
    out_path = Path(work) / "prompts.jsonl"
    with open(out_path, "w", encoding="utf-8") as handle:
        for split, vids in splits.items():
            if target_splits is not None and split not in target_splits:
                continue
            for vid in vids:
                for turn in range(len(features["labels"][vid])):
                    query, stats, examples = retrieval.retrieve(vid, turn)
                    record = dict(
                        vid=vid,
                        turn_id=turn,
                        split=split,
                        annotation_format="appendix_f",
                        messages=make_messages(
                            query,
                            stats,
                            examples,
                            config["dataset"],
                            pairs,
                            prompt_variant=prompt_variant,
                            target=(
                                causal_context(features, vid, turn, retrieval.window, include_target=False),
                                speaker_name(features["speakers"][vid][turn]),
                                features["sentences"][vid][turn],
                            ),
                        ),
                        examples=[{key: e[key] for key in EXAMPLE_FIELDS} for e in examples],
                    )
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def command_recompute_support(args, config):
    features = load_features(config["features"])
    splits = read_splits(args.work)
    features = prepare_m3ed_visual(features, splits["train"], config)
    work = Path(args.work)
    cache_path = work / (getattr(args, "cache_file", None) or "cache.jsonl")
    bank_half = getattr(args, "bank_half", None) or "second"
    bank_vids = _select_bank_vids(splits, config, bank_half=bank_half)
    retrieval = DualCueRetrieval(features, bank_vids, config)
    updated = recompute_support_with_bank(read_jsonl(cache_path), retrieval)
    out_path = Path(args.output) if getattr(args, "output", None) else work / f"cache_support_{bank_half}.jsonl"
    write_jsonl(out_path, updated)
    print(f"wrote support-recomputed cache ({bank_half} half) to {out_path}")


def command_generate(args, config):
    generate_annotations(config, args.work, args.device, args.generator)


def command_elicit_mkfm_labels(args, config):
    if not args.mkfm_input:
        raise ValueError("elicit-mkfm-labels requires --mkfm-input with ACS text and predictions")
    source = Path(args.mkfm_input)
    output = Path(args.output) if args.output else source.with_name(f"{source.stem}_annotated.jsonl")
    if source.resolve() == output.resolve():
        raise ValueError("choose a separate output for the annotated predictions")
    rows = generate_mkfm_labels(
        read_jsonl(source),
        config,
        args.device,
        generator=args.generator,
        append_label_to_acs=getattr(args, "append_label_to_acs", False),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output, rows)
    print(f"wrote {len(rows)} annotated MKFM predictions to {output}")


def command_self_consistency(args, config):
    sc_map = sample_self_consistency(
        config,
        args.work,
        args.device,
        generator=args.generator,
        n_samples=args.sc_samples,
        temperature=args.sc_temperature,
        cache_file=getattr(args, "cache_file", None) or "cache.jsonl",
        seed=getattr(args, "sample_seed", None),
    )
    print(f"computed self-consistency for {len(sc_map)} turn(s)")


def command_causal_audit(args, config):
    features = load_features(config["features"])
    splits = read_splits(args.work)
    features = prepare_m3ed_visual(features, splits["train"], config)
    cache_path = Path(args.work) / (getattr(args, "cache_file", None) or "cache.jsonl")
    directory = run_directory(args)
    if getattr(args, "checkpoint", None):
        ckpts = [(42, Path(args.checkpoint))]
    else:
        ckpts = [
            (int(p.name) if p.name.isdigit() else 42, p / "best.pt")
            for p in sorted(directory.iterdir())
            if (p / "best.pt").exists()
        ]
    if not ckpts:
        raise FileNotFoundError(f"no best.pt checkpoints found under {directory}")

    max_dialogues = getattr(args, "max_dialogues", None)
    if max_dialogues is None and config["dataset"] == "MELD" and args.split == "test":
        max_dialogues = 50
    per_seed = []
    for seed, ckpt_path in ckpts:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        run_cfg = dict(state["config"], **{key: config[key] for key in LOCAL_PATHS})
        cache = None if state["base_only"] else load_cache(cache_path, features, run_cfg, splits=splits)
        model = ECRA(run_cfg, base_only=state["base_only"]).to(args.device)
        model.load_state_dict(state["state"])
        res = run_causal_audit(
            model,
            features,
            splits[args.split],
            run_cfg,
            cache,
            args.device,
            max_dialogues=max_dialogues,
            seed=config["split_seed"],
        )
        per_seed.append(dict(seed=seed, **res))
        del model
        torch.cuda.empty_cache()

    summary = dict(
        n_seeds=len(per_seed),
        split=args.split,
        max_abs_delta_logit=max(r["max_abs_delta_logit"] for r in per_seed),
        n_changed_predictions=sum(r["n_changed_predictions"] for r in per_seed),
        passed=all(r["passed"] for r in per_seed),
        per_seed=per_seed,
    )
    out_path = (
        Path(args.output)
        if getattr(args, "output", None)
        else directory / "causal_audit.json"
    )
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"causal audit ({summary['n_seeds']} seed(s)): "
        f"max |delta logit| = {summary['max_abs_delta_logit']:.2e}, "
        f"changed predictions = {summary['n_changed_predictions']}, passed = {summary['passed']}"
    )


def command_calibrate(args, config):
    features = load_features(config["features"])
    _calibrate_work(features, read_splits(args.work), config, Path(args.work))


def _calibrate_work(features, splits, config, work):
    records, report = calibrate_records(
        read_jsonl(work / "raw_cache.jsonl"), features, splits, config
    )
    write_jsonl(work / "cache.jsonl", records)
    (work / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("temperatures: " + ", ".join(f"{t:.4f}" for t in report["temperatures"]))


def command_corrupt(args, config):
    features = load_features(config["features"])
    work = Path(args.work)
    records = read_jsonl(work / (getattr(args, "cache_file", None) or "cache.jsonl"))
    corrupted = corrupt_cache_records(
        records,
        features,
        config["dataset"],
        mode=args.corruption_mode,
        fraction=args.corruption_rate,
        seed=args.corruption_seed,
        target_splits=("test",),
        donor_split="train",
    )
    out_name = f"cache_corr_{args.corruption_mode}_{int(round(100 * args.corruption_rate))}_{args.corruption_seed}.jsonl"
    out_path = Path(args.output) if getattr(args, "output", None) else work / out_name
    write_jsonl(out_path, corrupted)
    print(f"wrote corrupted cache to {out_path}")


def validation_scope(config, splits):
    return dict(dataset=config["dataset"], backbone=config.get("backbone", "sdt"),
                train=sorted(splits["train"]), val=sorted(splits["val"]))


def apply_validation_selections(config, splits, selections):
    config = dict(config)
    scope = validation_scope(config, splits)
    for path in selections:
        selection = json.loads(Path(path).read_text(encoding="utf-8"))
        kind = selection.get("kind")
        source = selection.get("scope")
        is_transferred = (
            kind == "admission_thresholds" and scope["dataset"] == "M3ED"
            and source and source["dataset"] in ("IEMOCAP", "MELD")
        )
        if source != scope and not is_transferred:
            raise ValueError(f"{path}: validation selection belongs to another corpus, backbone, or split")
        if kind == "admission_thresholds":
            config.update(support_threshold=selection["delta_rho"], confidence_threshold=selection["delta_gamma"])
        elif kind == "auxiliary_weights":
            config.update({key: selection["selected"][key] for key in ("lambda_llm", "lambda_rel", "lambda_aff")})
        else:
            raise ValueError(f"{path}: unknown validation selection kind {kind!r}")
    return config


def command_tune_aux(args, config):
    if (args.base_only or config.get("fusion_mode", "ecra") != "ecra"
            or config.get("admission_mode", "hard") != "hard"
            or config.get("skip_agreements") or config.get("consensus_preserving")
            or config.get("lambda_con", 0) or config.get("trust_mode", "default") != "default"
            or not all(config.get(key, True) for key in
                       ("use_admission", "use_residual", "use_confidence", "use_support", "use_vad_hints"))):
        raise ValueError("Appendix F tunes auxiliary weights on the default ECRA fusion and hard admission")
    splits = read_splits(args.work)
    config = apply_validation_selections(config, splits, args.validation_selection)
    features = prepare_m3ed_visual(load_features(config["features"]), splits["train"], config)
    cache_path = Path(args.work) / (args.cache_file or "cache.jsonl")
    cache = load_cache(cache_path, features, config, splits=splits)
    seeds = args.seeds or config["seeds"]
    candidates = []
    for llm, aff in product(TUNED_LOSS_WEIGHTS, repeat=2):
        weights = dict(lambda_llm=llm, lambda_rel=0.1, lambda_aff=aff)
        candidate = dict(config, **weights)
        scores, epochs = [], []
        for seed in seeds:
            model, best = fit(
                features, splits["train"], splits["val"], candidate, cache, candidate["confusable_pairs"],
                seed, args.device, log_prefix=f"aux ({llm:g}, {aff:g}), seed {seed} ",
            )
            scores.append(best["score"])
            epochs.append(best["epoch"])
            del model
        candidates.append(dict(**weights, validation_weighted_f1=aggregate(scores), selected_epochs=epochs))
    selected = max(candidates, key=lambda row: row["validation_weighted_f1"]["mean"])
    result = dict(kind="auxiliary_weights", scope=validation_scope(config, splits), seeds=seeds,
                  selected=selected, candidates=candidates)
    destination = Path(args.output) if args.output else run_directory(args) / "selected_aux_weights.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"selected auxiliary weights ({selected['lambda_llm']:g}, 0.1, {selected['lambda_aff']:g}) on validation")


def command_train(args, config):
    features = load_features(config["features"])
    splits = read_splits(args.work)
    config = apply_validation_selections(config, splits, getattr(args, "validation_selection", ()))
    features = prepare_m3ed_visual(features, splits["train"], config)
    cache_path = Path(args.work) / (getattr(args, "cache_file", None) or "cache.jsonl")
    cache = None if args.base_only else load_cache(cache_path, features, config, splits=splits)
    pairs = [] if args.base_only else config["confusable_pairs"]
    for seed in args.seeds or config["seeds"]:
        destination = run_directory(args) / str(seed)
        model, best = fit(
            features,
            splits["train"],
            splits["val"],
            config,
            cache,
            pairs,
            seed,
            args.device,
            destination=destination,
            base_only=args.base_only,
            log_prefix=f"seed {seed} ",
        )
        evaluate(model, features, splits["val"], config, cache, args.device, destination, name="val")
        if getattr(args, "validation_only", False):
            print(f"seed {seed}: epoch {best['epoch']}, validation W-F1 {best['score']:.2f}", flush=True)
            del model
            torch.cuda.empty_cache()
            continue
        metrics, _ = evaluate(
            model, features, splits["test"], config, cache, args.device, destination, name="test"
        )
        print(
            f"seed {seed}: epoch {best['epoch']}, validation W-F1 {best['score']:.2f}, "
            f"test ACC {metrics['accuracy']:.2f}, W-F1 {metrics['weighted_f1']:.2f}, "
            f"M-F1 {metrics['macro_f1']:.2f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
    if not getattr(args, "validation_only", False):
        command_summarize(args, config)


def command_oof(args, config):
    features = load_features(config["features"])
    splits = read_splits(args.work)
    config = apply_validation_selections(config, splits, getattr(args, "validation_selection", ()))
    if getattr(args, "cache_file", None) or config.get("freeze_backbone"):
        raise ValueError("OOF requires fold-specific caches and a reference trained in each fold")
    train_vids = np.asarray(splits["train"])
    seeds = args.seeds or config["seeds"]
    predictions = {seed: [] for seed in seeds}
    directory = run_directory(args)
    kf = KFold(5, shuffle=True, random_state=config["fold_seed"])
    for fold, (fit_idx, hold_idx) in enumerate(kf.split(train_vids)):
        fold_splits = dict(train=train_vids[fit_idx].tolist(), val=splits["val"],
                           test=train_vids[hold_idx].tolist())
        fold_features = prepare_m3ed_visual(features, fold_splits["train"], config, require_raw=True)
        fold_work = directory / "oof_folds" / str(fold)
        fold_work.mkdir(parents=True, exist_ok=True)
        (fold_work / "splits.json").write_text(json.dumps(fold_splits, indent=2), encoding="utf-8")
        _write_prompts(
            fold_features, fold_splits, config, fold_work,
            prompt_variant=getattr(args, "prompt_variant", "original"),
        )
        generate_annotations(config, fold_work, args.device, getattr(args, "generator", None))
        _calibrate_work(fold_features, fold_splits, config, fold_work)
        cache = load_cache(fold_work / "cache.jsonl", fold_features, config, splits=fold_splits)
        for seed in seeds:
            model, _ = fit(
                fold_features, fold_splits["train"], fold_splits["val"], config, cache,
                config["confusable_pairs"], seed, args.device, log_prefix=f"seed {seed} oof fold {fold} ",
            )
            _, rows = evaluate(
                model, fold_features, fold_splits["test"], config, cache, args.device, name=f"oof_{fold}"
            )
            predictions[seed].extend(rows)
            del model
            torch.cuda.empty_cache()
    for seed, rows in predictions.items():
        destination = directory / str(seed)
        destination.mkdir(parents=True, exist_ok=True)
        out_path = destination / "oof_predictions.jsonl"
        write_jsonl(out_path, rows)
        print(f"seed {seed}: wrote {len(rows)} OOF predictions to {out_path}")


def command_evaluate(args, config):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = dict(state["config"], **{key: config[key] for key in LOCAL_PATHS})
    skip_at_inference = getattr(args, "skip_agreements", False)
    if skip_at_inference:
        if state["base_only"]:
            raise ValueError("--skip-agreements requires a checkpoint trained with annotations")
        config["skip_agreements"] = True
    features = load_features(config["features"])
    splits = read_splits(args.work)
    features = prepare_m3ed_visual(features, splits["train"], config)
    model = ECRA(config, base_only=state["base_only"]).to(args.device)
    model.load_state_dict(state["state"])
    cache_path = Path(args.work) / (getattr(args, "cache_file", None) or "cache.jsonl")
    cache = None if state["base_only"] else load_cache(cache_path, features, config, splits=splits)
    destination = Path(args.checkpoint).parent
    if getattr(args, "name", None):
        destination = run_directory(args) / str(state.get("seed", destination.name))
    elif skip_at_inference:
        destination = destination / "skip_agreements"
    destination.mkdir(parents=True, exist_ok=True)
    metrics, _ = evaluate(
        model,
        features,
        splits[args.split],
        config,
        cache,
        args.device,
        destination,
        name=args.split,
    )
    print(
        f"{args.split}: ACC {metrics['accuracy']:.2f}, W-F1 {metrics['weighted_f1']:.2f}, "
        f"M-F1 {metrics['macro_f1']:.2f}"
    )


def command_select_thresholds(args, config):
    directory = run_directory(args)
    runs = {int(path.name): path / "val_predictions.jsonl" for path in directory.iterdir()
            if path.name.isdigit() and (path / "val_predictions.jsonl").exists()}
    seeds = sorted(args.seeds or runs)
    if not seeds or any(seed not in runs for seed in seeds):
        raise FileNotFoundError(f"missing requested validation predictions under {directory}")
    splits = read_splits(args.work)
    val_runs = [read_jsonl(runs[seed]) for seed in seeds]
    expected_dialogues = set(splits["val"])
    if any({row["vid"] for row in rows} != expected_dialogues for rows in val_runs):
        raise ValueError("each seed must cover the validation dialogues in splits.json")
    expected_turns = {key: row["label"] for key, row in index_prediction_turns(val_runs[0]).items()}
    if any({key: row["label"] for key, row in index_prediction_turns(rows).items()} != expected_turns for rows in val_runs[1:]):
        raise ValueError("validation runs must share the same labeled turns")
    if config["dataset"] == "M3ED":
        best = select_admission_thresholds(
            val_runs, rho_grid=(config["support_threshold"],),
            gamma_grid=(config["confidence_threshold"],),
        )
    else:
        best = select_admission_thresholds(val_runs)
    best.update(kind="admission_thresholds", scope=validation_scope(config, splits), seeds=seeds,
                tuned=config["dataset"] != "M3ED")
    out_path = Path(args.output) if args.output else directory / "selected_thresholds.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(f"selected delta_rho={best['delta_rho']:.2f}, delta_gamma={best['delta_gamma']:.2f} (val W-F1 {best['weighted_f1']:.2f})")


def aggregate(values):
    array = np.asarray(values, dtype=float)
    return dict(
        mean=float(array.mean()),
        sd=float(array.std(ddof=1)) if array.size > 1 else 0.0,
        values=array.tolist(),
    )


def command_summarize(args, config):
    directory = run_directory(args)
    runs = sorted(path for path in directory.iterdir() if (path / "test_metrics.json").exists())
    metrics = [json.loads((path / "test_metrics.json").read_text(encoding="utf-8")) for path in runs]
    bests = [json.loads((path / "best.json").read_text(encoding="utf-8")) for path in runs]
    summary = dict(seeds=[int(path.name) for path in runs])
    for key in ("accuracy", "weighted_f1", "macro_f1"):
        summary[key] = aggregate([run[key] for run in metrics])
        summary[f"reference_{key}"] = aggregate([run["reference"][key] for run in metrics])
    annotation_counts = ("admitted", "admitted_correct", "rejected", "rejected_correct")
    if all(all(key in run for key in annotation_counts) for run in metrics):
        pooled = {key: sum(run[key] for run in metrics) for key in annotation_counts}
        for subset in ("admitted", "rejected"):
            pooled[f"{subset}_accuracy_pct"] = (
                100.0 * pooled[f"{subset}_correct"] / pooled[subset] if pooled[subset] else None
            )
        summary["pooled_annotation_accuracy"] = pooled
    summary["class_f1"] = np.mean([run["class_f1"] for run in metrics], axis=0).tolist()
    for key in SUMMARY_FIELDS:
        values = [run[key] for run in metrics if run.get(key) is not None]
        if values:
            summary[key] = aggregate(values)
    quartiles = [
        run["harm_rate_by_margin_quartile"]
        for run in metrics
        if run.get("harm_rate_by_margin_quartile") is not None
    ]
    if quartiles:
        summary["harm_rate_by_margin_quartile"] = np.mean(quartiles, axis=0).tolist()
    summary["selected_epoch"] = [best["epoch"] for best in bests]
    summary["validation_weighted_f1"] = aggregate([best["score"] for best in bests])
    admitted = [
        set(json.loads((path / "train_admission.json").read_text(encoding="utf-8")))
        for path in runs
        if (path / "train_admission.json").exists()
    ]
    overlaps = [
        len(a & b) / len(a | b)
        for i, a in enumerate(admitted)
        for b in admitted[i + 1 :]
        if a | b
    ]
    if overlaps:
        summary["train_admitted_jaccard"] = aggregate(overlaps)
    if bests[0].get("admission"):
        summary["train_admission_rate"] = aggregate(
            [100 * best["admission"]["admission_rate"] for best in bests]
        )
        summary["train_reentry_rate"] = aggregate(
            [100 * best["admission"]["reentry_rate"] for best in bests]
        )
    (directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        "test over {} seeds: ACC {:.2f} ± {:.2f}, W-F1 {:.2f} ± {:.2f}, M-F1 {:.2f} ± {:.2f}".format(
            len(runs),
            summary["accuracy"]["mean"],
            summary["accuracy"]["sd"],
            summary["weighted_f1"]["mean"],
            summary["weighted_f1"]["sd"],
            summary["macro_f1"]["mean"],
            summary["macro_f1"]["sd"],
        )
    )


def command_replay(args, config):
    directory = run_directory(args)
    runs = sorted(path for path in directory.iterdir() if (path / "test_predictions.jsonl").exists())
    if not runs:
        raise FileNotFoundError(f"no test_predictions.jsonl found under {directory}")

    default_cluster = config.get("cluster_key", "series" if config["dataset"] == "M3ED" else "vid")
    cluster_key = args.cluster_key or default_cluster

    reports = []
    test_runs_all = []
    val_runs_all = []
    margin_cutpoints = []
    skip_runs = []
    default_pred_runs = []
    skip_margin_runs = []
    fallback_runs = []
    gamma_thr_runs = []
    gate_pred_runs = {lvl: [] for lvl in ("a", "b", "b+", "c", "full")}
    router_pred_runs = {
        f"{mtype}_{fset}": []
        for mtype in ("linear", "mlp")
        for fset in ("3scalar", "full")
    }
    effective_cluster = cluster_key

    for path in runs:
        test_rows = read_jsonl(path / "test_predictions.jsonl")
        validate_cluster_ids([test_rows], cluster_key)
        test_runs_all.append(test_rows)
        val_path = path / "val_predictions.jsonl"
        val_rows = read_jsonl(val_path) if val_path.exists() else None
        if val_rows is not None:
            validate_cluster_ids([val_rows], cluster_key)
            val_runs_all.append(val_rows)
        oof_path = path / "oof_predictions.jsonl"
        gate_train_rows = read_jsonl(oof_path) if oof_path.exists() else None
        seed = int(path.name) if path.name.isdigit() else 42

        val_cutpoints = None
        if val_rows is not None:
            v_margins = [float(r.get("reference_margin", 0.0)) for r in val_rows if r.get("admitted", False)]
            if len(v_margins) >= 4:
                val_cutpoints = np.quantile(v_margins, [0.25, 0.50, 0.75]).tolist()
        margin_cutpoints.append(val_cutpoints)

        cb = consensus_breaking_breakdown(test_rows)
        pol = replay_policies(test_rows, val_rows=val_rows, return_predictions=True)
        skip_predictions = pol["skip_agreements"].pop("predictions")
        skip_margin_runs.append(pol["skip_high_margins"].pop("predictions"))
        fallback_runs.append(pol["third_class_fallback"].pop("predictions"))

        entry = dict(
            seed=seed,
            cluster_key=effective_cluster,
            consensus_breaking=cb,
            accept_reject_harm=accept_reject_harm_breakdown(
                test_rows,
                delta_rho=config["support_threshold"],
                delta_gamma=config["confidence_threshold"],
            ),
            odds_and_lambda=odds_and_lambda(test_rows),
            better_llm_bounds=better_llm_bounds(test_rows),
            breaking_condition=breaking_condition_diagnostics(test_rows),
            midpoint_decomposition=midpoint_decomposition(cb["agree"], cb["disagree"]),
            four_quadrant=four_quadrant_outcomes(test_rows),
            disagreement_selection=disagreement_selection_diagnostics(test_rows),
            margin_quartiles=(margin_quartile_analysis(test_rows, cutpoints=val_cutpoints)
                              if val_cutpoints is not None else None),
            policies=pol,
        )
        if val_rows is not None:
            val_ag = consensus_breaking_breakdown(val_rows)["agree"]
            entry["validation_agreements"] = val_ag
            entry["validation_forecast"] = forecast_skip_accuracy(
                val_ag, cb["agree"]["count"], len(test_rows)
            )
            n_inf = val_ag["repairs"] + val_ag["harms"]
            theta_val = (
                val_ag["harms"] / n_inf
                if n_inf > 0
                else 0.5
            )
            entry["validation_check_error"] = dict(
                n_informative=int(n_inf),
                theta_val=float(theta_val),
                **validation_check_error_bound(n_inf, theta_val),
            )
            mra = matched_rate_disagreement_adoption(val_rows, test_rows, return_predictions=True)
            gamma_thr_runs.append(mra["gamma_threshold"].pop("predictions"))
            mra["p_llm_threshold"].pop("predictions", None)
            entry["matched_rate_adoption"] = mra
        if gate_train_rows is not None:
            gates_out = {}
            for lvl in ("a", "b", "b+", "c", "full"):
                g_res = fit_and_eval_learned_gate(
                    gate_train_rows,
                    test_rows,
                    val_rows=val_rows,
                    level=lvl,
                    seed=seed,
                    return_predictions=True,
                )
                gate_pred_runs[lvl].append(g_res.pop("predictions"))
                gates_out[lvl] = g_res
            entry["learned_gates"] = gates_out

            ref_wf1 = pol["reference_only"]["weighted_f1"]
            skip_wf1 = pol["skip_agreements"]["weighted_f1"]
            routers_out = {}
            for mtype in ("linear", "mlp"):
                for fset in ("3scalar", "full"):
                    key = f"{mtype}_{fset}"
                    r_res = fit_and_eval_two_label_router(
                        gate_train_rows,
                        test_rows,
                        val_rows=val_rows,
                        model_type=mtype,
                        feature_set=fset,
                        seed=seed,
                        reference_wf1=ref_wf1,
                        skip_wf1=skip_wf1,
                        return_predictions=True,
                    )
                    router_pred_runs[key].append(r_res.pop("predictions"))
                    routers_out[key] = r_res
            entry["two_label_routers"] = routers_out

            if val_rows is not None:
                entry["two_label_routers_val_tuned"] = {
                    f"{mtype}_{fset}": fit_and_eval_two_label_router(
                        gate_train_rows,
                        test_rows,
                        val_rows=val_rows,
                        model_type=mtype,
                        feature_set=fset,
                        seed=seed,
                        tune_threshold=True,
                        reference_wf1=ref_wf1,
                        skip_wf1=skip_wf1,
                    )
                    for mtype in ("linear", "mlp")
                    for fset in ("3scalar", "full")
                }
        entry["conditional_calibration"] = conditional_calibration_audit(
            gate_train_rows,
            test_rows,
            seed=seed,
            delta_gamma=config["confidence_threshold"],
        )

        skip_rows = [dict(row, prediction=pred) for row, pred in zip(test_rows, skip_predictions)]
        default_preds = [r["prediction"] for r in test_rows]
        skip_runs.append(skip_rows)
        default_pred_runs.append(default_preds)
        entry["skip_minus_default_ci"] = cluster_bootstrap_wf1_diff(
            skip_rows,
            default_preds,
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            seed=seed,
        )
        reports.append(entry)

    out_path = directory / "replay_summary.json"
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")

    boot_seed = config["seeds"][0]
    validate_cluster_ids(test_runs_all, effective_cluster)
    validate_cluster_ids(val_runs_all, effective_cluster)
    paired_contrasts = dict(
        skip_minus_ecra=paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs,
            default_pred_runs,
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            seed=boot_seed,
        )
    )

    def _rows_with_preds(base_runs, pred_runs):
        return [
            [dict(r, prediction=int(p)) for r, p in zip(rows, preds)]
            for rows, preds in zip(base_runs, pred_runs)
        ]

    for name, preds_a, preds_b in (
        ("third_label_fallback_minus_skip", fallback_runs, [[r["prediction"] for r in rows] for rows in skip_runs]),
        ("skip_high_margins_minus_ecra", skip_margin_runs, default_pred_runs),
    ):
        paired_contrasts[name] = paired_multiseed_cluster_bootstrap_wf1_diff(
            _rows_with_preds(test_runs_all, preds_a), preds_b, cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws, seed=boot_seed,
        )

    if len(gate_pred_runs["c"]) == len(skip_runs):
        gate_c_runs = _rows_with_preds(skip_runs, gate_pred_runs["c"])
        paired_contrasts["gate_c_minus_b"] = paired_multiseed_cluster_bootstrap_wf1_diff(
            gate_c_runs,
            gate_pred_runs["b"],
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            seed=boot_seed,
        )
        paired_contrasts["gate_c_minus_b_plus"] = paired_multiseed_cluster_bootstrap_wf1_diff(
            gate_c_runs,
            gate_pred_runs["b+"],
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            seed=boot_seed,
        )
        paired_contrasts["skip_minus_gate_c"] = paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs,
            gate_pred_runs["c"],
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            seed=boot_seed,
        )
        paired_contrasts["skip_minus_gate_b"] = paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs,
            gate_pred_runs["b"],
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            seed=boot_seed,
        )
        paired_contrasts["skip_minus_gate_b_plus"] = paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs,
            gate_pred_runs["b+"],
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            seed=boot_seed,
        )
    if len(gate_pred_runs["full"]) == len(skip_runs):
        paired_contrasts["skip_minus_full_gate"] = paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs,
            gate_pred_runs["full"],
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            seed=boot_seed,
        )
    if len(gamma_thr_runs) == len(skip_runs):
        paired_contrasts["skip_minus_gamma_threshold"] = paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs,
            gamma_thr_runs,
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            seed=boot_seed,
        )
    if len(router_pred_runs["mlp_full"]) == len(skip_runs):
        paired_contrasts["skip_minus_mlp_router_full"] = paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs,
            router_pred_runs["mlp_full"],
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            seed=boot_seed,
        )
        paired_contrasts["skip_minus_linear_router_full"] = paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs,
            router_pred_runs["linear_full"],
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            seed=boot_seed,
        )

    tot_h_ag = sum(r["consensus_breaking"]["agree"]["harms"] for r in reports)
    tot_h_dis = sum(r["consensus_breaking"]["disagree"]["harms"] for r in reports)
    alpha_bonf = bonferroni_alpha(family_size=9, alpha=0.05)
    bonf_contrasts = dict(
        skip_minus_ecra=paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs,
            default_pred_runs,
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            alpha=alpha_bonf,
            seed=boot_seed,
        )
    )
    if len(router_pred_runs["mlp_full"]) == len(skip_runs):
        bonf_contrasts["skip_minus_mlp_router_full"] = paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs,
            router_pred_runs["mlp_full"],
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            alpha=alpha_bonf,
            seed=boot_seed,
        )

    pooled_test = pooled_odds_and_lambda(test_runs_all, admitted_only=True)
    adm_total = pooled_test["all"]["total_count"]
    agree_frac_pooled = (
        float(pooled_test["agree"]["total_count"] / adm_total) if adm_total > 0 else 0.0
    )

    def _mean_policy_field(group_key, sub_key, field):
        vals = [
            r[group_key][sub_key][field]
            for r in reports
            if group_key in r and sub_key in r[group_key] and r[group_key][sub_key].get(field) is not None
        ]
        return float(np.mean(vals)) if vals else None

    def _sd_policy_field(group_key, sub_key, field):
        vals = [
            r[group_key][sub_key][field]
            for r in reports
            if group_key in r and sub_key in r[group_key] and r[group_key][sub_key].get(field) is not None
        ]
        if not vals:
            return None
        return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    policy_means = {}
    for pname in (
        "reference_only",
        "direct_llm",
        "logit_interpolation",
        "default_ecra",
        "skip_high_margins",
        "skip_agreements",
        "third_class_fallback",
    ):
        wf1_m = _mean_policy_field("policies", pname, "weighted_f1")
        if wf1_m is not None:
            entry_pm = dict(
                weighted_f1=wf1_m,
                weighted_f1_sd=_sd_policy_field("policies", pname, "weighted_f1"),
                macro_f1=_mean_policy_field("policies", pname, "macro_f1"),
                macro_f1_sd=_sd_policy_field("policies", pname, "macro_f1"),
            )
            cov_m = _mean_policy_field("policies", pname, "coverage")
            if cov_m is not None:
                entry_pm["coverage"] = cov_m
            policy_means[pname] = entry_pm
    ref_wf1_m = policy_means.get("reference_only", {}).get("weighted_f1")
    ecra_wf1_m = policy_means.get("default_ecra", {}).get("weighted_f1")
    skip_wf1_m = policy_means.get("skip_agreements", {}).get("weighted_f1")
    if (
        ref_wf1_m is not None
        and ecra_wf1_m is not None
        and skip_wf1_m is not None
        and abs(ecra_wf1_m - ref_wf1_m) > 1e-12
    ):
        policy_means["skip_agreements"]["skip_gain_share_of_fusion_gain_pct"] = float(
            100.0 * (skip_wf1_m - ecra_wf1_m) / (ecra_wf1_m - ref_wf1_m)
        )
    if all("learned_gates" in r for r in reports):
        skip_gain_m = (
            (skip_wf1_m - ecra_wf1_m)
            if (ecra_wf1_m is not None and skip_wf1_m is not None)
            else None
        )
        policy_means["learned_gates"] = {}
        for lvl in ("a", "b", "b+", "c", "full"):
            g_wf1 = _mean_policy_field("learned_gates", lvl, "weighted_f1")
            gate_entry = dict(
                weighted_f1=g_wf1,
                macro_f1=_mean_policy_field("learned_gates", lvl, "macro_f1"),
                coverage=_mean_policy_field("learned_gates", lvl, "coverage"),
            )
            if skip_gain_m is not None and abs(skip_gain_m) > 1e-12 and g_wf1 is not None:
                gate_entry["gain_capture_pct"] = float(100.0 * (g_wf1 - ecra_wf1_m) / skip_gain_m)
            policy_means["learned_gates"][lvl] = gate_entry
    if all("two_label_routers" in r for r in reports):
        router_denom = (
            (skip_wf1_m - ref_wf1_m)
            if (ref_wf1_m is not None and skip_wf1_m is not None)
            else None
        )
        policy_means["two_label_routers"] = {}
        for mtype in ("linear", "mlp"):
            for fset in ("3scalar", "full"):
                rkey = f"{mtype}_{fset}"
                r_wf1 = _mean_policy_field("two_label_routers", rkey, "weighted_f1")
                r_ret_unrounded = (
                    float(100.0 * (r_wf1 - ref_wf1_m) / router_denom)
                    if (router_denom is not None and abs(router_denom) > 1e-12 and r_wf1 is not None)
                    else None
                )
                policy_means["two_label_routers"][rkey] = dict(
                    weighted_f1=r_wf1,
                    macro_f1=_mean_policy_field("two_label_routers", rkey, "macro_f1"),
                    retention_pct=r_ret_unrounded,
                    retention_per_seed_mean_pct=_mean_policy_field("two_label_routers", rkey, "retention_pct"),
                )

    cal_valid = [r["conditional_calibration"] for r in reports if r.get("conditional_calibration")]
    cond_cal_mean = None
    if cal_valid:
        recal_summary = {}
        for mname in ("raw_gamma", "gamma_only", "gamma_plus_agree", "full"):
            b_dis_pairs = [
                (
                    c["recalibration_5fold"][mname]["brier_disagree"],
                    int(c["recalibration_5fold"][mname].get("n_disagree", 1)),
                )
                for c in cal_valid
                if mname in c.get("recalibration_5fold", {})
                and c["recalibration_5fold"][mname].get("brier_disagree") is not None
            ]
            b_agr_pairs = [
                (
                    c["recalibration_5fold"][mname]["brier_agree"],
                    int(c["recalibration_5fold"][mname].get("n_agree", 1)),
                )
                for c in cal_valid
                if mname in c.get("recalibration_5fold", {})
                and c["recalibration_5fold"][mname].get("brier_agree") is not None
            ]
            if b_dis_pairs or b_agr_pairs:
                agr_w = sum(n for _, n in b_agr_pairs)
                dis_w = sum(n for _, n in b_dis_pairs)
                recal_summary[mname] = dict(
                    brier_agree=float(np.mean([v for v, _ in b_agr_pairs])) if b_agr_pairs else None,
                    brier_disagree=float(np.mean([v for v, _ in b_dis_pairs])) if b_dis_pairs else None,
                    brier_agree_pooled=(
                        float(sum(v * n for v, n in b_agr_pairs) / agr_w) if agr_w > 0 else None
                    ),
                    brier_disagree_pooled=(
                        float(sum(v * n for v, n in b_dis_pairs) / dis_w) if dis_w > 0 else None
                    ),
                )
        ag_llm_ok, ag_tot, ag_gamma_sum = 0, 0, 0.0
        dis_llm_ok, dis_tot, dis_gamma_sum = 0, 0, 0.0
        for rows in test_runs_all:
            for r in rows:
                if not r.get("admitted", False):
                    continue
                is_ag = int(r["reference_prediction"]) == int(r.get("llm_label", -1))
                is_ok = int(r.get("llm_label", -1)) == int(r["label"])
                g = float(r.get("gamma", 0.0))
                if is_ag:
                    ag_tot += 1
                    ag_llm_ok += int(is_ok)
                    ag_gamma_sum += g
                else:
                    dis_tot += 1
                    dis_llm_ok += int(is_ok)
                    dis_gamma_sum += g
        llm_acc_ag_pooled = float(100.0 * ag_llm_ok / ag_tot) if ag_tot else None
        llm_acc_dis_pooled = float(100.0 * dis_llm_ok / dis_tot) if dis_tot else None
        mean_gamma_ag = float(ag_gamma_sum / ag_tot) if ag_tot else None
        mean_gamma_dis = float(dis_gamma_sum / dis_tot) if dis_tot else None
        cond_cal_mean = dict(
            llm_accuracy_agree_pct=llm_acc_ag_pooled,
            llm_accuracy_disagree_pct=llm_acc_dis_pooled,
            llm_accuracy_agree_minus_disagree_pp=(
                float(llm_acc_ag_pooled - llm_acc_dis_pooled)
                if (llm_acc_ag_pooled is not None and llm_acc_dis_pooled is not None)
                else None
            ),
            mean_gamma_agree=mean_gamma_ag,
            mean_gamma_disagree=mean_gamma_dis,
            mean_gamma_agree_minus_disagree=(
                float(mean_gamma_ag - mean_gamma_dis)
                if (mean_gamma_ag is not None and mean_gamma_dis is not None)
                else None
            ),
            recalibration_5fold=recal_summary,
        )

    agg = dict(
        n_seeds=len(reports),
        seeds=[r["seed"] for r in reports],
        cluster_key=effective_cluster,
        consensus_breaking_share_per_seed_mean=float(
            np.mean([r["consensus_breaking"]["consensus_breaking_share"] for r in reports])
        ),
        consensus_breaking_share_pooled=float(
            100.0 * tot_h_ag / (tot_h_ag + tot_h_dis)
        )
        if (tot_h_ag + tot_h_dis) > 0
        else 0.0,
        pooled_test_odds_and_lambda=pooled_test,
        random_skip_expected=dict(
            expected_harms_avoided_pct=100.0 * agree_frac_pooled,
            expected_repairs_kept_pct=100.0 * (1.0 - agree_frac_pooled),
        ),
        midpoint_decomposition=midpoint_decomposition(
            pooled_test["agree"], pooled_test["disagree"]
        ),
        breaking_condition_pooled=pooled_breaking_condition_diagnostics(test_runs_all),
        disagreement_selection_pooled=pooled_disagreement_selection_diagnostics(test_runs_all),
        fusion_output_outcomes=fusion_output_outcomes(test_runs_all),
        skip_high_margins_undone=dict(
            undone_repairs_per_run=_mean_policy_field("policies", "skip_high_margins", "undone_repairs"),
            undone_harms_per_run=_mean_policy_field("policies", "skip_high_margins", "undone_harms"),
            repairs_kept_per_run=_mean_policy_field("policies", "skip_high_margins", "repairs_kept"),
            harms_kept_per_run=_mean_policy_field("policies", "skip_high_margins", "harms_kept"),
        ),
        policy_means=policy_means,
        conditional_calibration_mean=cond_cal_mean,
        label_conflict_oracle=label_conflict_oracle(
            pooled_test["agree"]["repairs"], pooled_test["agree"]["harms"], pooled_test["disagree"]["harms"]
        ),
        paired_contrasts=paired_contrasts,
        paired_contrasts_bonferroni=bonf_contrasts,
        macro_f1_skip_minus_ecra=paired_multiseed_cluster_bootstrap_metric_diff(
            skip_runs,
            default_pred_runs,
            metric="macro_f1",
            cluster_key=effective_cluster,
            n_draws=args.bootstrap_draws,
            seed=boot_seed,
        ),
    )
    if all("matched_rate_adoption" in r for r in reports):
        mra_agg = {}
        for rule in ("ecra_dis", "gamma_threshold", "p_llm_threshold"):
            tot_dis = sum(r["matched_rate_adoption"][rule].get("disagree_count", 0) for r in reports)
            tot_adopt = sum(r["matched_rate_adoption"][rule].get("adopt_count", 0) for r in reports)
            tot_ok = sum(r["matched_rate_adoption"][rule].get("adopt_correct", 0) for r in reports)
            mra_agg[rule] = dict(
                adopt_rate_pct=(
                    float(100.0 * tot_adopt / tot_dis)
                    if tot_dis > 0
                    else _mean_policy_field("matched_rate_adoption", rule, "adopt_rate_pct")
                ),
                precision_pct=(
                    float(100.0 * tot_ok / tot_adopt)
                    if tot_adopt > 0
                    else _mean_policy_field("matched_rate_adoption", rule, "precision_pct")
                ),
                weighted_f1=_mean_policy_field("matched_rate_adoption", rule, "weighted_f1"),
            )
        agg["matched_rate_adoption_mean"] = mra_agg
    by_emotion = agreement_skipping_by_emotion(
        test_runs_all,
        LABELS[config["dataset"]],
        config["confusable_pairs"],
        cluster_key=effective_cluster,
        draws=args.bootstrap_draws,
        seed=boot_seed,
    )
    by_emotion["all_emotions"]["macro_f1_delta"] = agg["macro_f1_skip_minus_ecra"]
    agg["agreement_skipping_by_emotion"] = by_emotion
    agg["calibration_by_group"] = pooled_calibration_by_group(test_runs_all)
    if len(val_runs_all) == len(reports) and val_runs_all:
        pooled_val_ag = pooled_break_even_stats(val_runs_all, group="agree", admitted_only=True)
        mean_test_total = float(np.mean([len(rs) for rs in test_runs_all]))
        agg["pooled_val_agreements"] = pooled_val_ag
        agg["val_seeds_harm_gt_repair"] = pooled_val_ag["seeds_harm_gt_repair"]
        agg["pooled_val_forecast"] = forecast_skip_accuracy(
            pooled_val_ag, pooled_test["agree"]["count"], mean_test_total
        )
        n_val_inf = int(round(pooled_val_ag["repairs"] + pooled_val_ag["harms"]))
        tot_val_inf = pooled_val_ag["total_repairs"] + pooled_val_ag["total_harms"]
        theta_val = (
            float(pooled_val_ag["total_harms"] / tot_val_inf) if tot_val_inf > 0 else 0.5
        )
        val_change_rate = (
            float(tot_val_inf / pooled_val_ag["total_count"])
            if pooled_val_ag["total_count"] > 0
            else 0.0
        )
        req_5pct = validation_required_agreements(val_change_rate, theta_val, max_error=0.05)
        agg["validation_check_error"] = dict(
            n_informative_per_run=n_val_inf,
            theta_val=theta_val,
            change_rate=val_change_rate,
            required_admitted_agreements_5pct=req_5pct["required_agreements"],
            required_admitted_agreements_5pct_error_prob=req_5pct["error_prob"],
            **validation_check_error_bound(n_val_inf, theta_val),
        )
        agg["validation_breakeven_ci"] = validation_breakeven_ci(
            val_runs_all,
            cluster_key=effective_cluster,
            draws=args.bootstrap_draws,
            seed=boot_seed,
        )
        obs = 100.0 * agg["label_conflict_oracle"]["skip_net"] / mean_test_total
        agg["clean_validation_policy_risk"] = validation_policy_risk(
            val_runs_all, [None] * len(val_runs_all), obs, cluster_key=effective_cluster,
            draws=args.bootstrap_draws, seed=boot_seed,
            test_delta_wf1=policy_means["skip_agreements"]["weighted_f1"] - policy_means["default_ecra"]["weighted_f1"],
        )
    if effective_cluster == "series":
        agg["series_exact_tests"] = series_exact_tests(
            skip_runs, default_pred_runs, cluster_key=effective_cluster
        )
    if all(cuts is not None for cuts in margin_cutpoints):
        agg["margin_quartiles"] = pooled_margin_quartile_analysis(
            test_runs_all, margin_cutpoints, cluster_key=effective_cluster,
            draws=args.bootstrap_draws, seed=boot_seed,
        )
    agg_path = directory / "replay_aggregate.json"
    agg_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"wrote replay summary for {len(reports)} seed(s) to {out_path} and {agg_path}")


def _attach_self_consistency(runs, work, sc_file=None, cache_file=None):
    sc_map = {}
    candidates = []
    if sc_file:
        candidates.append(Path(sc_file))
    else:
        candidates.append(Path(work) / "self_consistency.jsonl")
        candidates.append(Path(work) / (cache_file or "cache.jsonl"))
    for cand in candidates:
        if cand.exists():
            for rec in read_jsonl(cand):
                if rec.get("self_consistency") is not None:
                    sc_map[(str(rec["vid"]), int(rec["turn_id"]))] = float(rec["self_consistency"])
            if sc_map:
                break
    if not sc_map:
        return runs
    enriched = []
    for rows in runs:
        out_rows = []
        for r in rows:
            if r.get("self_consistency") is None:
                val = sc_map.get((str(r["vid"]), int(r["turn_id"])))
                if val is not None:
                    r = dict(r, self_consistency=val)
            out_rows.append(r)
        enriched.append(out_rows)
    return enriched


def command_filter_replay(args, config):
    directory = run_directory(args)
    runs = sorted(path for path in directory.iterdir() if (path / "test_predictions.jsonl").exists())
    if not runs:
        raise FileNotFoundError(f"no test_predictions.jsonl found under {directory}")
    default_cluster = config.get("cluster_key", "series" if config["dataset"] == "M3ED" else "vid")
    cluster_key = args.cluster_key or default_cluster
    test_runs = [read_jsonl(path / "test_predictions.jsonl") for path in runs]
    test_runs = _attach_self_consistency(
        test_runs,
        args.work,
        sc_file=getattr(args, "self_consistency_file", None),
        cache_file=getattr(args, "cache_file", None),
    )
    report = filter_replay_analysis(
        test_runs,
        delta_gamma=config["confidence_threshold"],
        delta_rho=config["support_threshold"],
        cluster_key=cluster_key,
        draws=args.bootstrap_draws,
        seed=config["seeds"][0],
    )
    report["alternative_filters"] = alternative_filters_replay(
        test_runs,
        delta_gamma=config["confidence_threshold"],
        delta_rho=config["support_threshold"],
        cluster_key=cluster_key,
        draws=args.bootstrap_draws,
        seed=config["seeds"][0],
        step_permutations=getattr(args, "step_permutations", 100),
    )
    out_path = Path(args.output) if getattr(args, "output", None) else directory / "filter_replay.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"filter replay ({report['seeds']} seeds, {report['clusters']} clusters): "
        f"avoided {report['avoided_harms_pct']:.1f}% / blocked {report['blocked_turns_at_risk_pct']:.1f}%, "
        f"share {report['per_run']['all']['share']:.1f}% -> {report['per_run']['admitted']['share']:.1f}%"
    )


def command_replay_reliability_routes(args, config):
    """Table 19 uses the same unfiltered SDT checkpoints as Table 1."""
    work = Path(args.work)
    directory = work / (args.name or "ablations/all_records_xi")
    splits = read_splits(work)
    features = prepare_m3ed_visual(load_features(config["features"]), splits["train"], config)
    cache = load_cache(work / (args.cache_file or "cache.jsonl"), features, config, splits=splits)
    seeds = args.seeds or config["seeds"]
    cases = {}
    constants = {}
    for seed in seeds:
        state = torch.load(directory / str(seed) / "best.pt", map_location="cpu", weights_only=False)
        run_config = state["config"]
        if run_config["dataset"] != config["dataset"] or run_config.get("backbone", "sdt") != "sdt":
            raise ValueError("Table 19 requires unfiltered SDT checkpoints for the requested corpus")
        model = ECRA(run_config, base_only=state["base_only"]).to(args.device)
        model.load_state_dict(state["state"])
        policies, constants[seed] = replay_reliability_routes(model, features, splits, run_config, cache, args.device)
        for name, rows in policies.items():
            cases.setdefault(name, []).append(rows)
        del model
    comparisons = {}
    for name, runs in cases.items():
        stats = filter_replay_analysis(
            runs, delta_gamma=config["confidence_threshold"], delta_rho=config["support_threshold"],
            cluster_key=args.cluster_key or config["cluster_key"], coverages=(),
            draws=args.bootstrap_draws, seed=config["seeds"][0], compute_wf1_contrasts=False,
        )
        gap = stats["contrasts"]["q on agreements, admitted - blocked"]
        share = stats["per_run"]["admitted"]["share"]
        comparisons[name] = dict(
            agreement_gap=dict(estimate=gap["estimate"] if np.isfinite(gap["estimate"]) else None,
                               ci95=gap["ci95"] if np.isfinite(gap["ci95"]).all() else None),
            admitted_share_pct=share if np.isfinite(share) else None,
            weighted_f1=stats["filter_and_skip"]["policies"]["admitted_fuse"]["weighted_f1"],
        )
    output = Path(args.output) if args.output else directory / "reliability_routes.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(dataset=config["dataset"], seeds=seeds, constants_by_seed=constants, comparisons=comparisons)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote reliability route comparisons to {output}")


def _load_sdt_audit_model(checkpoint, config, device, unfiltered=False):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    expected_fusion = "no_trust_scaling" if unfiltered else "ecra"
    if (state["base_only"] or cfg["dataset"] != config["dataset"] or cfg.get("backbone", "sdt") != "sdt"
            or cfg.get("fusion_mode", "ecra") != expected_fusion or cfg.get("use_admission", True) == unfiltered
            or cfg.get("skip_agreements") or cfg.get("consensus_preserving") or cfg.get("admission_mode", "hard") != "hard"
            or cfg.get("trust_mode", "default") != "default"
            or not all(cfg.get(key, True) for key in ("use_residual", "use_confidence", "use_support", "use_vad_hints"))):
        raise ValueError(f"{checkpoint} must be a matching SDT checkpoint with {expected_fusion} fusion")
    model = ECRA(cfg).to(device)
    model.load_state_dict(state["state"])
    return model, cfg


def command_replay_proposal_sources(args, config):
    work = Path(args.work)
    directory = work / (args.name or "runs")
    splits = read_splits(work)
    features = prepare_m3ed_visual(load_features(config["features"]), splits["train"], config)
    cache = load_cache(work / (args.cache_file or "cache.jsonl"), features, config, splits=splits)
    seeds = args.seeds or config["seeds"]
    cases = {}
    means = {}
    for seed in seeds:
        model, cfg = _load_sdt_audit_model(directory / str(seed) / "best.pt", config, args.device)
        runs, means[seed] = replay_proposal_sources(model, features, splits, cfg, cache, args.device)
        for name, rows in runs.items():
            cases.setdefault(name, []).append(rows)
        del model

    comparisons = {}
    for name, runs in cases.items():
        agree = pooled_break_even_stats(runs, group="agree")
        disagree = pooled_break_even_stats(runs, group="disagree")
        comparisons[name] = dict(
            disagreement_repair_rate_pct=disagree["repair_rate"],
            disagreement_harm_rate_pct=disagree["harm_rate"], agreement_harm_rate_pct=agree["harm_rate"],
            skip_gain_wf1=paired_skip_agreement_gain(runs, args.cluster_key or config["cluster_key"],
                                                     args.bootstrap_draws, config["seeds"][0]),
        )
    output = Path(args.output) if args.output else directory / "proposal_sources.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(dataset=config["dataset"], seeds=seeds, training_field_means_by_seed=means, comparisons=comparisons)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote proposal source comparisons to {output}")


def command_replay_step_table(args, config):
    """Table 25: step replays with separate admitted/blocked q_= on unfiltered SDT and lifted SDT + ECRA."""
    work = Path(args.work)
    unfiltered_dir = work / "ablations/all_records_xi"
    ecra_dir = work / (args.name or "runs")
    splits = read_splits(work)
    features = prepare_m3ed_visual(load_features(config["features"]), splits["train"], config)
    cache = load_cache(work / (args.cache_file or "cache.jsonl"), features, config, splits=splits)
    seeds = args.seeds or config["seeds"]
    cluster_key = args.cluster_key or config["cluster_key"]
    step_permutations = getattr(args, "step_permutations", 100)
    unfiltered_runs, ecra_lifted_runs = [], []
    for seed in seeds:
        for checkpoint, unfiltered, bucket in (
            (unfiltered_dir / str(seed) / "best.pt", True, unfiltered_runs),
            (ecra_dir / str(seed) / "best.pt", False, ecra_lifted_runs),
        ):
            model, cfg = _load_sdt_audit_model(checkpoint, config, args.device, unfiltered=unfiltered)
            bucket.append(
                collect_lifted_filter_predictions(
                    model, features, splits["test"], cfg, cache, args.device
                )
            )
            del model
            if torch.device(args.device).type == "cuda":
                torch.cuda.empty_cache()

    options = dict(
        delta_gamma=config["confidence_threshold"],
        delta_rho=config["support_threshold"],
        cluster_key=cluster_key,
        draws=args.bootstrap_draws,
        seed=config["seeds"][0],
        step_permutations=step_permutations,
    )
    report = dict(
        dataset=config["dataset"],
        seeds=seeds,
        cluster_key=cluster_key,
        sdt_all_turns=step_replay_summary(unfiltered_runs, **options),
        sdt_ecra_lifted=step_replay_summary(ecra_lifted_runs, **options),
    )
    output = Path(args.output) if args.output else work / "step_replay.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote Table 25 step replays to {output}")


def command_sample_annotation_sets(args, config):
    work = Path(args.work)
    destination = work / "annotation_sets"
    splits = read_splits(work)
    features = load_features(config["features"])
    prompts_path = work / "prompts.jsonl"
    prompts = read_jsonl(prompts_path)
    check_annotation_records(prompts, features, splits)
    expected_turns = sum(len(features["labels"][vid]) for vids in splits.values() for vid in vids)
    if len(prompts) != expected_turns:
        raise ValueError("annotation sampling requires all train, validation, and test prompts")
    generator = args.generator or config["generator"]
    if args.generator is None and (work / "generation.json").exists():
        generator = json.loads((work / "generation.json").read_text(encoding="utf-8"))["generator"]
    destination.mkdir(parents=True, exist_ok=True)
    sets = sample_annotation_sets(config, prompts_path, destination, args.device, generator, seed=args.sample_seed)
    for i, records in enumerate(sets, start=1):
        sample_dir = destination / f"sample_{i}"
        sample_dir.mkdir(exist_ok=True)
        write_jsonl(sample_dir / "raw_cache.jsonl", records)
        _calibrate_work(features, splits, config, sample_dir)


def command_replay_annotation_sets(args, config):
    work = Path(args.work)
    directory = work / (args.name or "runs")
    destination = work / "annotation_sets"
    splits = read_splits(work)
    features = prepare_m3ed_visual(load_features(config["features"]), splits["train"], config)
    seeds = args.seeds or config["seeds"]
    cluster_key = args.cluster_key or config["cluster_key"]
    greedy_path = work / (args.cache_file or "cache.jsonl")
    greedy_labels = {
        (row["vid"], row["turn_id"]): row["label"] for row in read_jsonl(greedy_path)
        if row["valid"] and row["vid"] in splits["test"]
    }
    caches = {"greedy": greedy_path, **{f"sample_{i}": destination / f"sample_{i}" / "cache.jsonl"
                                      for i in range(1, SELF_CONSISTENCY_SAMPLES + 1)}}
    test_vids = set(splits["test"])
    expected_turns = sum(len(features["labels"][vid]) for vids in splits.values() for vid in vids)
    for path in caches.values():
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; run sample-annotation-sets to prepare sampled caches")
    reports = {}
    for name, path in caches.items():
        records = read_jsonl(path)
        if len(records) != expected_turns:
            raise ValueError(f"{path} must cover all train, validation, and test turns")
        cache = load_cache(path, features, config, splits=splits)
        same_labels = [rec["label"] == greedy_labels[(rec["vid"], rec["turn_id"])] for rec in records
                       if rec["valid"] and rec["vid"] in test_vids and (rec["vid"], rec["turn_id"]) in greedy_labels]
        unfiltered_runs, ecra_runs = [], []
        for seed in seeds:
            for checkpoint, unfiltered, runs in (
                (work / "ablations/all_records_xi" / str(seed) / "best.pt", True, unfiltered_runs),
                (directory / str(seed) / "best.pt", False, ecra_runs),
            ):
                model, cfg = _load_sdt_audit_model(checkpoint, config, args.device, unfiltered=unfiltered)
                loader = make_loader(features, splits["test"], cfg, cache)
                runs.append(collect_predictions(model, loader, args.device))
                del model
        stats = filter_replay_analysis(
            unfiltered_runs, delta_gamma=config["confidence_threshold"], delta_rho=config["support_threshold"],
            cluster_key=cluster_key, coverages=(), draws=args.bootstrap_draws, seed=config["seeds"][0],
            compute_wf1_contrasts=False,
        )
        rise = stats["contrasts"]["share, admitted - all"]
        reports[name] = dict(
            same_label_pct=100 * float(np.mean(same_labels)) if name != "greedy" and same_labels else None,
            same_label_common_turns=len(same_labels) if name != "greedy" else None,
            share_rise_pp=rise["estimate"] if np.isfinite(rise["estimate"]) else None,
            share_rise_ci95=rise["ci95"] if np.isfinite(rise["ci95"]).all() else None,
            skip_gain_wf1=paired_skip_agreement_gain(ecra_runs, cluster_key, args.bootstrap_draws, config["seeds"][0]),
        )

    greedy = reports.pop("greedy")
    means, minima = {}, {}
    for metric in ("same_label_pct", "share_rise_pp", "skip_gain_wf1"):
        values = {name: row[metric]["mean"] if metric == "skip_gain_wf1" else row[metric] for name, row in reports.items()}
        if any(value is None for value in values.values()):
            means[metric] = minima[metric] = None
            continue
        lowest = min(values, key=values.__getitem__)
        means[metric] = float(np.mean(list(values.values())))
        minima[metric] = dict(sample=lowest, value=values[lowest])
    report = dict(dataset=config["dataset"], seeds=seeds, greedy=greedy, sampled=reports,
                  sampled_mean=means, sampled_lowest=minima)
    output = Path(args.output) if args.output else destination / "annotation_stability.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote annotation-set stability to {output}")


def command_benchmark_cost(args, config):
    from .benchmark import benchmark_offline, benchmark_recognizer_and_fusion

    if not args.checkpoint:
        raise ValueError("benchmark-cost requires --checkpoint with a trained SDT + ECRA model")
    work = Path(args.work)
    splits = read_splits(work)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if state["config"]["dataset"] != config["dataset"]:
        raise ValueError("benchmark checkpoint and feature configuration must use the same corpus")
    config = dict(state["config"], **{key: config[key] for key in LOCAL_PATHS})
    if state["base_only"] or config.get("backbone", "sdt") != "sdt" or config.get("fusion_mode", "ecra") != "ecra":
        raise ValueError("Table 21 requires a default SDT + ECRA checkpoint")
    features = prepare_m3ed_visual(load_features(config["features"]), splits["train"], config)
    generator = args.generator or config["generator"]
    if args.generator is None and (work / "generation.json").exists():
        generator = json.loads((work / "generation.json").read_text(encoding="utf-8"))["generator"]
    stages = benchmark_offline(features, splits, config, read_jsonl(work / "prompts.jsonl"), args.device, generator)
    if torch.device(args.device).type == "cuda":
        torch.cuda.empty_cache()
    cache = load_cache(work / (args.cache_file or "cache.jsonl"), features, config, splits=splits)
    model = ECRA(config).to(args.device)
    model.load_state_dict(state["state"])
    stages.update(benchmark_recognizer_and_fusion(model, features, splits["test"], config, cache, args.device))
    device = torch.device(args.device)
    report = dict(dataset=config["dataset"], checkpoint=str(args.checkpoint), generator=str(generator),
                  device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  stages=stages)
    output = Path(args.output) if args.output else work / "cost_by_stage.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote stage costs to {output}")


def command_permute_fields(args, config):
    directory = run_directory(args)
    features = load_features(config["features"])
    splits = read_splits(args.work)
    features = prepare_m3ed_visual(features, splits["train"], config)
    cache_path = Path(args.work) / (getattr(args, "cache_file", None) or "cache.jsonl")
    cache = load_cache(cache_path, features, config, splits=splits)

    if getattr(args, "checkpoint", None):
        ckpts = [(42, Path(args.checkpoint))]
    else:
        ckpts = [
            (int(p.name) if p.name.isdigit() else 42, p / "best.pt")
            for p in sorted(directory.iterdir())
            if (p / "best.pt").exists()
        ]
    if not ckpts:
        raise FileNotFoundError(f"no best.pt checkpoints found under {directory}")

    per_seed = []
    for seed, ckpt_path in ckpts:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        run_cfg = dict(state["config"], **{key: config[key] for key in LOCAL_PATHS})
        model = ECRA(run_cfg, base_only=state["base_only"]).to(args.device)
        model.load_state_dict(state["state"])
        res = evaluate_appraisal_hint_permutation(
            model,
            features,
            splits[args.split],
            run_cfg,
            cache,
            args.device,
            n_permutations=args.permutations,
            seed=seed,
        )
        per_seed.append(dict(seed=seed, **res))
        del model
        torch.cuda.empty_cache()

    pooled_added_harms = int(sum(r["total_added_harms"] for r in per_seed))
    pooled_correct_evals = int(sum(r["total_correct_agreement_evals"] for r in per_seed))
    pooled_delta = (
        float(100.0 * pooled_added_harms / pooled_correct_evals)
        if pooled_correct_evals > 0
        else 0.0
    )
    summary = dict(
        n_seeds=len(per_seed),
        n_permutations=args.permutations,
        split=args.split,
        base_agree_harm_rate_pct=float(np.mean([r["base_agree_harm_rate_pct"] for r in per_seed])),
        permuted_agree_harm_rate_pct=float(
            np.mean([r["permuted_agree_harm_rate_pct"] for r in per_seed])
        ),
        delta_harms_per_100_correct_agreements=float(
            np.mean([r["delta_harms_per_100_correct_agreements"] for r in per_seed])
        ),
        pooled_added_harms=pooled_added_harms,
        pooled_correct_agreement_evals=pooled_correct_evals,
        pooled_delta_harms_per_100_correct_agreements=pooled_delta,
        per_seed=per_seed,
    )
    out_path = (
        Path(args.output)
        if getattr(args, "output", None)
        else directory / "appraisal_hint_permutation.json"
    )
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"appraisal+hint permutation ({summary['n_seeds']} seeds x {args.permutations} perms): "
        f"{summary['delta_harms_per_100_correct_agreements']:+.2f} harms / 100 correct agreements"
    )


def _load_retrieved_label_map(work, cache_file, dataset):
    path = Path(work) / (cache_file or "cache.jsonl")
    if not path.exists():
        return None
    label_to_idx = {lbl: idx for idx, lbl in enumerate(LABELS[dataset])}
    mapping = {}
    for rec in read_jsonl(path):
        examples = rec.get("examples")
        if examples:
            mapping[(str(rec["vid"]), int(rec["turn_id"]))] = [
                label_to_idx[ex["label"]]
                for ex in examples
                if ex.get("label") in label_to_idx
            ]
    return mapping or None


def command_sweep(args, config):
    directory = run_directory(args)
    use_checkpoint = getattr(args, "recompute_mode", "logit") == "checkpoint"
    input_name = "best.pt" if use_checkpoint else "test_predictions.jsonl"
    runs = sorted(
        path
        for path in directory.iterdir()
        if (path / "test_predictions.jsonl").exists() or (path / "best.pt").exists()
    )
    if not runs or any(not (path / input_name).exists() for path in runs):
        raise FileNotFoundError(f"sweep requires {input_name} for each seed under {directory}")
    cache_path = Path(args.work) / (getattr(args, "cache_file", None) or "cache.jsonl")
    retrieved_labels = _load_retrieved_label_map(
        args.work, getattr(args, "cache_file", None), config["dataset"]
    )
    default_cluster = config.get("cluster_key", "series" if config["dataset"] == "M3ED" else "vid")
    cluster_key = args.cluster_key or default_cluster
    perturbation_seeds = tuple(args.perturbation_seeds)

    val_runs_all = []
    for path in runs:
        val_path = path / "val_predictions.jsonl"
        if not val_path.exists():
            raise FileNotFoundError(f"val_predictions.jsonl required for sweep in {path}")
        val_runs_all.append(read_jsonl(val_path))

    # Pool the clean validation counts for the Appendix C forecasts.
    validate_cluster_ids(val_runs_all, cluster_key)
    pooled_val_ag = pooled_break_even_stats(val_runs_all, group="agree", admitted_only=True)
    val_be_ci = validation_breakeven_ci(
        val_runs_all,
        cluster_key=cluster_key,
        draws=args.bootstrap_draws,
        seed=config["seeds"][0],
    )

    features, splits, cache = None, None, None
    if use_checkpoint:
        features = load_features(config["features"])
        splits = read_splits(args.work)
        features = prepare_m3ed_visual(features, splits["train"], config)
        cache = load_cache(cache_path, features, config, splits=splits)

    reports = []
    all_test_rows = []
    level_draw_preds = {}
    level_val_preds = {}
    for path, val_rows in zip(runs, val_runs_all):
        seed = int(path.name) if path.name.isdigit() else 42
        if use_checkpoint:
            state = torch.load(path / "best.pt", map_location="cpu", weights_only=False)
            run_cfg = dict(state["config"], **{key: config[key] for key in LOCAL_PATHS})
            model = ECRA(run_cfg, base_only=state["base_only"]).to(args.device)
            model.load_state_dict(state["state"])
            sw, test_rows = evaluate_checkpoint_degradation_sweep(
                model,
                features,
                splits["test"],
                pooled_val_ag,
                run_cfg,
                cache,
                args.device,
                val_vids=splits["val"],
                noise_scales=tuple(args.noise_scales),
                corruption_rates=tuple(args.corruption_rates),
                perturbation_seeds=perturbation_seeds,
                retrieved_labels=retrieved_labels,
                corruption_target=getattr(args, "corruption_target", "non_gold"),
                return_draw_predictions=True,
                return_validation_draws=True,
                require_retrieval_evidence=True,
            )
            del model
            torch.cuda.empty_cache()
        else:
            test_rows = read_jsonl(path / "test_predictions.jsonl")
            sw = recognizer_degradation_sweep(
                test_rows,
                pooled_val_ag,
                noise_scales=tuple(args.noise_scales),
                corruption_rates=tuple(args.corruption_rates),
                perturbation_seeds=perturbation_seeds,
                val_rows=val_rows,
                retrieved_labels=retrieved_labels,
                corruption_target=getattr(args, "corruption_target", "non_gold"),
                return_draw_predictions=True,
                return_validation_draws=True,
                require_retrieval_evidence=True,
            )
        draw_preds = sw.pop("draw_predictions")
        for lvl, draws in sw.pop("validation_draws", {}).items():
            level_val_preds.setdefault(lvl, []).append(draws)
        all_test_rows.append(test_rows)
        for lvl, pairs in draw_preds.items():
            level_draw_preds.setdefault(lvl, []).append(pairs)
        reports.append(dict(seed=seed, sweep=sw))

    agg_levels = []
    n_levels = len(reports[0]["sweep"]["levels"])
    validate_cluster_ids(all_test_rows, cluster_key)
    eff_cluster = cluster_key
    mean_test_turns = float(np.mean([len(rows) for rows in all_test_rows]))
    for li in range(n_levels):
        lvl_entries = [r["sweep"]["levels"][li] for r in reports]
        lvl_name = lvl_entries[0]["level"]
        skip_runs_lvl = []
        def_preds_lvl = []
        for rows_s, draw_list in zip(all_test_rows, level_draw_preds[lvl_name]):
            for skip_p, def_p in draw_list:
                skip_runs_lvl.append(
                    [dict(r, prediction=int(p)) for r, p in zip(rows_s, skip_p)]
                )
                def_preds_lvl.append(def_p)
        ci_wf1 = paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs_lvl,
            def_preds_lvl,
            cluster_key=eff_cluster,
            n_draws=args.bootstrap_draws,
            seed=config["seeds"][0],
        )
        mean_G = float(np.mean([e["agree_count"] for e in lvl_entries]))
        mean_W = float(np.mean([e["wrong_agreements"] for e in lvl_entries]))
        mean_ok = mean_G - mean_W
        mean_B = float(np.mean([e["repairs"] for e in lvl_entries]))
        mean_H = float(np.mean([e["harms"] for e in lvl_entries]))
        corrupted_wrong = sum(e["corrupted_wrong_reference"] for e in lvl_entries)
        corrupted_agree = sum(e["corrupted_wrong_agreements"] for e in lvl_entries)
        val_G = sum(e["val_agree_count"] for e in lvl_entries)
        val_correct = sum(e["val_correct_agreements"] for e in lvl_entries)
        p_val = val_correct / val_G if val_G else None
        forecast = None
        if p_val is not None:
            forecast = forecast_skip_accuracy(
                pooled_val_ag, mean_G, mean_test_turns, test_agree_acc=p_val
            )["pred_delta_acc"]
        entry_agg = dict(
            level=lvl_name,
            noise_scale=lvl_entries[0]["noise_scale"],
            corruption_rate=lvl_entries[0]["corruption_rate"],
            admitted_count=float(np.mean([e["admitted_count"] for e in lvl_entries])),
            val_admitted_count=float(np.mean([e["val_admitted_count"] for e in lvl_entries])),
            agree_count=mean_G,
            correct_agreements=mean_ok,
            wrong_agreements=mean_W,
            corrupted_wrong_reference_agreement_pct=(100 * corrupted_agree / corrupted_wrong if corrupted_wrong else None),
            repairs=mean_B,
            harms=mean_H,
            p=float(100.0 * mean_ok / mean_G) if mean_G > 0 else 0.0,
            r=float(100.0 * mean_B / mean_W) if mean_W > 0 else 0.0,
            q=float(100.0 * mean_H / mean_ok) if mean_ok > 0 else 0.0,
            p_val=100.0 * p_val if p_val is not None else None,
            val_agree_count=val_G,
            val_correct_agreements=val_correct,
            pred_delta_acc=forecast,
            val_pred_delta_acc=forecast,
            obs_delta_acc=float(np.mean([e["obs_delta_acc"] for e in lvl_entries])),
            obs_delta_acc_sd=float(np.mean([e["obs_delta_acc_sd"] for e in lvl_entries])),
            obs_delta_wf1=float(np.mean([e["obs_delta_wf1"] for e in lvl_entries])),
            obs_delta_wf1_ci95=[ci_wf1["ci_low"], ci_wf1["ci_high"]],
            wf1_first_order={
                key: np.mean([e["wf1_first_order"][key] for e in lvl_entries], axis=0).tolist()
                for key in lvl_entries[0]["wf1_first_order"]
            },
        )
        if lvl_name in level_val_preds:
            entry_agg["validation_policy_risk"] = validation_policy_risk(
                val_runs_all, level_val_preds[lvl_name], entry_agg["obs_delta_acc"],
                cluster_key=eff_cluster, draws=args.bootstrap_draws, seed=config["seeds"][0],
                test_delta_wf1=entry_agg["obs_delta_wf1"],
            )
        agg_levels.append(entry_agg)

    degraded_levels = [
        e for e in agg_levels
        if e["noise_scale"] > 0 or e["corruption_rate"] > 0
    ]
    forecast_summary = degradation_forecast_summary(agg_levels)
    degraded_summary = degradation_forecast_summary(degraded_levels)
    risk_levels = [e["validation_policy_risk"] for e in agg_levels if "validation_policy_risk" in e]
    max_risk = None
    if risk_levels:
        max_risk = {
            policy: dict(
                max_expected_loss_pp=float(max(r[policy]["expected_loss_pp"] for r in risk_levels)),
                max_expected_loss_wf1_pp=float(
                    max(r[policy]["expected_loss_wf1_pp"] for r in risk_levels if "expected_loss_wf1_pp" in r[policy])
                ),
            )
            for policy in ("forecast", "direct_acc", "direct_wf1")
        }
    payload = dict(
        per_seed=reports,
        summary=dict(
            recompute_mode="checkpoint_full" if use_checkpoint else "logit_gate_only",
            dataset=config["dataset"],
            seeds=[report["seed"] for report in reports],
            n_seeds=len(reports),
            n_draws=len(perturbation_seeds),
            perturbation_seeds=list(perturbation_seeds),
            corruption_target=getattr(args, "corruption_target", "non_gold"),
            val_ceiling_pct=pooled_val_ag["ceiling"],
            val_pooled_agreements=pooled_val_ag,
            val_breakeven_ci95=val_be_ci["ci95"] if val_be_ci is not None else None,
            p_cross_pct=degradation_crossing_pct(agg_levels),
            p_cross_acc_pct=degradation_crossing_pct(agg_levels, "obs_delta_acc"),
            mae_pp=forecast_summary["mae_pp"],
            val_mae_pp=forecast_summary["mae_pp"],
            sign_correct=forecast_summary["sign_correct"],
            val_sign_correct=forecast_summary["sign_correct"],
            wrong_sign_levels=forecast_summary["wrong_sign_levels"],
            degraded_sign_correct=degraded_summary["sign_correct"],
            degraded_wrong_sign_levels=degraded_summary["wrong_sign_levels"],
            degraded_validation_forecast=degraded_summary,
            max_validation_policy_risk=max_risk,
            levels=agg_levels,
        ),
    )
    if payload["summary"]["corruption_target"] == "non_cached":
        filename = "sweep_no_gold_layer_rerun.json" if use_checkpoint else "sweep_no_gold.json"
    else:
        filename = "crossover_layer_rerun.json" if use_checkpoint else "crossover_sweep.json"
    out_path = Path(args.output) if getattr(args, "output", None) else directory / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"wrote crossover sweep ({payload['summary']['recompute_mode']}) "
        f"for {len(reports)} seed(s) to {out_path}"
    )


def read_named_prediction_runs(entries, option, split="test"):
    runs = {}
    for entry in entries or ():
        name, separator, directory = entry.partition("=")
        if not separator or not name or not directory or name in runs:
            raise ValueError(f"provide each {option} as a unique NAME=RUN_DIRECTORY")
        paths = sorted(Path(directory).glob(f"*/{split}_predictions.jsonl"))
        if not paths:
            raise FileNotFoundError(f"no seed {split} predictions in {directory}")
        runs[name] = {int(p.parent.name): read_jsonl(p) for p in paths}
    return runs


_JOINT_DEGRADATION_GRID = ((0, 0), (0.5, 0.10), (1, 0.20), (1.5, 0.35), (2, 0.50))
_DEGRADATION_CONTROLS = {
    "recognizer_only": ("sweep_rec_only.json", "logit_gate_only", "non_gold",
                        tuple((noise, 0) for noise, _ in _JOINT_DEGRADATION_GRID)),
    "cache_only": ("sweep_cache_only.json", "logit_gate_only", "non_gold",
                   tuple((0, rate) for _, rate in _JOINT_DEGRADATION_GRID)),
    "no_gold": ("sweep_no_gold.json", "logit_gate_only", "non_cached", _JOINT_DEGRADATION_GRID),
    "no_gold_layer_rerun": ("sweep_no_gold_layer_rerun.json", "checkpoint_full", "non_cached", _JOINT_DEGRADATION_GRID),
}


def _degradation_report_entry(report, reference, corpus, mode, target, grid):
    if report["seeds"] != reference["seeds"] or report["perturbation_seeds"] != reference["perturbation_seeds"]:
        raise ValueError(f"{corpus}: the sweeps must use the same model and perturbation seeds")
    levels = report["levels"]
    actual_grid = tuple((row["noise_scale"], row["corruption_rate"]) for row in levels)
    if (report["dataset"] != corpus or report["recompute_mode"] != mode or report["corruption_target"] != target
            or actual_grid != grid or [row["level"] for row in levels] != ["L1", "L2", "L3", "L4", "L5"]):
        raise ValueError(f"{corpus}: expected the five paper levels for {mode} with {target} corruption")
    return dict(val_ceiling_pct=report["val_ceiling_pct"], p_cross_pct=degradation_crossing_pct(levels),
                p_cross_acc_pct=degradation_crossing_pct(levels, "obs_delta_acc"),
                degraded_validation_forecast=degradation_forecast_summary(levels[1:]), levels=levels)


def combine_degradation_reports(corpus_reports, control_reports=None):
    """Combine the joint sweeps in Table 10 and the channel controls in Table 11."""
    by_corpus, cases = {}, []
    for corpus in ("IEMOCAP", "MELD"):
        fixed, rerun = corpus_reports[corpus]
        by_corpus[corpus] = {}
        for report, mode in ((fixed, "logit_gate_only"), (rerun, "checkpoint_full")):
            by_corpus[corpus][mode] = _degradation_report_entry(
                report, fixed, corpus, mode, "non_gold", _JOINT_DEGRADATION_GRID,
            )
            for row in report["levels"][1:]:
                forecast = row["val_pred_delta_acc"]
                observed = row["obs_delta_acc"]
                sign_correct = None if forecast is None else bool((forecast > 1e-12) == (observed > 1e-12))
                cases.append(dict(corpus=corpus, mode=mode, level=row["level"], sign_correct=sign_correct,
                                  forecast_delta_acc=forecast, observed_delta_acc=observed,
                                  wrong_choice_cost_acc_pp=abs(observed) if sign_correct is False else None))
    result = dict(corpora=by_corpus, conditions=cases, n_conditions=len(cases),
                  n_forecast_available=sum(row["sign_correct"] is not None for row in cases),
                  n_sign_correct=sum(row["sign_correct"] is True for row in cases))
    if control_reports is not None:
        controls = {
            corpus: {
                name: _degradation_report_entry(reports[name], corpus_reports[corpus][0], corpus, mode, target, grid)
                for name, (_, mode, target, grid) in _DEGRADATION_CONTROLS.items()
            }
            for corpus, reports in control_reports.items()
        }
        rerun_stats = [controls[corpus]["no_gold_layer_rerun"]["degraded_validation_forecast"] for corpus in by_corpus]
        result["controls"] = controls
        result["no_gold_layer_rerun_forecast"] = dict(
            n_conditions=4 * len(by_corpus),
            n_forecast_available=sum(stats["n_forecast_available"] for stats in rerun_stats),
            n_sign_correct=sum(stats["sign_correct"] for stats in rerun_stats),
        )
    return result


def _read_deployment_reports(entries, option, corpora):
    reports = {}
    for entry in entries or ():
        corpus, sep, filename = entry.partition("=")
        corpus = corpus.upper()
        if not sep or not filename or corpus not in corpora or corpus in reports:
            raise ValueError(f"use one {option} CORPUS=REPORT per IEMOCAP or MELD report")
        report = json.loads(Path(filename).read_text(encoding="utf-8"))
        if report.get("dataset", corpus) != corpus:
            raise ValueError(f"{filename} does not contain a {corpus} report")
        reports[corpus] = report
    return reports


def command_summarize_degradation(args, config):
    directories = {}
    for entry in args.corpus_run or []:
        corpus, sep, directory = entry.partition("=")
        corpus = corpus.upper()
        if not sep or not directory or corpus in directories:
            raise ValueError("use one --corpus-run NAME=RUN_DIRECTORY for each corpus")
        directories[corpus] = Path(directory)
    if set(directories) != {"IEMOCAP", "MELD"}:
        raise ValueError("summarize-degradation requires IEMOCAP and MELD run directories")
    reports = {
        corpus: [json.loads((directory / name).read_text(encoding="utf-8"))["summary"]
                 for name in ("crossover_sweep.json", "crossover_layer_rerun.json")]
        for corpus, directory in directories.items()
    }
    controls = None
    if getattr(args, "include_degradation_controls", False):
        controls = {
            corpus: {name: json.loads((directory / filename).read_text(encoding="utf-8"))["summary"]
                     for name, (filename, _, _, _) in _DEGRADATION_CONTROLS.items()}
            for corpus, directory in directories.items()
        }
    result = combine_degradation_reports(reports, controls)
    asr = _read_deployment_reports(getattr(args, "asr_report", None), "--asr-report", directories)
    mkfm = _read_deployment_reports(getattr(args, "mkfm_report", None), "--mkfm-report", directories)
    if asr or mkfm:
        deployment = {}
        for corpus, report in asr.items():
            gain = report["skip_minus_ecra_wf1"]
            agreement = report["agreements"]
            val_asr_fc = report.get("forecast_using_asr_val_reference_accuracy")
            test_asr_fc = report["forecast_using_asr_reference_accuracy"]
            chosen_fc = val_asr_fc if val_asr_fc is not None else test_asr_fc
            deployment.setdefault(corpus, {})["ASR"] = dict(
                p=agreement["ref_acc"], correct_agreements=agreement["ref_ok"], wrong_agreements=agreement["ref_err"],
                val_pred_delta_acc=chosen_fc["pred_delta_acc"],
                forecast_source="asr_val" if val_asr_fc is not None else "asr_test",
                obs_delta_acc=report["observed_delta_acc"], obs_delta_wf1=gain["mean"],
                obs_delta_wf1_ci95=[gain["ci_low"], gain["ci_high"]], wer_pct=report["transcript_quality"]["wer_pct"],
            )
        for corpus, report in mkfm.items():
            gain = report["skip_minus_default_ci"]
            val_ag = report.get("val_pooled_agreements")
            val_p_star = val_ag["ceiling"] if val_ag is not None else None
            deployment.setdefault(corpus, {})["MKFM+ACS"] = dict(
                p=report["agree_ref_acc_pct"],
                p_star_pct=val_p_star if val_p_star is not None else report["agree_ceiling_pct"],
                val_p_star_pct=val_p_star,
                test_p_star_pct=report["agree_ceiling_pct"],
                val_pred_delta_acc=report["forecast_delta_acc"],
                obs_delta_acc=report["observed_delta_acc"],
                obs_delta_wf1=report["delta_wf1"],
                obs_delta_wf1_ci95=[gain["ci_low"], gain["ci_high"]],
            )
        result["deployment"] = deployment
    output = Path(args.output) if args.output else Path(args.work) / "degradation_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote forecasts for {result['n_conditions']} degraded conditions to {output}")


def command_compare_break_even(args, config):
    if not args.corpus_run:
        raise ValueError("compare-break-even requires --corpus-run NAME=RUN_DIRECTORY")
    tests = read_named_prediction_runs(args.corpus_run, "--corpus-run")
    validation = read_named_prediction_runs(args.corpus_run, "--corpus-run", split="val")
    corpora = {}
    for name, test in tests.items():
        seeds = sorted(args.seeds or config["seeds"])
        if any(seed not in test or seed not in validation[name] for seed in seeds):
            raise ValueError(f"{name} is missing requested validation or test seeds")
        corpora[name] = ([validation[name][seed] for seed in seeds], [test[seed] for seed in seeds])
    report = cross_corpus_break_even(corpora)
    output = Path(args.output) if args.output else Path(args.work) / "cross_corpus_break_even.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote cross-corpus break-even analysis to {output}")


def command_compare_filter_gaps(args, config):
    tests = read_named_prediction_runs(args.corpus_run, "--corpus-run")
    names = {name.upper(): runs for name, runs in tests.items()}
    if len(tests) != len(LABELS) or names.keys() != LABELS.keys():
        raise ValueError("compare-filter-gaps requires one --corpus-run for each of IEMOCAP, MELD, and M3ED")
    seeds = sorted(args.seeds or config["seeds"])
    corpora = {}
    for name, runs in names.items():
        if any(seed not in runs for seed in seeds):
            raise ValueError(f"{name} is missing requested test seeds")
        corpora[name] = ([runs[seed] for seed in seeds], "series" if name == "M3ED" else "vid")
    report = pooled_corpus_agreement_harm_gap(
        corpora, delta_gamma=config["confidence_threshold"], delta_rho=config["support_threshold"],
        draws=args.bootstrap_draws, seed=config["seeds"][0],
    )
    report["seeds"] = seeds
    output = Path(args.output) if args.output else Path(args.work) / "combined_filter_gap.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote independently bootstrapped corpus gaps to {output}")


def command_compare_llms(args, config):
    variants = read_named_prediction_runs(args.llm_run, "--llm-run")
    report = compare_llm_variants(
        variants, args.baseline_llm, cluster_key=args.cluster_key or config["cluster_key"],
        draws=args.bootstrap_draws, seed=config["seeds"][0],
    )
    output = Path(args.output) if args.output else Path(args.work) / "llm_comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote LLM comparison to {output}")


def command_summarize_safeguards(args, config):
    """Summarize the retrained safeguards in Table 4 and Appendix B."""
    work = Path(args.work)
    entries = [f"unfiltered={work / 'ablations/all_records_xi'}",
               f"ecra={work / (args.name or 'runs')}"]
    if config["dataset"] != "M3ED":
        entries.extend([f"smaller_steps={work / 'ablations/all_records_tau_xi'}",
                        f"filter_only={work / 'ablations/no_trust_scaling'}"])
    variants = read_named_prediction_runs(entries, "safeguard run")
    seeds = sorted(args.seeds or config["seeds"])
    reference = {}
    matched = {}
    for name, runs in variants.items():
        if any(seed not in runs for seed in seeds):
            raise ValueError(f"{name} is missing the requested seed predictions")
        matched[name] = []
        for seed in seeds:
            index = index_prediction_turns(runs[seed])
            gold = {key: row["label"] for key, row in index.items()}
            if gold != reference.setdefault(seed, gold):
                raise ValueError(f"{name} and the unfiltered run have different labeled test turns for seed {seed}")
            if "admitted" not in next(iter(index.values())):
                raise ValueError(f"{name} requires fusion predictions with admission recorded")
            if name in ("unfiltered", "smaller_steps") and any(
                not row.get("admitted", False) for row in index.values() if row.get("valid", True)
            ):
                raise ValueError(f"{name} must update every valid annotation")
            matched[name].append(list(index.values()))

    summary = {}
    for name, runs in matched.items():
        stats = pooled_odds_and_lambda(runs)
        agree, disagree = stats["agree"], stats["disagree"]
        summary[name] = dict(
            harms_per_run=stats["all"]["harms"],
            harms_per_100_at_risk=stats["all"]["harm_rate"],
            consensus_breaking_share_pct=stats["consensus_breaking_share_pct"],
            label_conflict_oracle=label_conflict_oracle(
                agree["repairs"], agree["harms"], disagree["harms"]
            ),
            repairs_per_run=stats["all"]["repairs"],
            agree=agree,
            disagree=disagree,
        )
        net = stats["all"]["repairs"] - stats["all"]["harms"]
        oracle = summary[name]["label_conflict_oracle"]
        summary[name]["net_correct_by_policy_per_run"] = dict(
            fuse=net, veto=net + oracle["oracle_net"], skip=net + oracle["skip_net"],
        )
    unf = summary["unfiltered"]
    for name, entry in summary.items():
        if name == "unfiltered":
            continue
        entry["harm_reduction_vs_unfiltered_pct"] = dict(
            all=float(100.0 * (1.0 - entry["harms_per_run"] / unf["harms_per_run"])) if unf["harms_per_run"] > 0 else 0.0,
            agree=float(100.0 * (1.0 - entry["agree"]["harms"] / unf["agree"]["harms"])) if unf["agree"]["harms"] > 0 else 0.0,
            disagree=float(100.0 * (1.0 - entry["disagree"]["harms"] / unf["disagree"]["harms"])) if unf["disagree"]["harms"] > 0 else 0.0,
        )
    report = dict(seeds=seeds, separately_trained=summary)
    matched_retraining = matched_retraining_harm_rates(
        matched["unfiltered"], matched["ecra"],
        delta_gamma=config["confidence_threshold"], delta_rho=config["support_threshold"],
        cluster_key=getattr(args, "cluster_key", None) or config.get("cluster_key", "vid"),
        draws=getattr(args, "bootstrap_draws", 10000), seed=config["seeds"][0],
    )
    report["matched_retraining"] = matched_retraining
    report["retraining_vs_filter_replay"] = {}
    for group in ("agree", "disagree"):
        replay_stats = matched_retraining["replay_admitted"][group]
        replay_q = replay_stats["harm_rate"] if replay_stats["total_ref_ok"] else None
        ecra_stats = summary["ecra"][group]
        ecra_q = ecra_stats["harm_rate"] if ecra_stats["total_ref_ok"] else None
        report["retraining_vs_filter_replay"][group] = dict(
            replay_q_pct=replay_q, ecra_q_pct=ecra_q,
            relative_change_pct=100 * (ecra_q / replay_q - 1) if replay_q and ecra_q is not None else None,
        )
    for variant in ("ecra", "filter_only"):
        if variant in matched:
            decomposition = compare_variant_log_odds(matched["unfiltered"], matched[variant])
            report[f"unfiltered_to_{variant}_log_odds"] = {
                key: value if value is not None and np.isfinite(value) else None
                for key, value in decomposition.items()
            }
    output = Path(args.output) if args.output else work / "safeguard_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote safeguard summary for {len(seeds)} seeds to {output}")


def command_compare_baselines(args, config):
    """Appendix F: paired W-F1 comparisons against the causal baselines."""
    if not args.baseline_run:
        raise ValueError("compare-baselines needs at least one --baseline-run NAME=RUN_DIRECTORY")
    reference_dir = Path(args.work) / (args.name or "ablations/base_ecra")
    ecra_runs = read_named_prediction_runs([f"ECRA={reference_dir}"], "--name")["ECRA"]
    baseline_runs = read_named_prediction_runs(args.baseline_run, "--baseline-run")
    seeds = sorted(args.seeds or config["seeds"])
    if any(seed not in run for run in (ecra_runs, *baseline_runs.values()) for seed in seeds):
        raise ValueError("ECRA and all baselines must provide predictions for each selected seed")
    reference = [index_prediction_turns(ecra_runs[seed]) for seed in seeds]
    cluster_key = args.cluster_key or config["cluster_key"]
    if any(not row.get(cluster_key) for run in reference for row in run.values()):
        raise ValueError(f"ECRA predictions are missing the {cluster_key} cluster IDs")
    comparisons = {}
    for name, runs in baseline_runs.items():
        matched = []
        for seed, ecra in zip(seeds, reference):
            baseline = index_prediction_turns(runs[seed])
            if ecra.keys() != baseline.keys() or any(ecra[key]["label"] != baseline[key]["label"]
                                                     for key in ecra):
                raise ValueError(f"{name} and ECRA do not cover the same labeled test turns for seed {seed}")
            matched.append([baseline[key]["prediction"] for key in ecra])
        comparisons[name] = paired_multiseed_cluster_bootstrap_wf1_diff(
            [list(run.values()) for run in reference], matched, cluster_key=cluster_key,
            n_draws=args.bootstrap_draws, seed=seeds[0], n_permutations=args.bootstrap_draws,
        )
        comparisons[name]["pvalue"] = comparisons[name]["permutation_pvalue"]
    correction = holm_bonferroni_correction([result["permutation_pvalue"] for result in comparisons.values()])
    for result, adjusted in zip(comparisons.values(), correction["adjusted_pvalues"]):
        result["holm_pvalue"] = adjusted
    strongest = min(comparisons, key=lambda name: comparisons[name]["mean"])
    report = dict(seeds=seeds, cluster_key=cluster_key, family_size=len(comparisons), comparisons=comparisons,
                  strongest_baseline=dict(name=strongest, **comparisons[strongest]))
    output = Path(args.output) if args.output else reference_dir / "baseline_comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote comparisons against {len(comparisons)} baselines to {output}")


def command_summarize_heldout(args, config):
    """IEMOCAP held-out sessions and matched-coverage controls (Figure 9a)."""
    if config["dataset"] != "IEMOCAP":
        raise ValueError("summarize-heldout requires the IEMOCAP config")
    work = Path(args.work)
    seeds = sorted(args.seeds or config["seeds"])
    sessions = [f"Ses{i:02d}" for i in range(1, 6)]
    session_rows, skip_rows, margin_rows, default_predictions = [], [], [], []
    baseline_predictions = []
    scores_by_session = {}
    for session in sessions:
        fold = work / session
        runs = read_named_prediction_runs(
            [f"ecra={fold / 'runs'}", f"sdt={fold / 'base_runs'}"], "held-out session"
        )
        fold_rows, fold_skip, fold_margin, fold_predictions, fold_baseline = [], [], [], [], []
        ecra_scores, sdt_scores = [], []
        gold = None
        for seed in seeds:
            if any(seed not in variant for variant in runs.values()):
                raise ValueError(f"Missing ECRA or standalone SDT predictions for {session}, seed {seed}")
            ecra = index_prediction_turns(runs["ecra"][seed])
            baseline = index_prediction_turns(runs["sdt"][seed])
            current_gold = {key: row["label"] for key, row in ecra.items()}
            if not all(vid.startswith(session) for vid, _ in ecra):
                raise ValueError(f"Predictions for {session} include another session")
            if current_gold != {key: row["label"] for key, row in baseline.items()}:
                raise ValueError(f"ECRA and SDT must cover the same labeled turns for {session}, seed {seed}")
            if gold is not None and current_gold != gold:
                raise ValueError(f"All seeds must cover the same labeled turns for {session}")
            gold = current_gold
            rows = list(ecra.values())
            if any("admitted" not in row or "llm_label" not in row or "reference_margin" not in row for row in rows):
                raise ValueError(f"{session} needs original ECRA fusion predictions for the policy replays")
            policy = replay_policies(rows, return_predictions=True)
            fold_rows.append(rows)
            fold_predictions.append([row["prediction"] for row in rows])
            fold_baseline.append([baseline[key]["prediction"] for key in ecra])
            ecra_scores.append(policy["default_ecra"]["weighted_f1"])
            labels = [row["label"] for row in rows]
            sdt_scores.append(classification_metrics(
                labels, fold_baseline[-1], len(LABELS["IEMOCAP"])
            )["weighted_f1"])
            fold_skip.append([dict(row, prediction=pred) for row, pred in
                              zip(rows, policy["skip_agreements"]["predictions"])])
            fold_margin.append([dict(row, prediction=pred) for row, pred in
                                zip(rows, policy["skip_high_margins"]["predictions"])])
        session_rows.append(fold_rows)
        skip_rows.append(fold_skip)
        margin_rows.append(fold_margin)
        default_predictions.append(fold_predictions)
        baseline_predictions.append(fold_baseline)
        scores_by_session[session] = dict(
            ecra=float(np.mean(ecra_scores)), standalone_sdt=float(np.mean(sdt_scores))
        )

    options = dict(n_draws=args.bootstrap_draws, seed=seeds[0])
    summary = dict(
        seeds=seeds, sessions=sessions, wf1_by_session=scores_by_session,
        mean_wf1={
            key: float(np.mean([scores[key] for scores in scores_by_session.values()]))
            for key in ("ecra", "standalone_sdt")
        },
        ecra_minus_standalone_sdt=pooled_session_bootstrap_wf1_diff(
            session_rows, baseline_predictions, **options
        ),
        skip_agreements_minus_ecra=pooled_session_bootstrap_wf1_diff(
            skip_rows[:4], default_predictions[:4], **options
        ),
        skip_high_margins_minus_ecra=pooled_session_bootstrap_wf1_diff(
            margin_rows[:4], default_predictions[:4], **options
        ),
    )
    output = Path(args.output) if args.output else work / "heldout_sessions.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote held-out session summary to {output}")


def command_asr_replay(args, config):
    if not args.asr_features or config["dataset"] not in ("IEMOCAP", "MELD"):
        raise ValueError("asr-replay requires --asr-features and an IEMOCAP or MELD config")
    work = Path(args.work)
    splits = read_splits(work)
    directory = run_directory(args)
    runs = sorted(p.parent for p in directory.glob("*/best.pt"))
    if not runs:
        raise FileNotFoundError(f"no seed checkpoints in {directory}")
    first_state = torch.load(runs[0] / "best.pt", map_location="cpu", weights_only=False)
    if first_state["base_only"] or first_state["config"].get("skip_agreements"):
        raise ValueError("ASR replay requires a clean fusion checkpoint with agreement updates enabled")
    config = dict(first_state["config"], **{key: config[key] for key in LOCAL_PATHS})
    val_runs = [read_jsonl(path / "val_predictions.jsonl") for path in runs]
    clean_features = load_features(config["features"])
    asr_features = load_features(args.asr_features)
    has_val_asr = all(vid in asr_features["utterance_ids"] for vid in splits["val"])
    target_splits = ("val", "test") if has_val_asr else ("test",)
    clean_raw = [r for r in read_jsonl(work / "raw_cache.jsonl") if r["split"] not in target_splits]
    features, wer = replace_test_transcripts(clean_features, asr_features, splits["test"])
    val_wer = None
    if has_val_asr:
        features, val_wer = replace_test_transcripts(features, asr_features, splits["val"])

    generator = args.generator
    provenance = work / "generation.json"
    if provenance.exists():
        clean_generator = json.loads(provenance.read_text(encoding="utf-8"))["generator"]
        if generator is not None and Path(generator).resolve() != Path(clean_generator).resolve():
            raise ValueError("ASR replay must use the generator of the clean run")
        generator = clean_generator
    destination = directory / "asr"
    destination.mkdir(parents=True, exist_ok=True)
    _write_prompts(features, splits, config, destination, target_splits=target_splits)
    generate_annotations(config, destination, args.device, generator)
    asr_raw = read_jsonl(destination / "raw_cache.jsonl")
    calibrated, _ = calibrate_records(clean_raw + asr_raw, features, splits, config)
    cache_path = destination / "cache.jsonl"
    write_jsonl(cache_path, calibrated)
    cache = load_cache(cache_path, features, config, splits=splits)

    test_runs = []
    val_asr_runs = []
    skip_runs, fused_runs = [], []
    for path in runs:
        state = first_state if path == runs[0] else torch.load(path / "best.pt", map_location="cpu", weights_only=False)
        if state["base_only"] or state["config"].get("skip_agreements"):
            raise ValueError("ASR replay requires a clean fusion checkpoint with agreement updates enabled")
        run_cfg = dict(state["config"], **{key: config[key] for key in LOCAL_PATHS})
        model = ECRA(run_cfg).to(args.device)
        model.load_state_dict(state["state"])
        seed_dir = destination / path.name
        seed_dir.mkdir(exist_ok=True)
        if has_val_asr:
            _, v_rows = evaluate(model, features, splits["val"], run_cfg, cache, args.device, seed_dir, name="val")
            val_asr_runs.append(v_rows)
        _, rows = evaluate(model, features, splits["test"], run_cfg, cache, args.device, seed_dir)
        test_runs.append(rows)
        policies = replay_policies(rows, return_predictions=True)
        skipped = policies["skip_agreements"]["predictions"]
        skip_runs.append([dict(row, prediction=pred) for row, pred in zip(rows, skipped)])
        fused_runs.append([r["prediction"] for r in rows])
        del model
        torch.cuda.empty_cache()

    agreements = pooled_break_even_stats(test_runs)
    clean_validation = pooled_break_even_stats(val_runs)
    mean_turns = float(np.mean([len(rows) for rows in test_runs]))
    count = agreements["count"]
    val_asr_agreements = pooled_break_even_stats(val_asr_runs) if val_asr_runs else None
    result = dict(
        dataset=config["dataset"],
        transcript_quality=wer,
        val_transcript_quality=val_wer,
        agreements=agreements,
        val_asr_agreements=val_asr_agreements,
        clean_validation=clean_validation,
        forecast_using_asr_val_reference_accuracy=(
            forecast_skip_accuracy(
                clean_validation, count, mean_turns, test_agree_acc=val_asr_agreements["ref_acc"] / 100
            )
            if val_asr_agreements is not None
            else None
        ),
        forecast_using_asr_reference_accuracy=forecast_skip_accuracy(
            clean_validation, count, mean_turns, test_agree_acc=agreements["ref_acc"] / 100
        ),
        forecast_using_clean_validation_only=forecast_skip_accuracy(clean_validation, count, mean_turns),
        observed_delta_acc=100 * (agreements["harms"] - agreements["repairs"]) / mean_turns,
        skip_minus_ecra_wf1=paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs, fused_runs, cluster_key="vid", n_draws=args.bootstrap_draws, seed=config["seeds"][0],
        ),
    )
    output = Path(args.output) if args.output else destination / "asr_replay.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote ASR replay to {output}")


def command_eval_external(args, config):
    directory = run_directory(args)
    runs = sorted(path for path in directory.iterdir() if (path / "test_predictions.jsonl").exists())
    if not runs:
        raise FileNotFoundError(f"no test_predictions.jsonl found under {directory}")
    test_runs = [read_jsonl(path / "test_predictions.jsonl") for path in runs]
    val_paths = [path / "val_predictions.jsonl" for path in runs]
    val_runs = [read_jsonl(vp) for vp in val_paths] if all(vp.exists() for vp in val_paths) else None
    default_cluster = config.get("cluster_key", "series" if config["dataset"] == "M3ED" else "vid")
    cluster_key = args.cluster_key or default_cluster
    report = evaluate_external_predictions(
        test_runs,
        val_runs=val_runs,
        cluster_key=cluster_key,
        n_draws=args.bootstrap_draws,
        seed=config["seeds"][0],
        filter_score_key=getattr(args, "filter_score_key", None),
        filter_coverage=getattr(args, "filter_coverage", 0.40),
    )
    report["dataset"] = config["dataset"]
    out_path = Path(args.output) if getattr(args, "output", None) else directory / "external_consensus_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"external eval ({report['n_seeds']} seeds): default W-F1 {report['default_wf1']:.2f}, "
        f"skip W-F1 {report['skip_wf1']:.2f}, delta {report['delta_wf1']:+.2f}, "
        f"CB share {report['consensus_breaking_share_pct']:.1f}%"
    )


def parse_override(text):
    key, value = text.split("=", 1)
    return key, json.loads(value)


COMMANDS = {
    "splits": command_splits,
    "prompts": command_prompts,
    "generate": command_generate,
    "elicit-mkfm-labels": command_elicit_mkfm_labels,
    "self-consistency": command_self_consistency,
    "calibrate": command_calibrate,
    "recompute-support": command_recompute_support,
    "corrupt": command_corrupt,
    "train": command_train,
    "tune-aux": command_tune_aux,
    "oof": command_oof,
    "evaluate": command_evaluate,
    "causal-audit": command_causal_audit,
    "summarize": command_summarize,
    "select-thresholds": command_select_thresholds,
    "replay": command_replay,
    "filter-replay": command_filter_replay,
    "replay-reliability-routes": command_replay_reliability_routes,
    "replay-proposal-sources": command_replay_proposal_sources,
    "replay-step-table": command_replay_step_table,
    "sample-annotation-sets": command_sample_annotation_sets,
    "replay-annotation-sets": command_replay_annotation_sets,
    "benchmark-cost": command_benchmark_cost,
    "permute-fields": command_permute_fields,
    "sweep": command_sweep,
    "summarize-degradation": command_summarize_degradation,
    "compare-llms": command_compare_llms,
    "compare-break-even": command_compare_break_even,
    "compare-filter-gaps": command_compare_filter_gaps,
    "summarize-safeguards": command_summarize_safeguards,
    "compare-baselines": command_compare_baselines,
    "summarize-heldout": command_summarize_heldout,
    "asr-replay": command_asr_replay,
    "eval-external": command_eval_external,
}


def main():
    parser = argparse.ArgumentParser(prog="python -m ecra")
    parser.add_argument("command", choices=list(COMMANDS))
    parser.add_argument("--config", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--generator")
    parser.add_argument("--mkfm-input", help="JSONL with MKFM predictions, dialogue context, utterance, and ACS text")
    parser.add_argument(
        "--append-label-to-acs",
        action="store_true",
        help="append \"The speaker's emotion is <label>.\" to acs_text (Appendix E 'Label in the text')",
    )
    parser.add_argument("--cache-file")
    parser.add_argument("--self-consistency-file")
    parser.add_argument("--output")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--validation-only", action="store_true", help="train and export validation predictions only")
    parser.add_argument("--validation-selection", action="append", default=[],
                        help="apply a selected_thresholds.json or selected_aux_weights.json from validation")
    parser.add_argument("--skip-agreements", action="store_true", help="apply ECRA+Dis. at checkpoint evaluation")
    parser.add_argument("--name")
    parser.add_argument("--checkpoint")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--cluster-key")
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--sc-samples", type=int, default=SELF_CONSISTENCY_SAMPLES)
    parser.add_argument("--sc-temperature", type=float, default=SELF_CONSISTENCY_TEMPERATURE)
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=2026,
        help="generation seed for sample-annotation-sets and self-consistency",
    )
    parser.add_argument("--max-dialogues", type=int)
    parser.add_argument(
        "--prompt-variant", default="original", choices=["original", "no_av", "reordered"]
    )
    parser.add_argument(
        "--bank-half", default=None, choices=["all", "first", "second"]
    )
    parser.add_argument("--permutations", type=int, default=10)
    parser.add_argument("--step-permutations", type=int, default=100)
    parser.add_argument(
        "--corruption-mode",
        default="evidence_label_only",
        choices=["label_only", "consistent", "evidence_aligned", "evidence_label_only"],
    )
    parser.add_argument("--corruption-rate", type=float, default=0.3)
    parser.add_argument("--corruption-seed", type=int, default=2026)
    parser.add_argument(
        "--noise-scales", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5, 2.0]
    )
    parser.add_argument(
        "--corruption-rates", type=float, nargs="+", default=[0.0, 0.10, 0.20, 0.35, 0.50]
    )
    parser.add_argument(
        "--perturbation-seeds", type=int, nargs="+", default=list(range(2026, 2036))
    )
    parser.add_argument(
        "--corruption-target",
        default="non_gold",
        choices=["non_gold", "non_cached"],
    )
    parser.add_argument(
        "--recompute-mode",
        default="logit",
        choices=["logit", "checkpoint"],
        help="use fixed clean proposals and steps by default; checkpoint reruns the fusion layer",
    )
    parser.add_argument("--filter-score-key")
    parser.add_argument("--llm-run", action="append", help="NAME=RUN_DIRECTORY for compare-llms")
    parser.add_argument("--corpus-run", action="append", help="NAME=RUN_DIRECTORY for cross-corpus comparisons")
    parser.add_argument("--include-degradation-controls", action="store_true",
                        help="include the four Table 11 control sweeps in summarize-degradation")
    parser.add_argument("--asr-report", action="append", help="CORPUS=PATH to an asr-replay report for Table 10")
    parser.add_argument("--mkfm-report", action="append", help="CORPUS=PATH to an eval-external report for Table 10")
    parser.add_argument("--baseline-run", action="append", help="NAME=RUN_DIRECTORY for compare-baselines")
    parser.add_argument("--asr-features", help="Whisper transcripts and their text features for asr-replay")
    parser.add_argument("--baseline-llm", default="Qwen2.5-1.5B")
    parser.add_argument("--filter-coverage", type=float, default=0.40)
    parser.add_argument(
        "--set", dest="overrides", action="append", type=parse_override, default=[]
    )
    args = parser.parse_args()
    if args.validation_only and args.command != "train":
        parser.error("--validation-only requires train")
    if args.validation_selection and args.command not in ("train", "tune-aux", "oof"):
        parser.error("--validation-selection requires train, tune-aux, or oof")
    COMMANDS[args.command](args, load_config(args.config, dict(args.overrides)))
