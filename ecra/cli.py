import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold

from .cache import calibrate_records, corrupt_cache_records, load_cache, read_jsonl, write_jsonl
from .consensus import (
    accept_reject_harm_breakdown,
    better_llm_bounds,
    breaking_condition_diagnostics,
    cluster_bootstrap_wf1_diff,
    conditional_calibration_audit,
    consensus_breaking_breakdown,
    evaluate_external_predictions,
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
from .data import load_config, load_features, make_splits
from .engine import evaluate, fit, select_admission_thresholds
from .generation import generate_annotations
from .model import ECRA
from .retrieval import DualCueRetrieval, make_messages

EXAMPLE_FIELDS = ("vid", "turn_id", "label", "score", "text_score", "multimodal_score")
LOCAL_PATHS = ("features", "partitions", "generator")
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
    return json.loads((Path(work) / "splits.json").read_text(encoding="utf-8"))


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


def command_prompts(args, config):
    features = load_features(config["features"])
    splits = read_splits(args.work)
    pairs = config["confusable_pairs"]
    prompt_variant = getattr(args, "prompt_variant", "original")
    retrieval = DualCueRetrieval(features, splits["train"], config)
    out_path = Path(args.work) / "prompts.jsonl"
    with open(out_path, "w", encoding="utf-8") as handle:
        for split, vids in splits.items():
            for vid in vids:
                for turn in range(len(features["labels"][vid])):
                    query, stats, examples = retrieval.retrieve(vid, turn)
                    record = dict(
                        vid=vid,
                        turn_id=turn,
                        split=split,
                        messages=make_messages(
                            query,
                            stats,
                            examples,
                            config["dataset"],
                            pairs,
                            prompt_variant=prompt_variant,
                        ),
                        examples=[{key: e[key] for key in EXAMPLE_FIELDS} for e in examples],
                    )
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def command_generate(args, config):
    generate_annotations(config, args.work, args.device, args.generator)


def command_calibrate(args, config):
    features = load_features(config["features"])
    work = Path(args.work)
    records, report = calibrate_records(
        read_jsonl(work / "raw_cache.jsonl"), features, read_splits(work), config
    )
    write_jsonl(work / "cache.jsonl", records)
    (work / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("temperatures: " + ", ".join(f"{t:.4f}" for t in report["temperatures"]))


def command_corrupt(args, config):
    features = load_features(config["features"])
    work = Path(args.work)
    records = read_jsonl(work / "cache.jsonl")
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
    out_path = work / out_name
    write_jsonl(out_path, corrupted)
    print(f"wrote corrupted cache to {out_path}")


def command_train(args, config):
    features = load_features(config["features"])
    splits = read_splits(args.work)
    cache_path = Path(args.work) / (getattr(args, "cache_file", None) or "cache.jsonl")
    cache = None if args.base_only else load_cache(cache_path, features, config)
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
    command_summarize(args, config)


def command_oof(args, config):
    features = load_features(config["features"])
    splits = read_splits(args.work)
    cache_path = Path(args.work) / (getattr(args, "cache_file", None) or "cache.jsonl")
    cache = load_cache(cache_path, features, config)
    train_vids = np.asarray(splits["train"])
    for seed in args.seeds or config["seeds"]:
        destination = run_directory(args) / str(seed)
        destination.mkdir(parents=True, exist_ok=True)
        oof_rows = []
        kf = KFold(5, shuffle=True, random_state=config["fold_seed"])
        for fold, (fit_idx, hold_idx) in enumerate(kf.split(train_vids)):
            fit_v = train_vids[fit_idx].tolist()
            hold_v = train_vids[hold_idx].tolist()
            model, _ = fit(
                features,
                fit_v,
                splits["val"],
                config,
                cache,
                config["confusable_pairs"],
                seed,
                args.device,
                log_prefix=f"seed {seed} oof fold {fold} ",
            )
            _, rows = evaluate(
                model, features, hold_v, config, cache, args.device, name=f"oof_{fold}"
            )
            oof_rows.extend(rows)
            del model
            torch.cuda.empty_cache()
        out_path = destination / "oof_predictions.jsonl"
        write_jsonl(out_path, oof_rows)
        print(f"seed {seed}: wrote {len(oof_rows)} OOF predictions to {out_path}")


def command_evaluate(args, config):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = dict(state["config"], **{key: config[key] for key in LOCAL_PATHS})
    features = load_features(config["features"])
    splits = read_splits(args.work)
    model = ECRA(config, base_only=state["base_only"]).to(args.device)
    model.load_state_dict(state["state"])
    cache_path = Path(args.work) / (getattr(args, "cache_file", None) or "cache.jsonl")
    cache = None if state["base_only"] else load_cache(cache_path, features, config)
    metrics, _ = evaluate(
        model,
        features,
        splits[args.split],
        config,
        cache,
        args.device,
        Path(args.checkpoint).parent,
        name=args.split,
    )
    print(
        f"{args.split}: ACC {metrics['accuracy']:.2f}, W-F1 {metrics['weighted_f1']:.2f}, "
        f"M-F1 {metrics['macro_f1']:.2f}"
    )


def command_select_thresholds(args, config):
    directory = run_directory(args)
    runs = sorted(path for path in directory.iterdir() if (path / "val_predictions.jsonl").exists())
    if not runs:
        raise FileNotFoundError(f"no val_predictions.jsonl found under {directory}")
    val_rows = [row for path in runs for row in read_jsonl(path / "val_predictions.jsonl")]
    best = select_admission_thresholds(val_rows)
    out_path = directory / "selected_thresholds.json"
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
    fallback_oof = directory / str(config["seeds"][0]) / "oof_predictions.jsonl"

    reports = []
    for path in runs:
        test_rows = read_jsonl(path / "test_predictions.jsonl")
        val_path = path / "val_predictions.jsonl"
        val_rows = read_jsonl(val_path) if val_path.exists() else None
        oof_path = path / "oof_predictions.jsonl"
        train_path = path / "train_predictions.jsonl"
        if oof_path.exists():
            gate_train_rows = read_jsonl(oof_path)
        elif fallback_oof.exists():
            gate_train_rows = read_jsonl(fallback_oof)
        elif train_path.exists():
            gate_train_rows = read_jsonl(train_path)
        else:
            gate_train_rows = None
        seed = int(path.name) if path.name.isdigit() else 42

        val_cutpoints = None
        if val_rows is not None:
            v_margins = [float(r.get("reference_margin", 0.0)) for r in val_rows if r.get("admitted", False)]
            if len(v_margins) >= 4:
                val_cutpoints = np.quantile(v_margins, [0.25, 0.50, 0.75]).tolist()

        cb = consensus_breaking_breakdown(test_rows)
        pol = replay_policies(test_rows, val_rows=val_rows)
        effective_cluster = cluster_key if cluster_key in test_rows[0] else "vid"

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
            margin_quartiles=margin_quartile_analysis(test_rows, cutpoints=val_cutpoints),
            policies=pol,
        )
        if val_rows is not None:
            val_ag = consensus_breaking_breakdown(val_rows)["agree"]
            entry["validation_agreements"] = val_ag
            entry["validation_forecast"] = forecast_skip_accuracy(
                val_ag, cb["agree"]["count"], len(test_rows)
            )
            n_inf = val_ag["repairs"] + val_ag["harms"]
            theta = (
                cb["agree"]["harms"] / max(cb["agree"]["repairs"] + cb["agree"]["harms"], 1)
                if (cb["agree"]["repairs"] + cb["agree"]["harms"]) > 0
                else 0.5
            )
            entry["validation_check_error"] = validation_check_error_bound(n_inf, theta)
            entry["matched_rate_adoption"] = matched_rate_disagreement_adoption(val_rows, test_rows)
        if gate_train_rows is not None:
            entry["learned_gates"] = {
                lvl: fit_and_eval_learned_gate(
                    gate_train_rows, test_rows, val_rows=val_rows, level=lvl, seed=seed
                )
                for lvl in ("a", "b", "b+", "c", "full")
            }
            ref_wf1 = pol["reference_only"]["weighted_f1"]
            skip_wf1 = pol["skip_agreements"]["weighted_f1"]
            entry["two_label_routers"] = {
                f"{mtype}_{fset}": fit_and_eval_two_label_router(
                    gate_train_rows,
                    test_rows,
                    val_rows=val_rows,
                    model_type=mtype,
                    feature_set=fset,
                    seed=seed,
                    reference_wf1=ref_wf1,
                    skip_wf1=skip_wf1,
                )
                for mtype in ("linear", "mlp")
                for fset in ("3scalar", "full")
            }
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
                gate_train_rows, test_rows, seed=seed
            )

        skip_rows = [
            dict(
                r,
                prediction=(
                    r["prediction"]
                    if (r.get("admitted") and r.get("reference_prediction") != r.get("llm_label"))
                    else r["reference_prediction"]
                ),
            )
            for r in test_rows
        ]
        default_preds = [r["prediction"] for r in test_rows]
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
    print(f"wrote replay summary for {len(reports)} seed(s) to {out_path}")


def command_sweep(args, config):
    directory = run_directory(args)
    runs = sorted(path for path in directory.iterdir() if (path / "test_predictions.jsonl").exists())
    if not runs:
        raise FileNotFoundError(f"no test_predictions.jsonl found under {directory}")
    reports = []
    for path in runs:
        test_rows = read_jsonl(path / "test_predictions.jsonl")
        val_path = path / "val_predictions.jsonl"
        if not val_path.exists():
            raise FileNotFoundError(f"val_predictions.jsonl required for sweep in {path}")
        val_rows = read_jsonl(val_path)
        val_ag = consensus_breaking_breakdown(val_rows)["agree"]
        seed = int(path.name) if path.name.isdigit() else 42
        reports.append(
            dict(
                seed=seed,
                sweep=recognizer_degradation_sweep(
                    test_rows,
                    val_ag,
                    noise_scales=tuple(args.noise_scales),
                    seed=seed,
                    val_rows=val_rows,
                ),
            )
        )
    out_path = directory / "crossover_sweep.json"
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"wrote crossover sweep for {len(reports)} seed(s) to {out_path}")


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
    )
    out_path = directory / "external_consensus_summary.json"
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
    "calibrate": command_calibrate,
    "corrupt": command_corrupt,
    "train": command_train,
    "oof": command_oof,
    "evaluate": command_evaluate,
    "summarize": command_summarize,
    "select-thresholds": command_select_thresholds,
    "replay": command_replay,
    "sweep": command_sweep,
    "eval-external": command_eval_external,
}


def main():
    parser = argparse.ArgumentParser(prog="python -m ecra")
    parser.add_argument("command", choices=list(COMMANDS))
    parser.add_argument("--config", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--generator")
    parser.add_argument("--cache-file")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--name")
    parser.add_argument("--checkpoint")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--cluster-key")
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument(
        "--prompt-variant", default="original", choices=["original", "no_av", "reordered"]
    )
    parser.add_argument(
        "--corruption-mode",
        default="evidence_aligned",
        choices=["label_only", "consistent", "evidence_aligned"],
    )
    parser.add_argument("--corruption-rate", type=float, default=0.3)
    parser.add_argument("--corruption-seed", type=int, default=2026)
    parser.add_argument(
        "--noise-scales", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5, 2.0]
    )
    parser.add_argument(
        "--set", dest="overrides", action="append", type=parse_override, default=[]
    )
    args = parser.parse_args()
    COMMANDS[args.command](args, load_config(args.config, dict(args.overrides)))
