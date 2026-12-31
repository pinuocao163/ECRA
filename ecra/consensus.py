from collections import Counter
import math

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import KFold

from .model import consensus_preserving_step


def _wf1(labels, preds):
    if len(labels) == 0:
        return 0.0
    return float(100.0 * f1_score(labels, preds, average="weighted", zero_division=0))


def _mf1(labels, preds):
    if len(labels) == 0:
        return 0.0
    return float(100.0 * f1_score(labels, preds, average="macro", zero_division=0))


def _ece_10bin(probs, correct, bins=10):
    probs = np.asarray(probs, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if probs.size == 0:
        return 0.0
    indices = np.minimum((np.clip(probs, 0.0, 1.0) * bins).astype(int), bins - 1)
    err = 0.0
    for b in range(bins):
        sel = indices == b
        if sel.any():
            err += sel.mean() * abs(probs[sel].mean() - correct[sel].mean())
    return float(100.0 * err)


def _standardize(x_train, *xs):
    mean = x_train.mean(axis=0, keepdims=True)
    std = np.maximum(x_train.std(axis=0, keepdims=True), 1e-6)
    return tuple((arr - mean) / std for arr in (x_train,) + xs)


def _safe_logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p) - np.log1p(-p)


def pooled_calibration_by_group(runs):
    """Table 20 evaluates calibrated confidence on valid annotations by fusion group."""
    groups = {name: [] for name in (
        "admitted_all", "admitted_agree", "admitted_disagree",
        "blocked_all", "blocked_agree", "blocked_disagree",
    )}
    for rows in runs:
        for row in rows:
            llm_label = row.get("llm_label")
            if not row.get("valid", True) or llm_label is None or llm_label < 0 or row.get("gamma") is None:
                continue
            admission = "admitted" if row.get("admitted", False) else "blocked"
            agreement = "agree" if row["reference_prediction"] == llm_label else "disagree"
            record = (float(row["gamma"]), llm_label == row["label"])
            groups[f"{admission}_all"].append(record)
            groups[f"{admission}_{agreement}"].append(record)
    report = {}
    for group, records in groups.items():
        entry = dict(count=len(records), count_per_run=len(records) / max(len(runs), 1),
                     accuracy_pct=None, mean_gamma=None, ece_pct=None, brier=None)
        if records:
            gamma, correct = np.asarray(records).T
            entry.update(accuracy_pct=100 * float(correct.mean()), mean_gamma=float(gamma.mean()),
                         ece_pct=_ece_10bin(gamma, correct), brier=float(np.mean((gamma - correct) ** 2)))
        report[group] = entry
    return report


def validate_cluster_ids(runs, cluster_key):
    """Keep each dialogue in the same resampling cluster across all seeds."""
    clusters_by_dialogue = {}
    for rows in runs:
        for row in rows:
            cluster = row.get(cluster_key)
            if cluster is None or str(cluster).strip() == "":
                raise ValueError(f"Missing {cluster_key} for dialogue {row['vid']}")
            vid = str(row["vid"])
            if str(cluster) != clusters_by_dialogue.setdefault(vid, str(cluster)):
                raise ValueError(f"Conflicting {cluster_key} for dialogue {vid}")


def break_even_stats(labels, base_preds, final_preds, mask=None):
    y = np.asarray(labels, dtype=np.int64)
    b = np.asarray(base_preds, dtype=np.int64)
    f = np.asarray(final_preds, dtype=np.int64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        y, b, f = y[m], b[m], f[m]

    n = int(len(y))
    if n == 0:
        return dict(
            count=0,
            repairs=0,
            harms=0,
            ref_acc=0.0,
            repair_rate=0.0,
            harm_rate=0.0,
            ceiling=None,
            net_per_100=0.0,
        )

    b_ok = b == y
    f_ok = f == y
    repairs = int(np.sum(~b_ok & f_ok))
    harms = int(np.sum(b_ok & ~f_ok))
    n_err = int(np.sum(~b_ok))
    n_ok = int(np.sum(b_ok))

    p = float(n_ok / n)
    r = float(repairs / n_err) if n_err > 0 else 0.0
    q = float(harms / n_ok) if n_ok > 0 else 0.0
    p_star = float(r / (r + q)) if (r + q) > 0 else None
    net_100 = float(100.0 * (repairs - harms) / n)

    return dict(
        count=n,
        repairs=repairs,
        harms=harms,
        ref_acc=100.0 * p,
        repair_rate=100.0 * r,
        harm_rate=100.0 * q,
        ceiling=(100.0 * p_star) if p_star is not None else None,
        net_per_100=net_100,
    )


def pooled_break_even_stats(runs, group="agree", admitted_only=True):
    """Pool counts across matched seeds before computing p, r, q, and break-even p*.

    Canonical multi-seed definition used across Tables 2, 4, and 9 and validation_breakeven_ci:
    r = sum(B_s) / sum(N_err_s), q = sum(H_s) / sum(N_ok_s), p* = r / (r + q).
    """
    n_seeds = 0
    tot_n, tot_ok, tot_err, tot_b, tot_h = 0, 0, 0, 0, 0
    seeds_h_gt_b = 0

    for rows in runs:
        if not rows:
            continue
        n_seeds += 1
        y = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
        b = np.asarray([int(r["reference_prediction"]) for r in rows], dtype=np.int64)
        f = np.asarray([int(r["prediction"]) for r in rows], dtype=np.int64)
        l = np.asarray([int(r.get("llm_label", -1)) for r in rows], dtype=np.int64)
        if admitted_only:
            base_mask = np.asarray([bool(r.get("admitted", False)) for r in rows], dtype=bool)
        else:
            base_mask = np.asarray([bool(r.get("valid", True)) for r in rows], dtype=bool)

        if group == "agree":
            m = base_mask & (b == l)
        elif group == "disagree":
            m = base_mask & (b != l)
        elif group == "all":
            m = base_mask
        else:
            raise ValueError(f"Unknown group: {group}")

        ym, bm, fm = y[m], b[m], f[m]
        b_ok = bm == ym
        f_ok = fm == ym
        rep = int(np.sum(~b_ok & f_ok))
        harm = int(np.sum(b_ok & ~f_ok))
        if harm > rep:
            seeds_h_gt_b += 1
        tot_n += int(len(ym))
        tot_ok += int(np.sum(b_ok))
        tot_err += int(np.sum(~b_ok))
        tot_b += rep
        tot_h += harm

    denom_s = max(n_seeds, 1)
    p = float(tot_ok / tot_n) if tot_n > 0 else 0.0
    r = float(tot_b / tot_err) if tot_err > 0 else 0.0
    q = float(tot_h / tot_ok) if tot_ok > 0 else 0.0
    p_star = float(r / (r + q)) if (r + q) > 0 else None
    net_100 = float(100.0 * (tot_b - tot_h) / tot_n) if tot_n > 0 else 0.0

    return dict(
        n_seeds=n_seeds,
        group=group,
        count=float(tot_n / denom_s),
        repairs=float(tot_b / denom_s),
        harms=float(tot_h / denom_s),
        ref_ok=float(tot_ok / denom_s),
        ref_err=float(tot_err / denom_s),
        total_count=int(tot_n),
        total_repairs=int(tot_b),
        total_harms=int(tot_h),
        total_ref_ok=int(tot_ok),
        total_ref_err=int(tot_err),
        seeds_harm_gt_repair=f"{seeds_h_gt_b}/{n_seeds}",
        ref_acc=100.0 * p,
        repair_rate=100.0 * r,
        harm_rate=100.0 * q,
        ceiling=(100.0 * p_star) if p_star is not None else None,
        net_per_100=net_100,
    )


def pooled_odds_and_lambda(runs, admitted_only=True):
    """Pooled multi-seed Table 2 and Table 9 counts, odds, Lambda, and break-even ratios."""
    st_all = pooled_break_even_stats(runs, group="all", admitted_only=admitted_only)
    st_ag = pooled_break_even_stats(runs, group="agree", admitted_only=admitted_only)
    st_dis = pooled_break_even_stats(runs, group="disagree", admitted_only=admitted_only)

    tot_err_llm_ok = 0
    for rows in runs:
        for r in rows:
            use = bool(r.get("admitted", False)) if admitted_only else bool(r.get("valid", True))
            if not use:
                continue
            y = int(r["label"])
            b = int(r["reference_prediction"])
            l = int(r.get("llm_label", -1))
            if b != y and l == y:
                tot_err_llm_ok += 1

    n_ok_all = st_all["total_ref_ok"]
    n_err_all = st_all["total_ref_err"]
    n_ok_ag = st_ag["total_ref_ok"]
    n_err_ag = st_ag["total_ref_err"]
    n_ok_dis = st_dis["total_ref_ok"]
    n_err_dis = st_dis["total_ref_err"]

    a = float(n_ok_ag / n_ok_all) if n_ok_all > 0 else 0.0
    s = float(n_err_ag / n_err_all) if n_err_all > 0 else 0.0
    a_prime = float(tot_err_llm_ok / n_err_all) if n_err_all > 0 else 0.0
    lam = float(a / s) if s > 0 else math.inf
    lam_lb = float(a / (1.0 - a_prime)) if a_prime < 1.0 else math.inf
    odds_all = float(n_ok_all / n_err_all) if n_err_all > 0 else math.inf
    odds_ag = float(n_ok_ag / n_err_ag) if n_err_ag > 0 else math.inf
    odds_dis = float(n_ok_dis / n_err_dis) if n_err_dis > 0 else math.inf

    def _rq(st):
        return float(st["repair_rate"] / st["harm_rate"]) if st["harm_rate"] > 0 else math.inf

    tot_h = st_ag["total_harms"] + st_dis["total_harms"]
    tot_b = st_ag["total_repairs"] + st_dis["total_repairs"]
    return dict(
        n_seeds=st_all["n_seeds"],
        all=st_all,
        agree=st_ag,
        disagree=st_dis,
        agree_ref_ok_per_run=st_ag["ref_ok"],
        agree_ref_err_per_run=st_ag["ref_err"],
        disagree_ref_ok_per_run=st_dis["ref_ok"],
        disagree_ref_err_per_run=st_dis["ref_err"],
        a=a,
        s=s,
        a_prime=a_prime,
        lambda_ratio=lam,
        lambda_lower_bound=lam_lb,
        odds_all=odds_all,
        odds_agree=odds_ag,
        odds_agree_lower_bound=(
            float(odds_all * lam_lb)
            if math.isfinite(odds_all) and math.isfinite(lam_lb)
            else math.inf
        ),
        odds_disagree=odds_dis,
        breakeven_odds_all=_rq(st_all),
        breakeven_odds_agree=_rq(st_ag),
        breakeven_odds_disagree=_rq(st_dis),
        consensus_breaking_share_pct=float(100.0 * st_ag["total_harms"] / tot_h) if tot_h > 0 else 0.0,
        repairs_kept_pct=float(100.0 * st_dis["total_repairs"] / tot_b) if tot_b > 0 else 0.0,
    )


def consensus_breaking_breakdown(rows):
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    base = np.asarray([r["reference_prediction"] for r in rows], dtype=np.int64)
    final = np.asarray([r["prediction"] for r in rows], dtype=np.int64)
    admitted = np.asarray([bool(r.get("admitted", False)) for r in rows], dtype=bool)
    llm = np.asarray([int(r.get("llm_label", -1)) for r in rows], dtype=np.int64)

    agree = admitted & (base == llm)
    disagree = admitted & (base != llm)

    agree_stats = break_even_stats(labels, base, final, agree)
    disagree_stats = break_even_stats(labels, base, final, disagree)
    total_harms = agree_stats["harms"] + disagree_stats["harms"]
    total_repairs = agree_stats["repairs"] + disagree_stats["repairs"]
    cb_share = float(100.0 * agree_stats["harms"] / total_harms) if total_harms > 0 else 0.0
    repair_kept = (
        float(100.0 * disagree_stats["repairs"] / total_repairs) if total_repairs > 0 else 0.0
    )

    gammas = np.asarray([float(r.get("gamma", 0.0)) for r in rows], dtype=np.float64)
    llm_ok = llm == labels

    def _cal(mask):
        if not mask.any():
            return dict(mean_gamma=0.0, llm_acc=0.0, gap=0.0, ece=0.0)
        mg = float(100.0 * gammas[mask].mean())
        acc = float(100.0 * llm_ok[mask].mean())
        return dict(
            mean_gamma=mg,
            llm_acc=acc,
            gap=mg - acc,
            ece=_ece_10bin(gammas[mask], llm_ok[mask]),
        )

    return dict(
        agree=agree_stats,
        disagree=disagree_stats,
        consensus_breaking_share=cb_share,
        repairs_kept_pct=repair_kept,
        calibration_agree=_cal(agree),
        calibration_disagree=_cal(disagree),
    )


def label_conflict_oracle(agree_repairs, agree_harms, disagree_harms):
    """Compare the gain from skipping agreements with preventing all disagreement harms."""
    skip_net = agree_harms - agree_repairs
    return dict(
        skip_net=skip_net,
        oracle_net=disagree_harms,
        skip_to_oracle_ratio=skip_net / disagree_harms if disagree_harms else None,
    )


def fusion_output_outcomes(runs):
    """Count repairs and harms by output label and agreement on admitted changes."""
    if not runs:
        raise ValueError("runs must be non-empty")
    groups = {
        output: {group: dict(repairs=0, harms=0) for group in ("agree", "disagree")}
        for output in ("llm_label", "neither_label")
    }
    for rows in runs:
        for row in rows:
            gold, base, final = row["label"], row["reference_prediction"], row["prediction"]
            if not row.get("admitted", False) or base == final:
                continue
            llm = row["llm_label"]
            group = "agree" if base == llm else "disagree"
            output = "llm_label" if final == llm else "neither_label"
            groups[output][group]["repairs"] += int(final == gold)
            groups[output][group]["harms"] += int(base == gold)

    def per_run(counts):
        repairs = counts["repairs"] / len(runs)
        harms = counts["harms"] / len(runs)
        return dict(repairs=repairs, harms=harms, net=repairs - harms)

    results = {}
    for output, counts in groups.items():
        total = {name: counts["agree"][name] + counts["disagree"][name] for name in ("repairs", "harms")}
        results[output] = dict(
            agree=per_run(counts["agree"]), disagree=per_run(counts["disagree"]), all=per_run(total)
        )
    neither_all_net = results["neither_label"]["all"]["net"]
    neither_agree_net = results["neither_label"]["agree"]["net"]
    results["agree_share_of_neither_label_net_loss_pct"] = (
        float(100.0 * (-neither_agree_net) / (-neither_all_net))
        if neither_all_net < 0.0
        else None
    )
    return results


def agreement_skipping_by_emotion(
    runs, labels, confusable_pairs, cluster_key=None, draws=10000, alpha=0.05, seed=42
):
    """Table 17 attributes reverted repairs, harms, and paired class F1 CIs to gold emotion."""
    if not runs or not any(runs):
        raise ValueError("runs must be non-empty")
    indices = np.arange(len(labels))
    n_classes = len(labels)
    partners = np.full(n_classes, -1, dtype=int)
    test_label_counts = np.zeros(n_classes, dtype=np.int64)
    for a, b in confusable_pairs:
        partners[a], partners[b] = b, a
    counts = np.zeros((3, n_classes))
    f1_changes = []
    can_bootstrap = cluster_key is not None and draws > 0
    if can_bootstrap:
        validate_cluster_ids(runs, cluster_key)
        uniq = sorted({str(r[cluster_key]) for rows in runs for r in rows})
        n_c = len(uniq)
        pos = {c: i for i, c in enumerate(uniq)}
        seed_tabs = []
    for rows in runs:
        gold = np.asarray([row["label"] for row in rows], dtype=int)
        test_label_counts += np.bincount(gold, minlength=n_classes)
        base = np.asarray([row["reference_prediction"] for row in rows])
        fused = np.asarray([row["prediction"] for row in rows])
        agreement = np.asarray([
            bool(row.get("admitted", False)) and row["reference_prediction"] == row.get("llm_label")
            for row in rows
        ])
        repairs = agreement & (base != gold) & (fused == gold)
        harms = agreement & (base == gold) & (fused != gold)
        partner_harms = harms & (fused == partners[gold])
        for counter, mask in zip(counts, (repairs, harms, partner_harms)):
            counter += np.bincount(gold[mask], minlength=n_classes)
        skipped = np.where(agreement, base, fused)
        f1_changes.append(100 * (
            f1_score(gold, skipped, labels=indices, average=None, zero_division=0)
            - f1_score(gold, fused, labels=indices, average=None, zero_division=0)
        ))
        if can_bootstrap:
            c_idx = np.asarray([pos[str(r[cluster_key])] for r in rows], dtype=np.int64)

            def _cls_tab(preds):
                tp = np.zeros((n_c, n_classes), dtype=np.float64)
                fp = np.zeros((n_c, n_classes), dtype=np.float64)
                fn = np.zeros((n_c, n_classes), dtype=np.float64)
                for k in range(n_classes):
                    yk, pk = (gold == k), (preds == k)
                    np.add.at(tp[:, k], c_idx, (yk & pk).astype(np.float64))
                    np.add.at(fp[:, k], c_idx, (~yk & pk).astype(np.float64))
                    np.add.at(fn[:, k], c_idx, (yk & ~pk).astype(np.float64))
                return tp, fp, fn

            seed_tabs.append((_cls_tab(skipped), _cls_tab(fused)))

    delta_f1_cis = None
    if can_bootstrap and seed_tabs:
        weights = np.random.default_rng(seed).multinomial(
            n_c, np.full(n_c, 1.0 / n_c), size=draws
        ).astype(np.float64)
        diffs = np.zeros((draws, n_classes), dtype=np.float64)
        for sa, sb in seed_tabs:
            tp_a, fp_a, fn_a = (weights @ x for x in sa)
            tp_b, fp_b, fn_b = (weights @ x for x in sb)
            den_a = 2.0 * tp_a + fp_a + fn_a
            den_b = 2.0 * tp_b + fp_b + fn_b
            f1_a = np.where(den_a > 0, 100.0 * 2.0 * tp_a / np.maximum(den_a, 1e-12), 0.0)
            f1_b = np.where(den_b > 0, 100.0 * 2.0 * tp_b / np.maximum(den_b, 1e-12), 0.0)
            diffs += f1_a - f1_b
        diffs /= len(seed_tabs)
        lo = np.percentile(diffs, 100.0 * alpha / 2.0, axis=0)
        hi = np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0), axis=0)
        delta_f1_cis = [(float(lo[i]), float(hi[i])) for i in range(n_classes)]

    repairs, harms, partner_harms = counts / len(runs)
    delta_f1 = np.mean(f1_changes, axis=0)
    has_partner = partners >= 0
    eligible = has_partner & (harms > 0)
    other_label_counts = test_label_counts.sum() - test_label_counts[eligible]
    expected_from_class_priors = None
    if (other_label_counts > 0).all():
        expected_from_class_priors = float(
            harms[eligible] @ (test_label_counts[partners[eligible]] / other_label_counts)
        )
    expected_uniform = float(harms[has_partner].sum() / (n_classes - 1)) if has_partner.any() else 0.0

    def partner_rates(total):
        return dict(
            observed_pct=100 * float(partner_harms.sum()) / total if total else None,
            uniform_chance_pct=100 * expected_uniform / total if total else None,
            class_prior_chance_pct=(
                100 * expected_from_class_priors / total if total and expected_from_class_priors is not None else None
            ),
        )

    emotions = {}
    for i, label in enumerate(labels):
        entry = dict(
            repairs_given_up_per_run=float(repairs[i]),
            harms_avoided_per_run=float(harms[i]),
            confusable_partner=labels[partners[i]] if partners[i] >= 0 else None,
            harms_to_partner_per_run=float(partner_harms[i]) if partners[i] >= 0 else None,
            delta_f1_pp=float(delta_f1[i]),
        )
        if delta_f1_cis is not None:
            ci_lo, ci_hi = delta_f1_cis[i]
            entry["delta_f1_ci95"] = [ci_lo, ci_hi]
            entry["ci_excludes_zero"] = bool(ci_lo > 0.0 or ci_hi < 0.0)
        emotions[label] = entry

    all_emotions = dict(
        repairs_given_up_per_run=float(repairs.sum()),
        harms_avoided_per_run=float(harms.sum()),
        harms_to_partner_per_run=float(partner_harms.sum()),
        n_emotions=int(n_classes),
        n_emotions_improved=int(sum(1 for e in emotions.values() if e["delta_f1_pp"] > 0.0)),
        n_emotions_declined=int(sum(1 for e in emotions.values() if e["delta_f1_pp"] < 0.0)),
    )
    if delta_f1_cis is not None:
        all_emotions["n_emotions_significant"] = int(
            sum(1 for e in emotions.values() if e.get("ci_excludes_zero"))
        )
        all_emotions["n_emotions_significantly_improved"] = int(
            sum(1 for e in emotions.values() if e["delta_f1_ci95"][0] > 0.0)
        )

    return dict(
        emotions=emotions,
        all_emotions=all_emotions,
        partner_flip_chance=dict(
            all_harms=partner_rates(float(harms.sum())),
            harms_with_partner=partner_rates(float(harms[has_partner].sum())),
        ),
    )


def reliability_filter_mask(rows, delta_gamma=0.85, delta_rho=0.60):
    return np.asarray([
        bool(row.get("valid", True))
        and float(row.get("gamma", 0.0)) >= delta_gamma
        and float(row.get("rho", 0.0)) >= delta_rho
        for row in rows
    ], dtype=bool)


def _agreement_harm_gap(admitted_counts, blocked_counts):
    admitted_n, admitted_h = np.moveaxis(admitted_counts, -1, 0)
    blocked_n, blocked_h = np.moveaxis(blocked_counts, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 * (admitted_h / admitted_n - blocked_h / blocked_n)


def pooled_corpus_agreement_harm_gap(corpora, delta_gamma=0.85, delta_rho=0.60, draws=10000, seed=42):
    """Combine the filter-replay gaps from independently bootstrapped corpora (Appendix E)."""
    if not corpora or draws < 2:
        raise ValueError("combining corpus gaps requires corpus runs and at least two bootstrap draws")
    per_corpus = {}
    all_samples = []
    rng_seeds = np.random.SeedSequence(seed).spawn(len(corpora))
    for (corpus, (runs, cluster_key)), rng_seed in zip(sorted(corpora.items()), rng_seeds):
        validate_cluster_ids(runs, cluster_key)
        clusters = sorted({str(row[cluster_key]) for rows in runs for row in rows})
        if not clusters:
            raise ValueError(f"No test clusters for {corpus}")
        positions = {cluster: idx for idx, cluster in enumerate(clusters)}
        counts = np.zeros((len(clusters), 2, 2))
        for rows in runs:
            if any(not row.get("admitted", True) or row.get("gamma") is None or row.get("rho") is None
                   for row in rows if row.get("valid", True)):
                raise ValueError(f"{corpus} requires predictions that fuse all valid turns and record gamma and rho")
            passes = reliability_filter_mask(rows, delta_gamma, delta_rho)
            for row, admitted in zip(rows, passes):
                gold = row["label"]
                if row.get("valid", True) and row["reference_prediction"] == gold == row.get("llm_label"):
                    cell = counts[positions[str(row[cluster_key])], int(admitted)]
                    cell += (1, row["prediction"] != gold)
        blocked, admitted = counts.sum(axis=0)
        n_clusters = len(clusters)
        weights = np.random.default_rng(rng_seed).multinomial(
            n_clusters, np.full(n_clusters, 1 / n_clusters), size=draws,
        ).astype(float)
        sampled = (weights @ counts.reshape(n_clusters, -1)).reshape(draws, 2, 2)
        gaps = _agreement_harm_gap(sampled[:, 1], sampled[:, 0])
        valid = gaps[np.isfinite(gaps)]
        if valid.size < 2:
            raise ValueError(f"Insufficient admitted and blocked agreements in bootstrap draws for {corpus}")
        variance = float(valid.var(ddof=1))
        if not variance > 0:
            raise ValueError(f"Inverse-variance weighting requires positive bootstrap variance for {corpus}")
        per_corpus[corpus] = dict(
            estimate_pp=float(_agreement_harm_gap(admitted, blocked)), bootstrap_variance_pp2=variance,
            n_seeds=len(runs), n_clusters=n_clusters, valid_draws=int(valid.size),
        )
        all_samples.append(gaps)

    variances = np.asarray([entry["bootstrap_variance_pp2"] for entry in per_corpus.values()])
    inverse_variances = 1 / variances
    corpus_weights = inverse_variances / inverse_variances.sum()
    points = []
    for entry, weight in zip(per_corpus.values(), corpus_weights):
        entry["weight"] = float(weight)
        points.append(entry["estimate_pp"])
    combined = corpus_weights @ np.asarray(all_samples)
    valid = combined[np.isfinite(combined)]
    if not valid.size:
        raise ValueError("No joint bootstrap draws contain admitted and blocked agreements in every corpus")
    return dict(
        estimate_pp=float(corpus_weights @ points), ci95=np.percentile(valid, [2.5, 97.5]).tolist(),
        draws=draws, joint_valid_draws=int(valid.size), corpora=per_corpus,
    )


def accept_reject_harm_breakdown(rows, delta_rho=0.60, delta_gamma=0.85):
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    base = np.asarray([r["reference_prediction"] for r in rows], dtype=np.int64)
    final = np.asarray([r["prediction"] for r in rows], dtype=np.int64)
    valid = np.asarray([bool(r.get("valid", True)) for r in rows], dtype=bool)
    llm = np.asarray([int(r.get("llm_label", -1)) for r in rows], dtype=np.int64)

    would_admit = reliability_filter_mask(rows, delta_gamma, delta_rho)
    would_reject = valid & ~would_admit
    agree = base == llm
    disagree = ~agree
    ref_ok = base == labels

    def _cell(mask):
        n_ok = int(np.sum(mask & ref_ok))
        harms = int(np.sum(mask & ref_ok & (final != labels)))
        q = float(100.0 * harms / n_ok) if n_ok > 0 else 0.0
        return dict(n=n_ok, harms=harms, harm_rate=q)

    return dict(
        would_admit=dict(
            disagree=_cell(would_admit & disagree),
            agree=_cell(would_admit & agree),
        ),
        would_reject=dict(
            disagree=_cell(would_reject & disagree),
            agree=_cell(would_reject & agree),
        ),
    )


def filter_replay_analysis(
    runs,
    delta_gamma=0.85,
    delta_rho=0.60,
    cluster_key="vid",
    coverages=(1.0, 0.8, 0.6, 0.2),
    draws=10000,
    seed=42,
    compute_wf1_contrasts=True,
):
    """Replay ECRA reliability thresholds and coverage sweeps on unfiltered checkpoints.

    Reports the filter replay in Table 1, the Appendix B controls, and the midpoint
    decomposition of the admitted-minus-blocked harm gap in Table 24.
    """
    validate_cluster_ids(runs, cluster_key)
    nd_col, hd_col, na_col, ha_col = range(4)
    clusters = sorted({str(row[cluster_key]) for rows in runs for row in rows})
    position = {cluster: i for i, cluster in enumerate(clusters)}
    names = ("all_fuse", "all_skip", "admitted_fuse", "admitted_skip")
    policy_counts = np.zeros((len(clusters), len(names), 2), dtype=np.float64)
    policy_predictions = {name: [] for name in names}
    policy_scores = {name: [] for name in names}
    parsed = []
    repairs_acc = {
        name: dict(B_agree=0, B_disagree=0) for name in ("all", "admitted", "blocked")
    }
    for rows in runs:
        valid = np.asarray([bool(row.get("valid", True)) for row in rows], dtype=bool)
        gold = np.asarray([row["label"] for row in rows])
        base = np.asarray([row["reference_prediction"] for row in rows])
        fused = np.asarray([row["prediction"] for row in rows])
        disagree = base != np.asarray([row.get("llm_label", -1) for row in rows])
        passes = reliability_filter_mask(rows, delta_gamma, delta_rho)
        cluster_index = np.asarray([position[str(row[cluster_key])] for row in rows], dtype=int)
        for i, (name, update) in enumerate(zip(names, (valid, valid & disagree, passes, passes & disagree))):
            preds = np.where(update, fused, base)
            if compute_wf1_contrasts:
                policy_predictions[name].append(preds.tolist())
            policy_scores[name].append((100 * update.mean(), _wf1(gold, preds)))
            np.add.at(policy_counts[:, i, 0], cluster_index, (base != gold) & (preds == gold))
            np.add.at(policy_counts[:, i, 1], cluster_index, (base == gold) & (preds != gold))

        valid_rows = [r for r, keep in zip(rows, valid) if keep]
        scores = np.asarray([
            min(float(r.get("gamma", 0.0)) / delta_gamma, float(r.get("rho", 0.0)) / delta_rho)
            for r in valid_rows
        ])
        risk_mask = np.asarray(
            [int(r["reference_prediction"]) == int(r["label"]) for r in valid_rows], dtype=bool
        )
        for r, score in zip(valid_rows, scores):
            ref_pred = int(r["reference_prediction"])
            lbl = int(r["label"])
            pred = int(r["prediction"])
            utility = int(pred == lbl) - int(ref_pred == lbl)
            ag = ref_pred == int(r.get("llm_label", -1))
            if utility == 1:
                key = "B_agree" if ag else "B_disagree"
                repairs_acc["all"][key] += 1
                repairs_acc["admitted" if score >= 1.0 else "blocked"][key] += 1

        at_risk = [
            r
            for r, at_risk in zip(valid_rows, risk_mask) if at_risk
        ]
        if not at_risk:
            continue
        parsed.append(
            dict(
                cluster=np.asarray([str(r[cluster_key]) for r in at_risk]),
                harm=np.asarray(
                    [int(r["prediction"]) != int(r["label"]) for r in at_risk], dtype=float
                ),
                agree=np.asarray(
                    [
                        int(r["reference_prediction"]) == int(r.get("llm_label", -1))
                        for r in at_risk
                    ],
                    dtype=bool,
                ),
                score=scores[risk_mask],
            )
        )
    if not parsed:
        raise ValueError("no valid at-risk turns found for filter replay")

    def _cluster_stats(masks):
        out = np.zeros((len(clusters), 4), dtype=np.float64)
        for run, mask in zip(parsed, masks):
            index = np.asarray([position[c] for c in run["cluster"]], dtype=int)
            for col, group, weight in (
                (nd_col, ~run["agree"], None),
                (hd_col, ~run["agree"], run["harm"]),
                (na_col, run["agree"], None),
                (ha_col, run["agree"], run["harm"]),
            ):
                keep = mask & group
                vals = keep.astype(float) if weight is None else keep * weight
                np.add.at(out[:, col], index, vals)
        return out

    def _ratio(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return 100.0 * a / b

    def _rate(s):
        return _ratio(s[..., hd_col] + s[..., ha_col], s[..., nd_col] + s[..., na_col])

    def _share(s):
        return _ratio(s[..., ha_col], s[..., hd_col] + s[..., ha_col])

    def _expected_rate(s, everything):
        q_dis = _ratio(everything[..., hd_col], everything[..., nd_col])
        q_agr = _ratio(everything[..., ha_col], everything[..., na_col])
        with np.errstate(divide="ignore", invalid="ignore"):
            return (s[..., nd_col] * q_dis + s[..., na_col] * q_agr) / (
                s[..., nd_col] + s[..., na_col]
            )

    def _harm_rate_gap_decomposition(admitted, blocked, contrasts):
        # Equation 13 uses the midpoint of the two strata for each group rate and weight.
        w_admitted = _ratio(admitted[na_col], admitted[na_col] + admitted[nd_col]) / 100
        w_blocked = _ratio(blocked[na_col], blocked[na_col] + blocked[nd_col]) / 100
        w_midpoint = (w_admitted + w_blocked) / 2
        q_agree_midpoint = (
            _ratio(admitted[ha_col], admitted[na_col]) + _ratio(blocked[ha_col], blocked[na_col])
        ) / 2
        q_disagree_midpoint = (
            _ratio(admitted[hd_col], admitted[nd_col]) + _ratio(blocked[hd_col], blocked[nd_col])
        ) / 2
        agreement_risk = w_midpoint * contrasts["q on agreements, admitted - blocked"]
        disagreement_risk = (1 - w_midpoint) * contrasts["q on disagreements, admitted - blocked"]
        within_group_risk = agreement_risk + disagreement_risk
        terms = dict(
            mix_pp=(w_admitted - w_blocked) * (q_agree_midpoint - q_disagree_midpoint),
            agreement_risk_pp=agreement_risk,
            disagreement_risk_pp=disagreement_risk,
            overall_gap_pp=contrasts["q, admitted - blocked"],
            agreement_share_of_risk_increase_pct=(
                100 * agreement_risk / within_group_risk
                if agreement_risk >= 0 and disagreement_risk >= 0 and within_group_risk > 0 else np.nan
            ),
        )
        return {name: float(value) if np.isfinite(value) else None for name, value in terms.items()}

    def _safe_log_ratio(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            val = a / b
            return np.where((a > 0) & (b > 0), np.log(val), np.nan)

    def _contrasts(admitted, blocked):
        everything = admitted + blocked
        obs_q_diff = _rate(admitted) - _rate(blocked)
        exp_q_diff = _expected_rate(admitted, everything) - _expected_rate(blocked, everything)
        logit_adm = _safe_log_ratio(admitted[..., ha_col], admitted[..., hd_col])
        logit_all = _safe_log_ratio(everything[..., ha_col], everything[..., hd_col])
        sel_adm = _safe_log_ratio(admitted[..., na_col], admitted[..., nd_col])
        sel_all = _safe_log_ratio(everything[..., na_col], everything[..., nd_col])
        d_logit = logit_adm - logit_all
        d_sel = sel_adm - sel_all
        d_rate = d_logit - d_sel
        return {
            "q, admitted - blocked": obs_q_diff,
            "q, admitted - all": _rate(admitted) - _rate(everything),
            "q on disagreements, admitted - blocked": _ratio(
                admitted[..., hd_col], admitted[..., nd_col]
            )
            - _ratio(blocked[..., hd_col], blocked[..., nd_col]),
            "q on agreements, admitted - blocked": _agreement_harm_gap(admitted[..., na_col:], blocked[..., na_col:]),
            "share, admitted - blocked": _share(admitted) - _share(blocked),
            "share, admitted - all": _share(admitted) - _share(everything),
            "q difference, observed - expected at fixed group rates": obs_q_diff - exp_q_diff,
            "log_odds_total": d_logit,
            "log_odds_selection": d_sel,
            "log_odds_rate": d_rate,
            "odds_mult_total": np.exp(d_logit),
            "odds_mult_selection": np.exp(d_sel),
        }

    def _interval(values, alpha=0.05):
        arr = np.asarray(values, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return [math.nan, math.nan]
        return np.percentile(arr, [50 * alpha, 100 - 50 * alpha]).tolist()

    weights = np.random.default_rng(seed).multinomial(
        len(clusters), np.full(len(clusters), 1.0 / len(clusters)), size=draws
    ).astype(float)
    admitted = _cluster_stats([r["score"] >= 1.0 for r in parsed])
    blocked = _cluster_stats([r["score"] < 1.0 for r in parsed])
    everything = admitted + blocked

    adm_tot = admitted.sum(0)
    blk_tot = blocked.sum(0)
    all_tot = everything.sum(0)
    n_seeds = len(runs)

    points = _contrasts(adm_tot, blk_tot)
    samples = _contrasts(weights @ admitted, weights @ blocked)
    policy_net = policy_counts[..., 0] - policy_counts[..., 1]
    net_points = policy_net.sum(axis=0) / n_seeds
    net_draws = weights @ policy_net / n_seeds
    count_points = policy_counts.sum(axis=0) / n_seeds
    policies = {}
    for i, name in enumerate(names):
        coverage, wf1 = np.mean(policy_scores[name], axis=0)
        policies[name] = dict(coverage_pct=float(coverage), weighted_f1=float(wf1),
                              repairs_per_run=float(count_points[i, 0]), harms_per_run=float(count_points[i, 1]),
                              net_correct_per_run=float(net_points[i]))
    safeguard_contrasts = {}
    wf1_contrasts = {}
    comparison_runs = {
        name: [[dict(row, prediction=pred) for row, pred in zip(rows, preds)]
               for rows, preds in zip(runs, policy_predictions[name])]
        for name in ("all_skip", "admitted_skip")
    }
    for name, a, b in (
        ("skipping_minus_filtering", 1, 2),
        ("combined_minus_filtering", 3, 2),
        ("combined_minus_skipping", 3, 1),
    ):
        safeguard_contrasts[name] = dict(
            estimate=float(net_points[a] - net_points[b]),
            ci95=_interval(net_draws[:, a] - net_draws[:, b]),
        )
        if compute_wf1_contrasts:
            wf1_contrasts[name] = paired_multiseed_cluster_bootstrap_wf1_diff(
                comparison_runs[names[a]], policy_predictions[names[b]],
                cluster_key=cluster_key, n_draws=draws, seed=seed,
            )
    separate_gains = net_points[1] + net_points[2] - 2 * net_points[0]
    combined_gain = net_points[3] - net_points[0]

    def _per_run_entry(tot, split_name):
        b_ag = repairs_acc[split_name]["B_agree"] / n_seeds
        b_dis = repairs_acc[split_name]["B_disagree"] / n_seeds
        h_tot = float(tot[hd_col] + tot[ha_col]) / n_seeds
        return dict(
            n_disagree=float(round(tot[nd_col] / n_seeds, 4)),
            H_disagree=float(round(tot[hd_col] / n_seeds, 4)),
            q_disagree=float(_ratio(tot[hd_col], tot[nd_col])),
            n_agree=float(round(tot[na_col] / n_seeds, 4)),
            H_agree=float(round(tot[ha_col] / n_seeds, 4)),
            q_agree=float(_ratio(tot[ha_col], tot[na_col])),
            n_total=float(round((tot[nd_col] + tot[na_col]) / n_seeds, 4)),
            H_total=float(round(h_tot, 4)),
            B_agree=float(round(b_ag, 4)),
            B_disagree=float(round(b_dis, 4)),
            B_total=float(round(b_ag + b_dis, 4)),
            net=float(round(b_ag + b_dis - h_tot, 4)),
            q=float(_rate(tot)),
            share=float(_share(tot)),
            a_pct=float(_ratio(tot[na_col], tot[na_col] + tot[nd_col])),
            label_conflict_oracle=label_conflict_oracle(b_ag, tot[ha_col] / n_seeds, tot[hd_col] / n_seeds),
        )

    harms_all = float(all_tot[hd_col] + all_tot[ha_col])
    harms_blk = float(blk_tot[hd_col] + blk_tot[ha_col])
    risk_all = float(all_tot[nd_col] + all_tot[na_col])
    risk_blk = float(blk_tot[nd_col] + blk_tot[na_col])
    risk_adm = float(adm_tot[nd_col] + adm_tot[na_col])
    b_all_ag = float(repairs_acc["all"]["B_agree"])
    b_all_dis = float(repairs_acc["all"]["B_disagree"])
    b_all_tot = b_all_ag + b_all_dis
    b_adm_ag = float(repairs_acc["admitted"]["B_agree"])
    b_adm_dis = float(repairs_acc["admitted"]["B_disagree"])
    b_adm_tot = b_adm_ag + b_adm_dis

    sel_share_pct = (
        float(100.0 * points["log_odds_selection"] / points["log_odds_total"])
        if np.isfinite(points["log_odds_total"]) and abs(points["log_odds_total"]) > 1e-12
        else None
    )

    expected_q_adm = float(_expected_rate(adm_tot, all_tot))
    expected_q_blk = float(_expected_rate(blk_tot, all_tot))
    all_cov_pct = policies["all_fuse"]["coverage_pct"]
    adm_cov_pct = policies["admitted_fuse"]["coverage_pct"]
    random_keep_frac = float(adm_cov_pct / all_cov_pct) if all_cov_pct > 0 else 0.0
    rand_b_ag = random_keep_frac * b_all_ag / n_seeds
    rand_b_dis = random_keep_frac * b_all_dis / n_seeds
    rand_b_tot = random_keep_frac * b_all_tot / n_seeds
    rand_h_ag = random_keep_frac * float(all_tot[ha_col]) / n_seeds
    rand_h_dis = random_keep_frac * float(all_tot[hd_col]) / n_seeds
    rand_h_tot = random_keep_frac * harms_all / n_seeds
    harms_adm_per_run = float(adm_tot[hd_col] + adm_tot[ha_col]) / n_seeds
    random_expected = dict(
        coverage_pct=float(adm_cov_pct),
        keep_fraction_of_valid=random_keep_frac,
        B_agree=float(round(rand_b_ag, 4)),
        B_disagree=float(round(rand_b_dis, 4)),
        B_total=float(round(rand_b_tot, 4)),
        H_agree=float(round(rand_h_ag, 4)),
        H_disagree=float(round(rand_h_dis, 4)),
        H_total=float(round(rand_h_tot, 4)),
        net=float(round(rand_b_tot - rand_h_tot, 4)),
        repair_enrichment_vs_random=(
            float((b_adm_tot / n_seeds) / rand_b_tot) if rand_b_tot > 0 else None
        ),
        harm_enrichment_vs_random=(
            float(harms_adm_per_run / rand_h_tot) if rand_h_tot > 0 else None
        ),
    )

    report = dict(
        seeds=n_seeds,
        clusters=int(len(clusters)),
        draws=int(draws),
        avoided_harms_pct=float(100.0 * harms_blk / harms_all) if harms_all > 0 else 0.0,
        avoided_harms_agree_pct=float(100.0 * blk_tot[ha_col] / all_tot[ha_col]) if all_tot[ha_col] > 0 else 0.0,
        avoided_harms_disagree_pct=float(100.0 * blk_tot[hd_col] / all_tot[hd_col]) if all_tot[hd_col] > 0 else 0.0,
        repairs_kept_pct=float(100.0 * b_adm_tot / b_all_tot) if b_all_tot > 0 else 0.0,
        repairs_kept_agree_pct=float(100.0 * b_adm_ag / b_all_ag) if b_all_ag > 0 else 0.0,
        repairs_kept_disagree_pct=float(100.0 * b_adm_dis / b_all_dis) if b_all_dis > 0 else 0.0,
        blocked_turns_at_risk_pct=float(100.0 * risk_blk / risk_all) if risk_all > 0 else 0.0,
        admitted_coverage_pct=float(100.0 * risk_adm / risk_all) if risk_all > 0 else 0.0,
        admitted_at_risk_agree_pct=float(100.0 * adm_tot[na_col] / all_tot[na_col]) if all_tot[na_col] > 0 else 0.0,
        admitted_at_risk_disagree_pct=float(100.0 * adm_tot[nd_col] / all_tot[nd_col]) if all_tot[nd_col] > 0 else 0.0,
        expected_q_admitted=expected_q_adm,
        expected_q_blocked=expected_q_blk,
        expected_q_diff=float(expected_q_adm - expected_q_blk),
        harm_rate_gap_decomposition=_harm_rate_gap_decomposition(adm_tot, blk_tot, points),
        per_run=dict(
            all=_per_run_entry(all_tot, "all"),
            admitted=_per_run_entry(adm_tot, "admitted"),
            blocked=_per_run_entry(blk_tot, "blocked"),
            random_expected=random_expected,
        ),
        filter_and_skip=dict(
            policies=policies,
            random_filter_expected=random_expected,
            net_correct_per_run=dict(zip(names, net_points.tolist())),
            net_correct_by_policy_per_run=dict(
                all=dict(fuse=float(net_points[0]), veto=float(net_points[0] + all_tot[hd_col] / n_seeds),
                         skip=float(net_points[1])),
                admitted=dict(fuse=float(net_points[2]), veto=float(net_points[2] + adm_tot[hd_col] / n_seeds),
                              skip=float(net_points[3])),
            ),
            contrasts=safeguard_contrasts,
            wf1_contrasts=wf1_contrasts,
            combined_share_of_separate_gains_pct=(
                float(100 * combined_gain / separate_gains) if separate_gains else None
            ),
            skipping_share_of_combined_gain_pct=(
                float(100 * (net_points[3] - net_points[2]) / combined_gain) if combined_gain else None
            ),
        ),
        contrasts={
            k: dict(estimate=float(points[k]), ci95=_interval(samples[k]))
            for k in (
                "q, admitted - blocked",
                "q, admitted - all",
                "q on disagreements, admitted - blocked",
                "q on agreements, admitted - blocked",
                "share, admitted - blocked",
                "share, admitted - all",
                "q difference, observed - expected at fixed group rates",
            )
        },
        agreement_gap_bonferroni=dict(
            alpha=0.05 / 3,
            estimate=float(points["q on agreements, admitted - blocked"]),
            ci=_interval(samples["q on agreements, admitted - blocked"], alpha=0.05 / 3),
        ),
        log_odds_decomposition=dict(
            delta_logit=dict(
                estimate=float(points["log_odds_total"]),
                ci95=_interval(samples["log_odds_total"]),
            ),
            odds_multiplier=dict(
                estimate=float(points["odds_mult_total"]),
                ci95=_interval(samples["odds_mult_total"]),
            ),
            delta_selection=dict(
                estimate=float(points["log_odds_selection"]),
                ci95=_interval(samples["log_odds_selection"]),
            ),
            selection_factor=dict(
                estimate=float(points["odds_mult_selection"]),
                ci95=_interval(samples["odds_mult_selection"]),
            ),
            delta_rate=dict(
                estimate=float(points["log_odds_rate"]),
                ci95=_interval(samples["log_odds_rate"]),
            ),
            selection_share_pct=sel_share_pct,
        ),
        coverage={},
    )
    baseline_share = report["per_run"]["all"]["share"]
    baseline_a = report["per_run"]["all"]["a_pct"]
    admitted_a = report["per_run"]["admitted"]["a_pct"]
    if 0 < baseline_share < 100 and 0 < baseline_a < 100 and np.isfinite(admitted_a):
        report["log_odds_decomposition"]["selection_only_share_pct"] = (
            predict_share_from_llm_accuracy([admitted_a], baseline_a, baseline_share)["predicted_shares_pct"][0]
        )
        if 0 < admitted_a < 100:
            selection_multiplier = points["odds_mult_selection"]
            report["log_odds_decomposition"]["rate_ratio_reduction_to_hold_share_pct"] = float(
                100 * (1 - 1 / selection_multiplier)
            )

    selections = {}
    for coverage in coverages:
        masks = []
        for run in parsed:
            # Figure 7 measures coverage among turns at risk.
            scores = run["score"]
            keep = np.zeros(len(scores), dtype=bool)
            keep[np.argsort(-scores, kind="stable")[: int(round(coverage * len(keep)))]] = True
            masks.append(keep)
        selections[f"{100 * coverage:g}%"] = _cluster_stats(masks)
    selections["thresholds"] = admitted
    for name, stats in selections.items():
        total = stats.sum(0)
        report["coverage"][name] = dict(
            q=float(_rate(total)),
            q_disagree=float(_ratio(total[hd_col], total[nd_col])),
            q_agree=float(_ratio(total[ha_col], total[na_col])),
            share=float(_share(total)),
            q_minus_full=float(_rate(total) - _rate(all_tot)),
            q_minus_full_ci95=_interval(_rate(weights @ stats) - _rate(weights @ everything)),
        )
    return report


def alternative_filters_replay(
    runs,
    delta_gamma=0.85,
    delta_rho=0.60,
    cluster_key="vid",
    draws=10000,
    seed=42,
    step_permutations=100,
):
    """Compare matched-coverage filters and replay constant and permuted steps.

    Matches Appendix B Table 8 ('Filters at matched coverage').
    """
    validate_cluster_ids(runs, cluster_key)
    nd_col, hd_col, na_col, ha_col = range(4)
    parsed = []
    has_sc = True
    has_const_step = True
    rng = np.random.default_rng(seed)
    if step_permutations < 0:
        raise ValueError("step_permutations must be nonnegative")

    for rows in runs:
        valid_rows = [r for r in rows if r.get("valid", True)]
        if not valid_rows:
            continue
        ecra_all = reliability_filter_mask(valid_rows, delta_gamma, delta_rho)
        target_k_all = int(ecra_all.sum())
        gamma_all = np.asarray([float(r.get("gamma", 0.0)) for r in valid_rows], dtype=float)
        rho_all = np.asarray([float(r.get("rho", 0.0)) for r in valid_rows], dtype=float)
        if not all("self_consistency" in r and r["self_consistency"] is not None for r in valid_rows):
            has_sc = False
        sc_all = (
            np.asarray([float(r["self_consistency"]) for r in valid_rows], dtype=float)
            if has_sc
            else None
        )

        at_risk_idx = np.asarray(
            [int(r["reference_prediction"]) == int(r["label"]) for r in valid_rows],
            dtype=bool,
        )
        if not at_risk_idx.any():
            continue

        def _topk_mask(scores):
            keep = np.zeros(len(scores), dtype=bool)
            if target_k_all > 0:
                keep[np.argsort(-scores, kind="stable")[:target_k_all]] = True
            return keep[at_risk_idx]

        ar_rows = [r for r, m in zip(valid_rows, at_risk_idx) if m]
        agree_all = np.asarray([
            int(r["reference_prediction"]) == int(r.get("llm_label", -1)) for r in valid_rows
        ], dtype=bool)
        harm_default = np.asarray(
            [int(r["prediction"]) != int(r["label"]) for r in ar_rows], dtype=float
        )

        if all(
            "base_logits" in r and r["base_logits"] is not None
            and "rel_logits" in r and r["rel_logits"] is not None
            and "eta" in r and r["eta"] is not None
            for r in valid_rows
        ):
            eta_all = np.asarray([float(r["eta"]) for r in valid_rows])
            mean_eta = float(eta_all.mean())
            base_z = np.asarray([r["base_logits"] for r in ar_rows], dtype=float)
            rel_z = np.asarray([r["rel_logits"] for r in ar_rows], dtype=float)
            labels_ar = np.asarray([int(r["label"]) for r in ar_rows], dtype=int)
            steps = {"mean": mean_eta, "0.25": 0.25, "0.50": 0.50, "0.75": 0.75}
            harm_const = {
                name: (((1.0 - step) * base_z + step * rel_z).argmax(axis=-1) != labels_ar)
                for name, step in steps.items()
            }
            if step_permutations:
                margins = np.asarray([
                    r["reference_margin"] if r.get("reference_margin") is not None
                    else np.diff(np.sort(r["base_logits"])[-2:])[0]
                    for r in valid_rows
                ])
                cuts = np.quantile(margins, [0.25, 0.50, 0.75])
                quartiles = np.searchsorted(cuts, margins, side="right")
                cells = quartiles + 4 * agree_all
                for name, strata in (("across", cells), ("within", cells + 8 * ecra_all)):
                    groups = [np.flatnonzero(strata == cell) for cell in np.unique(strata)]
                    shuffled = eta_all.copy()
                    harms = np.zeros(len(ar_rows))
                    for _ in range(step_permutations):
                        for group in groups:
                            shuffled[group] = rng.permutation(eta_all[group])
                        eta = shuffled[at_risk_idx, None]
                        harms += ((1 - eta) * base_z + eta * rel_z).argmax(axis=-1) != labels_ar
                    harm_const[f"permuted_{name}"] = harms / step_permutations
        else:
            has_const_step = False
            harm_const = None
            steps = {}

        parsed.append(
            dict(
                cluster=np.asarray([str(r[cluster_key]) for r in ar_rows]),
                agree=agree_all[at_risk_idx],
                harm_default=harm_default,
                harm_const=harm_const,
                steps=steps,
                masks=dict(
                    none=np.ones(len(ar_rows), dtype=bool),
                    ecra=ecra_all[at_risk_idx],
                    confidence_only=_topk_mask(gamma_all),
                    support_only=_topk_mask(rho_all),
                    self_consistency=_topk_mask(sc_all) if sc_all is not None else None,
                ),
            )
        )
    if not parsed:
        raise ValueError("no valid at-risk turns found for alternative filter replay")

    clusters = sorted({str(row[cluster_key]) for rows in runs for row in rows})
    position = {c: i for i, c in enumerate(clusters)}
    weights = np.random.default_rng(seed).multinomial(
        len(clusters), np.full(len(clusters), 1.0 / len(clusters)), size=draws
    ).astype(float)

    def _stats(mask_key, step=None):
        adm = np.zeros((len(clusters), 4), dtype=np.float64)
        blk = np.zeros((len(clusters), 4), dtype=np.float64)
        for run in parsed:
            m = run["masks"][mask_key]
            h = run["harm_const"][step] if step is not None else run["harm_default"]
            idx = np.asarray([position[c] for c in run["cluster"]], dtype=int)
            for target, sel in ((adm, m), (blk, ~m)):
                for col, grp, wt in (
                    (nd_col, ~run["agree"], None),
                    (hd_col, ~run["agree"], h),
                    (na_col, run["agree"], None),
                    (ha_col, run["agree"], h),
                ):
                    keep = sel & grp
                    vals = keep.astype(float) if wt is None else keep * wt
                    np.add.at(target[:, col], idx, vals)
        return adm, blk

    def _ratio(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return 100.0 * a / b

    def _stats_and_gap(mask_key, step=None):
        adm, blk = _stats(mask_key, step=step)
        a_tot = adm.sum(0)
        b_tot = blk.sum(0)
        a_pct = float(_ratio(a_tot[na_col], a_tot[nd_col] + a_tot[na_col]))
        share_pct = float(_ratio(a_tot[ha_col], a_tot[hd_col] + a_tot[ha_col]))
        if mask_key == "none":
            return dict(
                a_pct=a_pct, share_pct=share_pct,
                q_agree_admitted=None, q_agree_blocked=None,
                delta_q_agree=None, delta_q_agree_ci95=None,
            ), None
        q_adm = float(_ratio(a_tot[ha_col], a_tot[na_col]))
        q_blk = float(_ratio(b_tot[ha_col], b_tot[na_col]))
        dq = float(q_adm - q_blk)
        wa = weights @ adm
        wb = weights @ blk
        dq_s = _ratio(wa[:, ha_col], wa[:, na_col]) - _ratio(wb[:, ha_col], wb[:, na_col])
        ci = _interval(dq_s)
        return dict(
            a_pct=a_pct, share_pct=share_pct,
            q_agree_admitted=q_adm, q_agree_blocked=q_blk,
            delta_q_agree=dq, delta_q_agree_ci95=ci,
        ), dq_s

    def _interval(values):
        finite = values[np.isfinite(values)]
        return np.percentile(finite, [2.5, 97.5]).tolist() if finite.size else [math.nan, math.nan]

    def _eval_filter(mask_key, step=None):
        return _stats_and_gap(mask_key, step=step)[0]

    none_stats = _eval_filter("none")
    ecra_stats, ecra_gap = _stats_and_gap("ecra")

    def _with_lift(entry):
        if none_stats.get("share_pct") is not None and entry.get("share_pct") is not None:
            entry = dict(entry, share_minus_none_pp=float(entry["share_pct"] - none_stats["share_pct"]))
        return entry

    out = dict(
        none=none_stats,
        ecra=_with_lift(ecra_stats),
        confidence_only=_with_lift(_eval_filter("confidence_only")),
        support_only=_with_lift(_eval_filter("support_only")),
    )
    if has_sc:
        out["self_consistency"] = _with_lift(_eval_filter("self_consistency"))
    if has_const_step:
        steps_mean = [run["steps"]["mean"] for run in parsed]
        mean_step_stats, mean_step_gap = _stats_and_gap("ecra", step="mean")
        out["ecra_constant_step"] = _with_lift(mean_step_stats)
        out["ecra_constant_step"]["step_per_checkpoint"] = steps_mean
        out["ecra_constant_step"]["mean_step"] = float(np.mean(steps_mean))
        out["learned_minus_mean_step_delta_q_agree"] = dict(
            estimate=ecra_stats["delta_q_agree"] - mean_step_stats["delta_q_agree"],
            ci95=_interval(ecra_gap - mean_step_gap),
        )
        for step in ("0.25", "0.50", "0.75"):
            out[f"ecra_step_{step}"] = dict(step=float(step), **_with_lift(_eval_filter("ecra", step=step)))
        if step_permutations:
            for step in ("permuted_across", "permuted_within"):
                stats, gap = _stats_and_gap("ecra", step=step)
                out[f"ecra_{step}"] = dict(permutations_per_checkpoint=step_permutations, **_with_lift(stats))
                out[f"learned_minus_{step}_delta_q_agree"] = dict(
                    estimate=ecra_stats["delta_q_agree"] - stats["delta_q_agree"],
                    ci95=_interval(ecra_gap - gap),
                )
    return out


def step_replay_summary(
    runs,
    delta_gamma=0.85,
    delta_rho=0.60,
    cluster_key="vid",
    draws=10000,
    seed=42,
    step_permutations=100,
):
    """Table 25 step replays: separate admitted/blocked q_= plus admitted B, H, and W-F1.

    Evaluates Learned, Constant (mean), and Permuted across steps with turns and proposals
    fixed. For SDT + ECRA, pass predictions collected with admission lifted at inference
    so blocked valid turns take step tau_i * xi_i (collect_lifted_filter_predictions).
    """
    validate_cluster_ids(runs, cluster_key)
    if step_permutations < 0:
        raise ValueError("step_permutations must be nonnegative")
    if not runs or not any(runs):
        raise ValueError("step_replay_summary requires non-empty prediction runs")

    clusters = sorted({str(row[cluster_key]) for rows in runs for row in rows})
    position = {c: i for i, c in enumerate(clusters)}
    rng = np.random.default_rng(seed)
    weights = np.random.default_rng(seed).multinomial(
        len(clusters), np.full(len(clusters), 1.0 / len(clusters)), size=draws
    ).astype(float)

    modes = ("learned", "constant_mean", "permuted_across") if step_permutations else ("learned", "constant_mean")
    # Per-mode cluster stats: (n_agree_adm, h_agree_adm, n_agree_blk, h_agree_blk)
    cluster_counts = {m: np.zeros((len(clusters), 4), dtype=np.float64) for m in modes}
    b_runs = {m: [] for m in modes}
    h_runs = {m: [] for m in modes}
    wf1_runs = {m: [] for m in modes}
    mean_steps = []
    n_seeds = 0

    for rows in runs:
        if not rows:
            continue
        valid_idx = np.flatnonzero([bool(r.get("valid", True)) for r in rows])
        if not valid_idx.size:
            continue
        valid_rows = [rows[int(i)] for i in valid_idx]
        if not all(
            r.get("base_logits") is not None and r.get("rel_logits") is not None and r.get("eta") is not None
            for r in valid_rows
        ):
            raise ValueError("step_replay_summary requires base_logits, rel_logits, and eta on all valid turns")
        n_seeds += 1
        labels_full = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
        ref_full = np.asarray([int(r["reference_prediction"]) for r in rows], dtype=np.int64)
        labels_v = labels_full[valid_idx]
        ref_v = ref_full[valid_idx]
        at_risk_v = ref_v == labels_v
        agree_v = np.asarray(
            [int(r["reference_prediction"]) == int(r.get("llm_label", -1)) for r in valid_rows],
            dtype=bool,
        )
        admitted_v = reliability_filter_mask(valid_rows, delta_gamma, delta_rho)
        adm_full_idx = valid_idx[admitted_v]
        base_z = np.asarray([r["base_logits"] for r in valid_rows], dtype=np.float64)
        rel_z = np.asarray([r["rel_logits"] for r in valid_rows], dtype=np.float64)
        eta_all = np.asarray([float(r["eta"]) for r in valid_rows], dtype=np.float64)
        mean_eta = float(eta_all.mean())
        mean_steps.append(mean_eta)
        cl_idx_v = np.asarray([position[str(r[cluster_key])] for r in valid_rows], dtype=int)

        agree_adm = at_risk_v & agree_v & admitted_v
        agree_blk = at_risk_v & agree_v & (~admitted_v)

        def _eval_step_vec(eta_vec):
            pred_v = ((1.0 - eta_vec[:, None]) * base_z + eta_vec[:, None] * rel_z).argmax(axis=-1)
            harm_v = (at_risk_v & (pred_v != labels_v)).astype(np.float64)
            b_adm = float(((~at_risk_v) & (pred_v == labels_v) & admitted_v).sum())
            h_adm = float((at_risk_v & (pred_v != labels_v) & admitted_v).sum())
            full_pred = ref_full.copy()
            full_pred[adm_full_idx] = pred_v[admitted_v]
            return harm_v, b_adm, h_adm, _wf1(labels_full, full_pred)

        for mode, eta_vec in (("learned", eta_all), ("constant_mean", np.full_like(eta_all, mean_eta))):
            harm_v, b_adm, h_adm, wf1 = _eval_step_vec(eta_vec)
            np.add.at(cluster_counts[mode][:, 0], cl_idx_v, agree_adm.astype(float))
            np.add.at(cluster_counts[mode][:, 1], cl_idx_v, agree_adm * harm_v)
            np.add.at(cluster_counts[mode][:, 2], cl_idx_v, agree_blk.astype(float))
            np.add.at(cluster_counts[mode][:, 3], cl_idx_v, agree_blk * harm_v)
            b_runs[mode].append(b_adm)
            h_runs[mode].append(h_adm)
            wf1_runs[mode].append(wf1)

        if step_permutations:
            margins = np.asarray([
                r["reference_margin"] if r.get("reference_margin") is not None
                else np.diff(np.sort(r["base_logits"])[-2:])[0]
                for r in valid_rows
            ], dtype=np.float64)
            cuts = np.quantile(margins, [0.25, 0.50, 0.75])
            quartiles = np.searchsorted(cuts, margins, side="right")
            cells = quartiles + 4 * agree_v
            groups = [np.flatnonzero(cells == cell) for cell in np.unique(cells)]
            shuffled = eta_all.copy()
            harm_acc = np.zeros(len(valid_rows), dtype=np.float64)
            b_acc, h_acc, wf1_acc = 0.0, 0.0, 0.0
            for _ in range(step_permutations):
                for group in groups:
                    shuffled[group] = rng.permutation(eta_all[group])
                hv, ba, ha, wf = _eval_step_vec(shuffled)
                harm_acc += hv
                b_acc += ba
                h_acc += ha
                wf1_acc += wf
            harm_avg = harm_acc / step_permutations
            np.add.at(cluster_counts["permuted_across"][:, 0], cl_idx_v, agree_adm.astype(float))
            np.add.at(cluster_counts["permuted_across"][:, 1], cl_idx_v, agree_adm * harm_avg)
            np.add.at(cluster_counts["permuted_across"][:, 2], cl_idx_v, agree_blk.astype(float))
            np.add.at(cluster_counts["permuted_across"][:, 3], cl_idx_v, agree_blk * harm_avg)
            b_runs["permuted_across"].append(b_acc / step_permutations)
            h_runs["permuted_across"].append(h_acc / step_permutations)
            wf1_runs["permuted_across"].append(wf1_acc / step_permutations)

    if n_seeds == 0:
        raise ValueError("no valid test turns found for step replay")

    def _ratio(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return 100.0 * a / b

    def _interval(values):
        finite = values[np.isfinite(values)]
        return np.percentile(finite, [2.5, 97.5]).tolist() if finite.size else [math.nan, math.nan]

    result = dict(
        n_seeds=n_seeds,
        clusters=len(clusters),
        draws=int(draws),
        step_per_checkpoint=mean_steps,
        mean_step=float(np.mean(mean_steps)),
    )
    gap_draws = {}
    for mode in modes:
        tot = cluster_counts[mode].sum(0)
        q_adm = float(_ratio(tot[1], tot[0]))
        q_blk = float(_ratio(tot[3], tot[2]))
        dq = float(q_adm - q_blk)
        boot = weights @ cluster_counts[mode]
        dq_s = _ratio(boot[:, 1], boot[:, 0]) - _ratio(boot[:, 3], boot[:, 2])
        gap_draws[mode] = dq_s
        entry = dict(
            q_agree_admitted=q_adm,
            q_agree_blocked=q_blk,
            delta_q_agree=dq,
            delta_q_agree_ci95=_interval(dq_s),
            B_admitted=float(np.mean(b_runs[mode])),
            H_admitted=float(np.mean(h_runs[mode])),
            weighted_f1=float(np.mean(wf1_runs[mode])),
        )
        if mode == "permuted_across":
            entry["permutations_per_checkpoint"] = int(step_permutations)
        result[mode] = entry
    for mode in ("constant_mean", "permuted_across"):
        if mode in gap_draws:
            result[f"learned_minus_{mode}_delta_q_agree"] = dict(
                estimate=float(result["learned"]["delta_q_agree"] - result[mode]["delta_q_agree"]),
                ci95=_interval(gap_draws["learned"] - gap_draws[mode]),
            )
    return result


def validation_breakeven_ci(val_runs, cluster_key="vid", draws=10000, seed=42, admitted_only=True):
    """Paired cluster-bootstrap 95% CI for validation break-even p* = r/(r+q) on agreements.

    Matches Appendix C Table 9 ('95% CI of p*'). Pools counts across matched seeds within
    each cluster-bootstrap draw so point estimate matches pooled_break_even_stats exactly.
    """
    validate_cluster_ids(val_runs, cluster_key)
    n_err_col, b_col, n_ok_col, h_col = range(4)
    parsed = []
    for rows in val_runs:
        ag = [
            r
            for r in rows
            if (r.get("admitted", False) if admitted_only else r.get("valid", True))
            and int(r["reference_prediction"]) == int(r.get("llm_label", -1))
        ]
        if not ag:
            continue
        y = np.asarray([int(r["label"]) for r in ag], dtype=np.int64)
        b = np.asarray([int(r["reference_prediction"]) for r in ag], dtype=np.int64)
        f = np.asarray([int(r["prediction"]) for r in ag], dtype=np.int64)
        parsed.append(
            dict(
                cluster=np.asarray([str(r[cluster_key]) for r in ag]),
                ref_ok=(b == y),
                repair=(b != y) & (f == y),
                harm=(b == y) & (f != y),
            )
        )
    if not parsed:
        return None

    clusters = sorted({str(r[cluster_key]) for rows in val_runs for r in rows})
    pos = {c: i for i, c in enumerate(clusters)}
    mat = np.zeros((len(clusters), 4), dtype=np.float64)
    for run in parsed:
        idx = np.asarray([pos[c] for c in run["cluster"]], dtype=int)
        np.add.at(mat[:, n_err_col], idx, (~run["ref_ok"]).astype(float))
        np.add.at(mat[:, b_col], idx, run["repair"].astype(float))
        np.add.at(mat[:, n_ok_col], idx, run["ref_ok"].astype(float))
        np.add.at(mat[:, h_col], idx, run["harm"].astype(float))

    def _p_star(arr):
        nr, nq = arr[..., n_err_col], arr[..., n_ok_col]
        r = np.divide(arr[..., b_col], nr, out=np.zeros_like(nr), where=nr > 0)
        q = np.divide(arr[..., h_col], nq, out=np.zeros_like(nq), where=nq > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 100.0 * r / (r + q)

    tot = mat.sum(0)
    point_raw = float(_p_star(tot))
    point = point_raw if math.isfinite(point_raw) else None
    weights = np.random.default_rng(seed).multinomial(
        len(clusters), np.full(len(clusters), 1.0 / len(clusters)), size=draws
    ).astype(float)
    samples = _p_star(weights @ mat)
    samples = samples[np.isfinite(samples)]
    ci = (
        [float(v) for v in np.percentile(samples, [2.5, 97.5])]
        if samples.size
        else [math.nan, math.nan]
    )
    return dict(
        p_star_pct=point,
        ci95=ci,
        n_clusters=int(len(clusters)),
        n_seeds=len(val_runs),
        draws=int(draws),
    )


def compare_variant_log_odds(runs_base, runs_variant, admitted_only_base=False, admitted_only_variant=True):
    """Decompose consensus-breaking share odds change between two separately trained variants.

    Matches Appendix B ('Splitting the rise in the share') for no-safeguard vs. ECRA:
    odds_mult = selection_multiplier * rate_multiplier.
    """
    b_ag = pooled_break_even_stats(runs_base, group="agree", admitted_only=admitted_only_base)
    b_dis = pooled_break_even_stats(runs_base, group="disagree", admitted_only=admitted_only_base)
    v_ag = pooled_break_even_stats(runs_variant, group="agree", admitted_only=admitted_only_variant)
    v_dis = pooled_break_even_stats(runs_variant, group="disagree", admitted_only=admitted_only_variant)

    def _safe_ratio(num, den):
        return float(num / den) if den > 0 else math.nan

    sel_b = _safe_ratio(b_ag["total_ref_ok"], b_dis["total_ref_ok"])
    sel_v = _safe_ratio(v_ag["total_ref_ok"], v_dis["total_ref_ok"])
    odds_b = _safe_ratio(b_ag["total_harms"], b_dis["total_harms"])
    odds_v = _safe_ratio(v_ag["total_harms"], v_dis["total_harms"])
    rate_b = _safe_ratio(b_ag["harm_rate"], b_dis["harm_rate"])
    rate_v = _safe_ratio(v_ag["harm_rate"], v_dis["harm_rate"])

    sel_mult = _safe_ratio(sel_v, sel_b)
    rate_mult = _safe_ratio(rate_v, rate_b)
    tot_mult = _safe_ratio(odds_v, odds_b)
    d_sel = math.log(sel_mult) if sel_mult > 0 and math.isfinite(sel_mult) else math.nan
    d_rate = math.log(rate_mult) if rate_mult > 0 and math.isfinite(rate_mult) else math.nan
    d_tot = math.log(tot_mult) if tot_mult > 0 and math.isfinite(tot_mult) else math.nan
    return dict(
        selection_multiplier=sel_mult,
        rate_multiplier=rate_mult,
        total_odds_multiplier=tot_mult,
        delta_selection=d_sel,
        delta_rate=d_rate,
        delta_logit=d_tot,
        selection_share_pct=(
            float(100.0 * d_sel / d_tot)
            if math.isfinite(d_tot) and abs(d_tot) > 1e-12
            else None
        ),
    )


def predict_share_from_llm_accuracy(a_values_pct, baseline_a_pct, baseline_share_pct):
    """Predict consensus-breaking share (%) from LLM at-risk accuracy a (%) via Eq. 1.

    Uses the rate ratio q_=/q_!= inferred solely from the baseline LLM (e.g., Qwen2.5-1.5B).
    """
    ba = float(baseline_a_pct) / 100.0
    bs = float(baseline_share_pct) / 100.0
    if not (0.0 < ba < 1.0 and 0.0 < bs < 1.0):
        raise ValueError("baseline_a_pct and baseline_share_pct must lie strictly in (0, 100)")
    rate_ratio = (bs / (1.0 - bs)) / (ba / (1.0 - ba))
    preds = []
    for a_pct in a_values_pct:
        a = float(a_pct) / 100.0
        if a >= 1.0:
            preds.append(100.0)
        elif a <= 0.0:
            preds.append(0.0)
        else:
            odds = (a / (1.0 - a)) * rate_ratio
            preds.append(float(100.0 * odds / (1.0 + odds)))
    return dict(
        rate_ratio_q_eq_over_q_ne=float(rate_ratio),
        protection_ratio_q_ne_over_q_eq=float(1.0 / rate_ratio),
        predicted_shares_pct=preds,
    )


def index_prediction_turns(rows):
    index = {(str(row["vid"]), int(row["turn_id"])): row for row in rows}
    if not index or len(index) != len(rows):
        raise ValueError("Prediction files must contain unique dialogue/turn IDs")
    return index


def matched_retraining_harm_rates(
    replay_runs, ecra_runs, delta_gamma=0.85, delta_rho=0.60, cluster_key="vid", draws=10000, seed=42,
):
    """Compare harm rates on the common admitted turns at risk in Appendix B."""
    if not replay_runs or len(replay_runs) != len(ecra_runs):
        raise ValueError("matched retraining requires paired seed runs")
    validate_cluster_ids([*replay_runs, *ecra_runs], cluster_key)
    clusters = sorted({str(row[cluster_key]) for rows in replay_runs for row in rows})
    positions = {cluster: i for i, cluster in enumerate(clusters)}
    counts = np.zeros((len(clusters), 2, 3), dtype=np.int64)
    replay_admitted = []
    for replay_rows, ecra_rows in zip(replay_runs, ecra_runs):
        replay = index_prediction_turns(replay_rows)
        ecra = index_prediction_turns(ecra_rows)
        if {key: row["label"] for key, row in replay.items()} != {key: row["label"] for key, row in ecra.items()}:
            raise ValueError("replay and ECRA must cover the same labeled test turns")
        admitted = reliability_filter_mask(list(replay.values()), delta_gamma, delta_rho)
        tagged = []
        for (key, row), passes in zip(replay.items(), admitted):
            tagged.append(dict(row, admitted=bool(passes)))
            other = ecra[key]
            gold = row["label"]
            if not (passes and other.get("admitted", False)
                    and row["reference_prediction"] == other["reference_prediction"] == gold):
                continue
            if row.get("llm_label") is None or row["llm_label"] != other.get("llm_label"):
                raise ValueError("matched retraining requires the same cached labels on common admitted turns")
            group = int(row["llm_label"] == gold)
            counts[positions[str(row[cluster_key])], group] += (
                1, row["prediction"] != gold, other["prediction"] != gold,
            )
        replay_admitted.append(tagged)

    weights = np.random.default_rng(seed).multinomial(
        len(clusters), np.full(len(clusters), 1.0 / len(clusters)), size=draws,
    )
    groups = {}
    for i, group in enumerate(("disagree", "agree")):
        group_counts = counts[:, i]
        n, replay_h, ecra_h = map(int, group_counts.sum(axis=0))
        samples = weights @ group_counts
        present = samples[:, 0] > 0
        gaps = 100 * (samples[present, 2] - samples[present, 1]) / samples[present, 0]
        groups[group] = dict(
            count=n, count_per_run=n / len(replay_runs),
            replay_harms=replay_h, ecra_harms=ecra_h,
            replay_q_pct=100 * replay_h / n if n else None,
            ecra_q_pct=100 * ecra_h / n if n else None,
            delta_q_pp=100 * (ecra_h - replay_h) / n if n else None,
            relative_change_pct=100 * (ecra_h - replay_h) / replay_h if replay_h else None,
            ci95=np.percentile(gaps, [2.5, 97.5]).tolist() if gaps.size else None,
        )
    return dict(
        n_seeds=len(replay_runs), n_clusters=len(clusters), draws=draws,
        groups=groups, replay_admitted=pooled_odds_and_lambda(replay_admitted),
    )


def compare_llm_variants(variants, baseline, cluster_key="vid", draws=10000, seed=42):
    """Pool turns across seeds for the rates in Figure 3, Table 7, and Table 16."""
    if baseline not in variants or len(variants) < 2:
        raise ValueError("provide the baseline LLM and at least one comparison")
    seeds = sorted(variants[baseline])
    if not seeds or any(set(runs) != set(seeds) for runs in variants.values()):
        raise ValueError("all LLMs must have predictions for the same seeds")

    def at_risk(rows):
        return {key for key, r in rows.items() if r.get("admitted", False)
                and r["reference_prediction"] == r["label"]}

    same_turns = {}
    shared_agreements = {}
    for run_seed in seeds:
        indexed = [index_prediction_turns(runs[run_seed]) for runs in variants.values()]
        gold = {key: r["label"] for key, r in indexed[0].items()}
        if any({key: r["label"] for key, r in rows.items()} != gold for rows in indexed[1:]):
            raise ValueError(f"LLM predictions must cover the same labeled test turns for seed {run_seed}")
        same_turns[run_seed] = set.intersection(*(at_risk(rows) for rows in indexed))
        shared_agreements[run_seed] = {
            key for key in same_turns[run_seed]
            if all(rows[key]["llm_label"] == gold[key] for rows in indexed)
        }

    all_runs = [rows for runs in variants.values() for rows in runs.values()]
    validate_cluster_ids(all_runs, cluster_key)
    clusters = sorted({str(row[cluster_key]) for rows in all_runs for row in rows})
    positions = {cluster: i for i, cluster in enumerate(clusters)}
    weights = np.random.default_rng(seed).multinomial(
        len(clusters), np.full(len(clusters), 1.0 / len(clusters)), size=draws
    ).astype(float)

    def percent(num, den):
        return 100 * num / den if den else None

    def average(values):
        available = [v for v in values if v is not None]
        return float(np.mean(available)) if available else None

    output = {}
    agreement_rates = {}
    for name, runs in variants.items():
        per_seed = []
        skipped_runs, fused_runs = [], []
        counts = np.zeros((len(clusters), 4))
        for run_seed in seeds:
            rows = runs[run_seed]
            agree = [r for r in rows if r.get("admitted", False) and r["reference_prediction"] == r["llm_label"]]
            disagree = [r for r in rows if r.get("admitted", False) and r["reference_prediction"] != r["llm_label"]]
            n_ag = sum(r["reference_prediction"] == r["label"] for r in agree)
            n_dis = sum(r["reference_prediction"] == r["label"] for r in disagree)
            h_ag = sum(r["reference_prediction"] == r["label"] != r["prediction"] for r in agree)
            h_dis = sum(r["reference_prediction"] == r["label"] != r["prediction"] for r in disagree)
            b_ag = sum(r["reference_prediction"] != r["label"] == r["prediction"] for r in agree)
            common = [r for r in rows if (str(r["vid"]), int(r["turn_id"])) in same_turns[run_seed]]
            common_harms = [r for r in common if r["prediction"] != r["label"]]
            common_correct = sum(r["llm_label"] == r["label"] for r in common)
            common_agree_harms = sum(r["llm_label"] == r["label"] for r in common_harms)
            for row in agree:
                if row["reference_prediction"] == row["label"]:
                    key = (str(row["vid"]), int(row["turn_id"]))
                    harm = row["prediction"] != row["label"]
                    shared = key in shared_agreements[run_seed]
                    counts[positions[str(row[cluster_key])]] += (1, harm, shared, shared and harm)
            per_seed.append(dict(
                seed=run_seed, n_agree_at_risk=n_ag, n_disagree_at_risk=n_dis,
                agree_harms=h_ag, disagree_harms=h_dis, agree_repairs=b_ag,
                a_pct=percent(n_ag, n_ag + n_dis), share_pct=percent(h_ag, h_ag + h_dis),
                q_agree_pct=percent(h_ag, n_ag), q_disagree_pct=percent(h_dis, n_dis),
                same_turns_count=len(common),
                same_turns_llm_correct=common_correct,
                same_turns_harms=len(common_harms),
                same_turns_agree_harms=common_agree_harms,
                same_turns_a_pct=percent(common_correct, len(common)),
                same_turns_share_pct=percent(common_agree_harms, len(common_harms)),
                same_turns_q_agree_pct=percent(common_agree_harms, common_correct),
                same_turns_q_disagree_pct=percent(
                    len(common_harms) - common_agree_harms, len(common) - common_correct
                ),
                wf1=_wf1([r["label"] for r in rows], [r["prediction"] for r in rows]),
            ))
            fused_runs.append([r["prediction"] for r in rows])
            skipped_runs.append([
                dict(r, prediction=r["prediction"] if r.get("admitted") and r["reference_prediction"] != r["llm_label"]
                     else r["reference_prediction"]) for r in rows
            ])
        totals = {
            key: sum(r[key] for r in per_seed)
            for key in (
                "n_agree_at_risk", "n_disagree_at_risk", "agree_harms", "disagree_harms",
                "agree_repairs", "same_turns_count", "same_turns_llm_correct",
                "same_turns_harms", "same_turns_agree_harms",
            )
        }
        summary = {key: average([r[key] for r in per_seed]) for key in per_seed[0] if key != "seed"}
        n_ag, n_dis = totals["n_agree_at_risk"], totals["n_disagree_at_risk"]
        h_ag, h_dis = totals["agree_harms"], totals["disagree_harms"]
        pooled_rates = dict(
            a_pct=percent(n_ag, n_ag + n_dis),
            share_pct=percent(h_ag, h_ag + h_dis),
            q_agree_pct=percent(h_ag, n_ag),
            q_disagree_pct=percent(h_dis, n_dis),
            same_turns_a_pct=percent(totals["same_turns_llm_correct"], totals["same_turns_count"]),
            same_turns_share_pct=percent(totals["same_turns_agree_harms"], totals["same_turns_harms"]),
            same_turns_q_agree_pct=percent(totals["same_turns_agree_harms"], totals["same_turns_llm_correct"]),
            same_turns_q_disagree_pct=percent(
                totals["same_turns_harms"] - totals["same_turns_agree_harms"],
                totals["same_turns_count"] - totals["same_turns_llm_correct"],
            ),
        )
        summary.update(pooled_rates)
        summary["label_conflict_oracle"] = label_conflict_oracle(
            summary["agree_repairs"], summary["agree_harms"], summary["disagree_harms"]
        )
        for label, alpha in (("skip_minus_default", 0.05), ("skip_minus_default_bonferroni", 0.05 / 9)):
            summary[label] = paired_multiseed_cluster_bootstrap_wf1_diff(
                skipped_runs, fused_runs, cluster_key=cluster_key, n_draws=draws, seed=seed, alpha=alpha
            )
        output[name] = dict(summary=summary, pooled_counts=totals, pooled_rates=pooled_rates, per_seed=per_seed)
        sample_and_point = np.concatenate([counts.sum(axis=0, keepdims=True), weights @ counts])
        denominators = sample_and_point[:, ::2]
        agreement_rates[name] = np.divide(
            100 * sample_and_point[:, 1::2], denominators,
            out=np.full_like(denominators, np.nan), where=denominators > 0,
        )

    for name in variants:
        if name == baseline:
            continue
        differences = agreement_rates[name] - agreement_rates[baseline]
        contrasts = {}
        for i, group in enumerate(("all_admitted_agreements", "shared_agreements")):
            samples = differences[1:, i]
            finite = samples[np.isfinite(samples)]
            contrasts[group] = dict(
                estimate=float(differences[0, i]) if np.isfinite(differences[0, i]) else None,
                ci95=np.percentile(finite, [2.5, 97.5]).tolist() if finite.size else None,
            )
        output[name]["agreement_harm_rate_minus_baseline_pp"] = contrasts

    base = output[baseline]["summary"]
    eligible_baseline = all(value is not None and 0 < value < 100 for value in (base["a_pct"], base["share_pct"]))
    errors = []
    for name, report in output.items():
        summary = report["summary"]
        a, share = summary["a_pct"], summary["share_pct"]
        valid_rates = all(value is not None and 0 < value < 100 for value in (a, share))
        if valid_rates:
            summary["protection_ratio_q_ne_over_q_eq"] = predict_share_from_llm_accuracy([], a, share)[
                "protection_ratio_q_ne_over_q_eq"
            ]
        if name == baseline or not eligible_baseline:
            continue
        if a is not None:
            prediction = predict_share_from_llm_accuracy([a], base["a_pct"], base["share_pct"])["predicted_shares_pct"][0]
            summary["predicted_share_pct"] = prediction
            if share is not None:
                errors.append(abs(prediction - share))
        if 0 < (a or 0) < 100 and base["q_agree_pct"] is not None:
            selection_multiplier = (a / (100 - a)) / (base["a_pct"] / (100 - base["a_pct"]))
            summary["q_agree_drop_to_hold_share_pp"] = base["q_agree_pct"] * (1 - 1 / selection_multiplier)
        if valid_rates:
            delta_share = math.log(share / (100 - share)) - math.log(base["share_pct"] / (100 - base["share_pct"]))
            if delta_share:
                delta_selection = math.log(a / (100 - a)) - math.log(base["a_pct"] / (100 - base["a_pct"]))
                summary["selection_share_of_log_odds_change_pct"] = float(100 * delta_selection / delta_share)
        base_n = base["n_agree_at_risk"] + base["n_disagree_at_risk"]
        new_n = summary["n_agree_at_risk"] + summary["n_disagree_at_risk"]
        if base["agree_harms"] and summary["n_agree_at_risk"]:
            summary["agreement_harm_change_factors"] = dict(
                total=summary["agree_harms"] / base["agree_harms"],
                at_risk_count=new_n / base_n,
                a=(summary["n_agree_at_risk"] / new_n) / (base["n_agree_at_risk"] / base_n),
                q_agree=(summary["agree_harms"] / summary["n_agree_at_risk"])
                / (base["agree_harms"] / base["n_agree_at_risk"]),
            )
    return dict(baseline=baseline, seeds=seeds, share_prediction_mae_pp=average(errors),
                share_prediction_max_error_pp=max(errors, default=None), variants=output)


def odds_and_lambda(rows):
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    base = np.asarray([r["reference_prediction"] for r in rows], dtype=np.int64)
    final = np.asarray([r["prediction"] for r in rows], dtype=np.int64)
    admitted = np.asarray([bool(r.get("admitted", False)) for r in rows], dtype=bool)
    llm = np.asarray([int(r.get("llm_label", -1)) for r in rows], dtype=np.int64)

    agree = admitted & (base == llm)
    disagree = admitted & (base != llm)
    b_ok = base == labels
    b_err = ~b_ok

    st_all = break_even_stats(labels, base, final, admitted)
    st_ag = break_even_stats(labels, base, final, agree)
    st_dis = break_even_stats(labels, base, final, disagree)

    n_ok_all = int(np.sum(admitted & b_ok))
    n_err_all = int(np.sum(admitted & b_err))
    n_ok_ag = int(np.sum(agree & b_ok))
    n_err_ag = int(np.sum(agree & b_err))
    n_ok_dis = int(np.sum(disagree & b_ok))
    n_err_dis = int(np.sum(disagree & b_err))

    a = float(n_ok_ag / n_ok_all) if n_ok_all > 0 else 0.0
    s = float(n_err_ag / n_err_all) if n_err_all > 0 else 0.0
    a_prime = float(np.sum(admitted & b_err & (llm == labels)) / n_err_all) if n_err_all > 0 else 0.0

    lam = float(a / s) if s > 0 else math.inf
    lam_lb = float(a / (1.0 - a_prime)) if a_prime < 1.0 else math.inf
    odds_all = float(n_ok_all / n_err_all) if n_err_all > 0 else math.inf
    odds_ag = float(n_ok_ag / n_err_ag) if n_err_ag > 0 else math.inf
    odds_dis = float(n_ok_dis / n_err_dis) if n_err_dis > 0 else math.inf

    def _rq(st):
        return float(st["repair_rate"] / st["harm_rate"]) if st["harm_rate"] > 0 else math.inf

    return dict(
        all=st_all,
        agree=st_ag,
        disagree=st_dis,
        agree_ref_ok=n_ok_ag,
        agree_ref_err=n_err_ag,
        disagree_ref_ok=n_ok_dis,
        disagree_ref_err=n_err_dis,
        a=a,
        s=s,
        a_prime=a_prime,
        lambda_ratio=lam,
        lambda_lower_bound=lam_lb,
        odds_all=odds_all,
        odds_agree=odds_ag,
        odds_agree_lower_bound=float(odds_all * lam_lb) if math.isfinite(odds_all) and math.isfinite(lam_lb) else math.inf,
        odds_disagree=odds_dis,
        breakeven_odds_all=_rq(st_all),
        breakeven_odds_agree=_rq(st_ag),
        breakeven_odds_disagree=_rq(st_dis),
    )


def better_llm_bounds(rows):
    info = odds_and_lambda(rows)
    n_adm = info["all"]["count"]
    pi = (info["all"]["ref_acc"] / 100.0) if n_adm > 0 else 0.0
    a = info["a"]
    a_prime = info["a_prime"]
    r_eq = info["agree"]["repair_rate"] / 100.0
    q_eq = info["agree"]["harm_rate"] / 100.0
    q_ne = info["disagree"]["harm_rate"] / 100.0

    lb_per_turn = pi * a * q_eq - (1.0 - pi) * (1.0 - a_prime) * r_eq
    denom = a * q_eq + (1.0 - a) * q_ne
    cb_share = float(100.0 * (a * q_eq) / denom) if denom > 0 else 0.0
    dom_lhs = float(q_ne / q_eq) if q_eq > 0 else math.inf
    dom_rhs = float(a / (1.0 - a)) if a < 1.0 else math.inf
    return dict(
        pi=pi,
        a=a,
        a_prime=a_prime,
        r_eq=r_eq,
        q_eq=q_eq,
        q_ne=q_ne,
        net_loss_lower_bound_per_turn=float(lb_per_turn),
        net_loss_lower_bound_per_run=float(n_adm * lb_per_turn),
        lambda_lower_bound=info["lambda_lower_bound"],
        consensus_breaking_share_formula=cb_share,
        harm_ratio_dis_to_agree=dom_lhs,
        dominance_threshold=dom_rhs,
        cb_exceeds_half=(dom_lhs < dom_rhs),
    )


def _has_strict_top(logits_row, cls_idx):
    arr = np.asarray(logits_row, dtype=np.float64)
    val = arr[cls_idx]
    others = np.delete(arr, cls_idx)
    return bool(np.all(val > others))


def breaking_condition_diagnostics(rows, eps=1e-4):
    if not rows or "base_logits" not in rows[0] or "rel_logits" not in rows[0]:
        return None
    correct_agree = [
        r
        for r in rows
        if r.get("admitted", False)
        and r["reference_prediction"] == r.get("llm_label", -1)
        and r["reference_prediction"] == r["label"]
    ]
    n = len(correct_agree)
    rel_lost = 0
    final_flipped = 0
    both_strict_flipped = 0
    for r in correct_agree:
        b = int(r["reference_prediction"])
        b_strict = _has_strict_top(r["base_logits"], b)
        r_strict = _has_strict_top(r["rel_logits"], b)
        if not r_strict:
            rel_lost += 1
        if int(r["prediction"]) != b:
            final_flipped += 1
            if b_strict and r_strict:
                both_strict_flipped += 1

    base_z = torch.tensor([r["base_logits"] for r in rows], dtype=torch.float64)
    rel_z = torch.tensor([r["rel_logits"] for r in rows], dtype=torch.float64)
    eta = torch.tensor([float(r.get("eta", 0.0)) for r in rows], dtype=torch.float64)
    adm = torch.tensor([bool(r.get("admitted", False)) for r in rows], dtype=torch.bool)
    agree = torch.tensor(
        [r["reference_prediction"] == r.get("llm_label", -1) for r in rows],
        dtype=torch.bool,
    )
    eta_cp = consensus_preserving_step(base_z, rel_z, eta, agree, eps=eps)
    cp_z = (1.0 - eta_cp.unsqueeze(-1)) * base_z + eta_cp.unsqueeze(-1) * rel_z
    cp_pred = torch.where(adm, cp_z.argmax(dim=-1), base_z.argmax(dim=-1)).numpy()
    skip_pred = np.asarray(
        [
            r["prediction"]
            if (r.get("admitted", False) and r["reference_prediction"] != r.get("llm_label", -1))
            else r["reference_prediction"]
            for r in rows
        ],
        dtype=np.int64,
    )
    strict_agree_mask = np.asarray(
        [
            bool(r.get("admitted", False))
            and r["reference_prediction"] == r.get("llm_label", -1)
            and _has_strict_top(r["base_logits"], int(r["reference_prediction"]))
            for r in rows
        ],
        dtype=bool,
    )
    matches_skip = bool(
        np.all(cp_pred[strict_agree_mask] == skip_pred[strict_agree_mask])
    ) if strict_agree_mask.any() else True

    return dict(
        correct_agreements=n,
        proposal_lost_strict_lead=rel_lost,
        proposal_lost_strict_lead_pct=float(100.0 * rel_lost / max(n, 1)),
        flipped_after_scaling=final_flipped,
        flipped_after_scaling_pct=float(100.0 * final_flipped / max(n, 1)),
        both_endpoints_strict_flipped=both_strict_flipped,
        consensus_preserving_matches_skip=matches_skip,
    )


def pooled_breaking_condition_diagnostics(runs, eps=1e-4):
    """Pool Proposition 3 lead-loss and post-scaling flip counts across matched seeds."""
    per_seed = [breaking_condition_diagnostics(rows, eps=eps) for rows in runs]
    per_seed = [d for d in per_seed if d is not None]
    if not per_seed:
        return None
    n = sum(d["correct_agreements"] for d in per_seed)
    rel_lost = sum(d["proposal_lost_strict_lead"] for d in per_seed)
    flipped = sum(d["flipped_after_scaling"] for d in per_seed)
    both_flipped = sum(d["both_endpoints_strict_flipped"] for d in per_seed)
    return dict(
        n_seeds=len(per_seed),
        total_correct_agreements=int(n),
        total_proposal_lost_strict_lead=int(rel_lost),
        proposal_lost_strict_lead_pct=float(100.0 * rel_lost / max(n, 1)),
        total_flipped_after_scaling=int(flipped),
        flipped_after_scaling_pct=float(100.0 * flipped / max(n, 1)),
        both_endpoints_strict_flipped=int(both_flipped),
        consensus_preserving_matches_skip=all(d["consensus_preserving_matches_skip"] for d in per_seed),
    )


def forecast_skip_accuracy(val_agree_stats, test_agree_count, test_total_count, test_agree_acc=None):
    p = (
        float(test_agree_acc)
        if test_agree_acc is not None
        else float(val_agree_stats["ref_acc"]) / 100.0
    )
    r = float(val_agree_stats["repair_rate"]) / 100.0
    q = float(val_agree_stats["harm_rate"]) / 100.0
    net_agree = p * q - (1.0 - p) * r
    return dict(
        pred_delta_acc=float(100.0 * (test_agree_count / max(test_total_count, 1)) * net_agree),
        pred_net_per_100_agree=float(100.0 * net_agree),
    )


def cross_corpus_break_even(corpora):
    """Use source validation rates and target test agreement accuracy (Appendix C)."""
    if not corpora:
        raise ValueError("provide at least one corpus with validation and test predictions")
    validation = {name: pooled_break_even_stats(val_runs) for name, (val_runs, _) in corpora.items()}
    comparisons = {}
    for target, (_, test_runs) in corpora.items():
        test = pooled_break_even_stats(test_runs)
        total = sum(map(len, test_runs))
        if not total or not test["total_count"]:
            raise ValueError(f"no admitted test agreements for {target}")
        accuracy = test["ref_acc"]
        observed = 100 * (test["total_harms"] - test["total_repairs"]) / total
        comparisons[target] = dict(test_agreement_accuracy_pct=accuracy, observed_delta_acc=observed, sources={})
        for source, rates in validation.items():
            if not rates["total_count"]:
                raise ValueError(f"no admitted validation agreements for {source}")
            forecast = forecast_skip_accuracy(rates, test["total_count"], total, test_agree_acc=accuracy / 100)
            delta = forecast["pred_delta_acc"]
            comparisons[target]["sources"][source] = dict(
                val_ceiling_pct=rates["ceiling"], forecast_delta_acc=delta,
                sign_correct=(delta > 1e-12) == (observed > 0),
            )
    return comparisons


def weighted_f1_change_terms(labels, before, after, n_classes):
    """First-order full-test W-F1 changes from Eq. 10, in percentage points."""
    support = np.bincount(labels, minlength=n_classes)
    predicted = np.bincount(before, minlength=n_classes)
    correct = labels == before
    tp = np.bincount(labels[correct], minlength=n_classes)
    denom = support + predicted
    share = np.divide(support, denom, out=np.zeros(n_classes), where=denom > 0)
    f1 = np.divide(2 * tp, denom, out=np.zeros(n_classes), where=denom > 0)
    changed = before != after
    repairs = changed & ~correct & (labels == after)
    harms = changed & correct
    wrong_to_wrong = changed & ~correct & (labels != after)
    penalty = share * f1
    reward = share * (2 - f1)
    scale = 100 / len(labels)
    return dict(
        repair_pp=float(scale * (reward[after[repairs]] + penalty[before[repairs]]).sum()),
        harm_pp=float(-scale * (reward[before[harms]] + penalty[after[harms]]).sum()),
        wrong_to_wrong_pp=float(scale * (penalty[before[wrong_to_wrong]] - penalty[after[wrong_to_wrong]]).sum()),
        class_support_share=share.tolist(),
        changed_by_class=(np.bincount(labels[changed], minlength=n_classes)).tolist(),
    )


def validation_check_error_bound(n, theta):
    """Exact binomial error probability Pr[Bin(n, theta) <= floor(n/2)] (Appendix C)."""
    n = int(n)
    theta = float(theta)
    if n <= 0:
        return dict(hoeffding_bound=1.0, exact_prob=1.0, exact_prob_pct=100.0)
    theta_clamped = min(max(theta, 0.0), 1.0)
    exact = sum(
        math.comb(n, k) * (theta_clamped ** k) * ((1.0 - theta_clamped) ** (n - k))
        for k in range(n // 2 + 1)
    )
    hoeffding = math.exp(-2.0 * n * (theta_clamped - 0.5) ** 2) if theta_clamped > 0.5 else 1.0
    return dict(
        hoeffding_bound=float(hoeffding),
        exact_prob=float(exact),
        exact_prob_pct=float(100.0 * exact),
    )


def validation_required_agreements(change_rate, theta, max_error=0.05, max_n=10000):
    """Minimum admitted validation agreements for <= max_error under independent flips (Appendix C).

    Models the number of changed agreements as K ~ Bin(M, change_rate) and, given K = k,
    the wrong-choice probability (counting ties and k = 0 as errors) as Pr[Bin(k, theta) <= floor(k/2)].
    """
    from scipy.stats import binom

    p_chg = float(change_rate)
    theta = float(theta)
    if p_chg <= 0.0 or theta <= 0.5 or max_error <= 0.0:
        return dict(required_agreements=None, error_prob=None, max_error=float(max_error))
    p_chg = min(p_chg, 1.0)
    theta = min(theta, 1.0)
    max_k = min(max_n, int(max_n * p_chg + 8.0 * math.sqrt(max_n * p_chg + 1.0)) + 20)
    ks = np.arange(max_k + 1)
    cond_err = np.empty(max_k + 1, dtype=np.float64)
    cond_err[0] = 1.0
    if max_k > 0:
        cond_err[1:] = binom.cdf(ks[1:] // 2, ks[1:], theta)

    def _mixture_err(m):
        hi = min(m, max_k)
        return float(np.dot(binom.pmf(ks[: hi + 1], m, p_chg), cond_err[: hi + 1]))

    if _mixture_err(max_n) > max_error:
        return dict(required_agreements=None, error_prob=float(_mixture_err(max_n)), max_error=float(max_error))
    lo, hi = 1, max_n
    while lo < hi:
        mid = (lo + hi) // 2
        if _mixture_err(mid) <= max_error:
            hi = mid
        else:
            lo = mid + 1
    while lo > 1 and _mixture_err(lo - 1) <= max_error:
        lo -= 1
    return dict(
        required_agreements=int(lo),
        error_prob=float(_mixture_err(lo)),
        max_error=float(max_error),
    )


def midpoint_decomposition(agree_stats, disagree_stats):
    p_a = agree_stats["ref_acc"] / 100.0
    r_a = agree_stats["repair_rate"] / 100.0
    q_a = agree_stats["harm_rate"] / 100.0
    p_d = disagree_stats["ref_acc"] / 100.0
    r_d = disagree_stats["repair_rate"] / 100.0
    q_d = disagree_stats["harm_rate"] / 100.0

    u_a = (1.0 - p_a) * r_a - p_a * q_a
    u_d = (1.0 - p_d) * r_d - p_d * q_d
    gap = u_d - u_a

    p_bar = 0.5 * (p_a + p_d)
    r_bar = 0.5 * (r_a + r_d)
    q_bar = 0.5 * (q_a + q_d)
    acc_term = -(p_d - p_a) * (r_bar + q_bar)
    rate_term = (1.0 - p_bar) * (r_d - r_a) - p_bar * (q_d - q_a)
    share = float(100.0 * acc_term / gap) if abs(gap) > 1e-12 else 0.0
    cf_agree_net_100 = float(100.0 * ((1.0 - p_d) * r_a - p_d * q_a))
    return dict(
        utility_gap=float(100.0 * gap),
        initial_accuracy_term=float(100.0 * acc_term),
        rate_term=float(100.0 * rate_term),
        initial_accuracy_share_pct=share,
        counterfactual_agree_net_per_100=cf_agree_net_100,
    )


def four_quadrant_outcomes(rows):
    groups = {}
    for name in ("reference", "llm", "neither"):
        groups[name] = dict(count=0, reference=0, llm=0, other_correct=0, other_wrong=0)
    for r in rows:
        if not r.get("admitted", False):
            continue
        b = int(r["reference_prediction"])
        l = int(r.get("llm_label", -1))
        if b == l:
            continue
        y = int(r["label"])
        f = int(r["prediction"])
        if b == y:
            g = groups["reference"]
        elif l == y:
            g = groups["llm"]
        else:
            g = groups["neither"]
        g["count"] += 1
        if f == b:
            g["reference"] += 1
        elif f == l:
            g["llm"] += 1
        elif f == y:
            g["other_correct"] += 1
        else:
            g["other_wrong"] += 1
    return groups


def disagreement_selection_diagnostics(rows):
    """Quantify selection share of disagreement repairs and two-label oracle accuracy gain."""
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    base = np.asarray([r["reference_prediction"] for r in rows], dtype=np.int64)
    final = np.asarray([r["prediction"] for r in rows], dtype=np.int64)
    admitted = np.asarray([bool(r.get("admitted", False)) for r in rows], dtype=bool)
    llm = np.asarray([int(r.get("llm_label", -1)) for r in rows], dtype=np.int64)

    disagree = admitted & (base != llm)
    repairs_mask = disagree & (base != labels) & (final == labels)
    adopts_llm = repairs_mask & (final == llm)
    n_repairs = int(repairs_mask.sum())
    n_adopts = int(adopts_llm.sum())

    oracle_pred = np.where(disagree & (llm == labels), llm, base)
    skip_pred = np.where(disagree, final, base)
    ref_acc = float(100.0 * accuracy_score(labels, base))
    oracle_acc = float(100.0 * accuracy_score(labels, oracle_pred))
    skip_acc = float(100.0 * accuracy_score(labels, skip_pred))

    return dict(
        disagreement_repairs=n_repairs,
        repairs_adopting_llm=n_adopts,
        repairs_adopting_llm_pct=float(100.0 * n_adopts / n_repairs) if n_repairs > 0 else 0.0,
        two_label_oracle_gain_acc=oracle_acc - ref_acc,
        ecra_dis_gain_acc=skip_acc - ref_acc,
    )


def pooled_disagreement_selection_diagnostics(runs):
    """Pool disagreement repair adoption counts and average oracle accuracy gains across seeds."""
    per_seed = [disagreement_selection_diagnostics(rows) for rows in runs if rows]
    if not per_seed:
        return None
    tot_rep = sum(d["disagreement_repairs"] for d in per_seed)
    tot_adopt = sum(d["repairs_adopting_llm"] for d in per_seed)
    return dict(
        n_seeds=len(per_seed),
        total_disagreement_repairs=int(tot_rep),
        total_repairs_adopting_llm=int(tot_adopt),
        repairs_adopting_llm_pct=float(100.0 * tot_adopt / tot_rep) if tot_rep > 0 else 0.0,
        two_label_oracle_gain_acc=float(np.mean([d["two_label_oracle_gain_acc"] for d in per_seed])),
        ecra_dis_gain_acc=float(np.mean([d["ecra_dis_gain_acc"] for d in per_seed])),
    )


def value_of_agreement(n_agree_by_bin, n_disagree_by_bin):
    voa = 0.0
    for a, d in zip(n_agree_by_bin, n_disagree_by_bin):
        if a * d < 0:
            voa += min(abs(a), abs(d))
    return float(voa)


def margin_quartile_analysis(rows, cutpoints=None, min_cell=5):
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    base = np.asarray([r["reference_prediction"] for r in rows], dtype=np.int64)
    final = np.asarray([r["prediction"] for r in rows], dtype=np.int64)
    admitted = np.asarray([bool(r.get("admitted", False)) for r in rows], dtype=bool)
    llm = np.asarray([int(r.get("llm_label", -1)) for r in rows], dtype=np.int64)
    margin = np.asarray([float(r.get("reference_margin", 0.0)) for r in rows], dtype=np.float64)

    adm_idx = np.flatnonzero(admitted)
    if adm_idx.size < 4:
        return dict(
            quartiles=[],
            voa=0.0,
            cutpoints=[],
            standardized_margin=None,
            standardized_joint=None,
        )

    if cutpoints is None:
        cutpoints = np.quantile(margin[adm_idx], [0.25, 0.50, 0.75]).tolist()

    bins = np.digitize(margin, cutpoints)
    util = (final == labels).astype(np.int64) - (base == labels).astype(np.int64)
    agree = admitted & (base == llm)
    disagree = admitted & (base != llm)

    n_a_list, n_d_list, q_rows = [], [], []
    m_num, m_den = 0.0, 0.0
    for q in range(4):
        ma = agree & (bins == q)
        md = disagree & (bins == q)
        na = int(util[ma].sum())
        nd = int(util[md].sum())
        ca = int(ma.sum())
        cd = int(md.sum())
        n_a_list.append(na)
        n_d_list.append(nd)
        a_rate = float(100.0 * na / ca) if ca > 0 else 0.0
        d_rate = float(100.0 * nd / cd) if cd > 0 else 0.0
        if ca > 0 and cd > 0:
            w = ca + cd
            m_num += w * (d_rate - a_rate)
            m_den += w
        q_rows.append(
            dict(
                quartile=f"Q{q + 1}",
                total_count=ca + cd,
                share_of_admitted_pct=float(100.0 * (ca + cd) / float(admitted.sum())) if admitted.any() else 0.0,
                agree_count=ca,
                disagree_count=cd,
                agree_net=na,
                disagree_net=nd,
                combined_net=na + nd,
                agree_net_per_100=a_rate,
                disagree_net_per_100=d_rate,
                dis_minus_agree_net_per_100=d_rate - a_rate,
            )
        )

    total_adm = float(admitted.sum())
    std_margin = (
        dict(
            dis_minus_agree_net_per_100=float(m_num / m_den),
            overlap_pct=float(100.0 * m_den / total_adm),
        )
        if m_den > 0
        else None
    )

    j_num, j_den = 0.0, 0.0
    for cls in np.unique(base[admitted]):
        for q in range(4):
            ma = agree & (bins == q) & (base == cls)
            md = disagree & (bins == q) & (base == cls)
            ca, cd = int(ma.sum()), int(md.sum())
            if ca >= min_cell and cd >= min_cell:
                w = ca + cd
                j_num += w * (100.0 * util[md].mean() - 100.0 * util[ma].mean())
                j_den += w
    std_joint = (
        dict(
            dis_minus_agree_net_per_100=float(j_num / j_den),
            overlap_pct=float(100.0 * j_den / total_adm),
        )
        if j_den > 0
        else None
    )

    return dict(
        quartiles=q_rows,
        voa=value_of_agreement(n_a_list, n_d_list),
        cutpoints=list(cutpoints),
        standardized_margin=std_margin,
        standardized_joint=std_joint,
    )


def pooled_margin_quartile_analysis(runs, cutpoints, cluster_key="vid", draws=10000, seed=42, min_cell=5):
    """Compute Figure 6 and Table 12 quartile counts and contrasts with validation cuts and cluster resampling."""
    if not runs or len(runs) != len(cutpoints):
        raise ValueError("runs and cutpoints must be non-empty and match in length")
    validate_cluster_ids(runs, cluster_key)
    clusters = sorted({str(row[cluster_key]) for rows in runs for row in rows})
    cluster_indices = {key: i for i, key in enumerate(clusters)}
    classes = sorted({row["reference_prediction"] for rows in runs for row in rows})
    class_indices = {key: i for i, key in enumerate(classes)}
    # Axes after cluster: quartile, reference class, agreement status, (count, net utility).
    shape = (len(clusters), 4, len(classes), 2, 2)
    pooled = np.zeros(shape)
    joint_cells = np.ones(shape[1:3], dtype=bool)
    for rows, cuts in zip(runs, cutpoints):
        admitted = [row for row in rows if row.get("admitted", False)]
        bins = np.digitize([row["reference_margin"] for row in admitted], cuts)
        stats = np.zeros(shape)
        for row, q in zip(admitted, bins):
            base = row["reference_prediction"]
            differs = int(base != row["llm_label"])
            utility = int(row["prediction"] == row["label"]) - int(base == row["label"])
            stats[cluster_indices[str(row[cluster_key])], q, class_indices[base], differs] += (1, utility)
        joint_cells &= (stats[..., 0].sum(axis=0) >= min_cell).all(axis=-1)
        pooled += stats

    resamples = np.random.default_rng(seed).multinomial(
        len(clusters), np.full(len(clusters), 1.0 / len(clusters)), size=draws
    )
    weights = np.vstack([np.ones(len(clusters)), resamples])
    totals = (weights @ pooled.reshape(len(clusters), -1)).reshape(-1, *shape[1:])
    by_quartile = totals.sum(axis=2)
    counts, nets = by_quartile[..., 0], by_quartile[..., 1]
    joint_counts, joint_nets = totals[..., 0], totals[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = 100.0 * nets / counts
        joint_rates = 100.0 * joint_nets / joint_counts

    def standardize(cell_counts, cell_rates, eligible, axis):
        included = eligible & (cell_counts > 0).all(axis=-1)
        sizes = np.where(included, cell_counts.sum(axis=-1), 0.0)
        gap = np.where(included, cell_rates[..., 1] - cell_rates[..., 0], 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (gap * sizes).sum(axis=axis) / sizes.sum(axis=axis)

    joint_by_quartile = standardize(joint_counts, joint_rates, joint_cells, axis=-1)
    overall_joint = standardize(joint_counts, joint_rates, joint_cells, axis=(-1, -2))
    overall_margin = standardize(counts, rates, True, axis=-1)
    unstd_counts = counts.sum(axis=1)
    unstd_nets = nets.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        unstd_rates = 100.0 * unstd_nets / unstd_counts
        unstd_gap = unstd_rates[:, 1] - unstd_rates[:, 0]
    voa = np.maximum(nets, 0).sum(axis=-1) - np.maximum(nets.sum(axis=-1), 0)

    total_adm_point = float(joint_counts[0].sum())
    joint_overlap_pct = (
        float(100.0 * joint_counts[0][joint_cells].sum() / total_adm_point)
        if total_adm_point > 0
        else 0.0
    )
    ag_net_all = float(nets[0, :, 0].sum())
    ag_net_q12 = float(nets[0, :2, 0].sum())
    dis_net_all = float(nets[0, :, 1].sum())
    dis_net_q12 = float(nets[0, :2, 1].sum())
    q12_ag_loss_share = float(100.0 * (-ag_net_q12) / (-ag_net_all)) if ag_net_all < 0 else None
    q12_dis_gain_share = float(100.0 * dis_net_q12 / dis_net_all) if dis_net_all > 0 else None

    def estimate(samples):
        boot = samples[1:][np.isfinite(samples[1:])]
        return dict(
            estimate=float(samples[0]) if np.isfinite(samples[0]) else None,
            ci95=np.percentile(boot, [2.5, 97.5]).tolist() if boot.size else None,
        )

    return dict(
        cutpoints=cutpoints,
        quartiles=[dict(
            quartile=f"Q{i + 1}",
            total_count_per_run=float((counts[0, i, 0] + counts[0, i, 1]) / len(runs)),
            share_of_admitted_pct=(
                float(100.0 * (counts[0, i, 0] + counts[0, i, 1]) / total_adm_point)
                if total_adm_point > 0
                else 0.0
            ),
            agree_count_per_run=float(counts[0, i, 0] / len(runs)),
            disagree_count_per_run=float(counts[0, i, 1] / len(runs)),
            agree_net_per_run=float(nets[0, i, 0] / len(runs)),
            disagree_net_per_run=float(nets[0, i, 1] / len(runs)),
            agree_net_per_100=estimate(rates[:, i, 0]),
            disagree_net_per_100=estimate(rates[:, i, 1]),
            dis_minus_agree_net_per_100=estimate(rates[:, i, 1] - rates[:, i, 0]),
            standardized_joint=estimate(joint_by_quartile[:, i]),
            combined_net_per_run=estimate(nets[:, i, :].sum(axis=-1) / len(runs)),
            voa_per_run=estimate(voa[:, i] / len(runs)),
        ) for i in range(4)],
        unstandardized_dis_minus_agree=estimate(unstd_gap),
        standardized_margin=estimate(overall_margin),
        standardized_joint=estimate(overall_joint),
        standardized_joint_share_of_unstandardized_pct=(
            float(100.0 * overall_joint[0] / unstd_gap[0])
            if np.isfinite(overall_joint[0]) and np.isfinite(unstd_gap[0]) and abs(unstd_gap[0]) > 1e-12
            else None
        ),
        joint_overlap_pct=joint_overlap_pct,
        q1_q2_share_of_agree_net_loss_pct=q12_ag_loss_share,
        q1_q2_share_of_disagree_net_gain_pct=q12_dis_gain_share,
        voa_per_run=estimate(voa.sum(axis=-1) / len(runs)),
    )


def _llm_log_prior(rows, n_classes):
    log_llm = np.zeros((len(rows), n_classes), dtype=np.float64)
    for i, r in enumerate(rows):
        if "llm_prior" in r and r["llm_prior"] is not None:
            prior = np.clip(np.asarray(r["llm_prior"], dtype=np.float64), 1e-12, 1.0)
            log_llm[i] = np.log(prior)
        else:
            g = max(float(r.get("gamma", 0.5)), 1.0 / max(n_classes, 1) + 1e-6)
            other = (1.0 - g) / max(n_classes - 1, 1)
            log_llm[i] = math.log(max(other, 1e-12))
            lbl = int(r.get("llm_label", -1))
            if 0 <= lbl < n_classes:
                log_llm[i, lbl] = math.log(max(g, 1e-12))
    return log_llm


def _base_logit_matrix(rows):
    if "base_logits" in rows[0] and rows[0]["base_logits"] is not None:
        return np.asarray([r["base_logits"] for r in rows], dtype=np.float64)
    if "base_probs" in rows[0] and rows[0]["base_probs"] is not None:
        return np.log(np.clip(np.asarray([r["base_probs"] for r in rows], dtype=np.float64), 1e-12, 1.0))
    return None


def _step_replay_metrics(labels, base_preds, base_z, rel_z, admitted, step_eta):
    comb = (1.0 - step_eta[:, None]) * base_z + step_eta[:, None] * rel_z
    preds = np.where(admitted, comb.argmax(axis=-1), base_preds)
    st = break_even_stats(labels, base_preds, preds, admitted)
    return dict(
        weighted_f1=_wf1(labels, preds),
        macro_f1=_mf1(labels, preds),
        accuracy=float(100.0 * accuracy_score(labels, preds)),
        repairs=st["repairs"],
        harms=st["harms"],
        net_per_100_all=float(100.0 * (st["repairs"] - st["harms"]) / max(len(labels), 1)),
    )


def replay_policies(rows, val_rows=None, kappa_grid=None, kappa=None, eps=1e-4, shuffle_seed=42,
                    return_predictions=False):
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    base = np.asarray([r["reference_prediction"] for r in rows], dtype=np.int64)
    final = np.asarray([r["prediction"] for r in rows], dtype=np.int64)
    admitted = np.asarray([bool(r.get("admitted", False)) for r in rows], dtype=bool)
    llm = np.asarray([int(r.get("llm_label", -1)) for r in rows], dtype=np.int64)
    margin = np.asarray([float(r.get("reference_margin", 0.0)) for r in rows], dtype=np.float64)

    ref_wf1, ref_mf1 = _wf1(labels, base), _mf1(labels, base)
    direct_llm = np.where(admitted & (llm >= 0), llm, base)
    def_wf1, def_mf1 = _wf1(labels, final), _mf1(labels, final)

    disagree = admitted & (base != llm)
    skip_preds = np.where(disagree, final, base)

    third_class_fb = np.where(
        disagree & ((final == base) | (final == llm)), final, base
    )

    k_keep = int(disagree.sum())
    skip_margin_preds = base.copy()
    chosen_margin_mask = np.zeros(len(rows), dtype=bool)
    if k_keep > 0 and admitted.any():
        adm_idx = np.flatnonzero(admitted)
        order = adm_idx[np.argsort(margin[adm_idx], kind="stable")]
        chosen = order[: min(k_keep, len(order))]
        skip_margin_preds[chosen] = final[chosen]
        chosen_margin_mask[chosen] = True
    skipped_margin_mask = admitted & ~chosen_margin_mask
    margin_undone_repairs = int(np.sum(skipped_margin_mask & (base != labels) & (final == labels)))
    margin_undone_harms = int(np.sum(skipped_margin_mask & (base == labels) & (final != labels)))
    margin_repairs_kept = int(np.sum(chosen_margin_mask & (base != labels) & (final == labels)))
    margin_harms_kept = int(np.sum(chosen_margin_mask & (base == labels) & (final != labels)))

    results = dict(
        reference_only=dict(
            weighted_f1=ref_wf1,
            macro_f1=ref_mf1,
            accuracy=float(100.0 * accuracy_score(labels, base)),
        ),
        direct_llm=dict(
            weighted_f1=_wf1(labels, direct_llm),
            macro_f1=_mf1(labels, direct_llm),
            accuracy=float(100.0 * accuracy_score(labels, direct_llm)),
        ),
        default_ecra=dict(
            weighted_f1=def_wf1,
            macro_f1=def_mf1,
            accuracy=float(100.0 * accuracy_score(labels, final)),
            coverage=float(100.0 * admitted.mean()),
        ),
        skip_high_margins=dict(
            weighted_f1=_wf1(labels, skip_margin_preds),
            macro_f1=_mf1(labels, skip_margin_preds),
            accuracy=float(100.0 * accuracy_score(labels, skip_margin_preds)),
            undone_repairs=margin_undone_repairs,
            undone_harms=margin_undone_harms,
            repairs_kept=margin_repairs_kept,
            harms_kept=margin_harms_kept,
        ),
        skip_agreements=dict(
            weighted_f1=_wf1(labels, skip_preds),
            macro_f1=_mf1(labels, skip_preds),
            accuracy=float(100.0 * accuracy_score(labels, skip_preds)),
            coverage=float(100.0 * disagree.mean()),
        ),
        third_class_fallback=dict(
            weighted_f1=_wf1(labels, third_class_fb),
            macro_f1=_mf1(labels, third_class_fb),
            accuracy=float(100.0 * accuracy_score(labels, third_class_fb)),
        ),
    )
    if return_predictions:
        for name, preds in (
            ("skip_high_margins", skip_margin_preds), ("skip_agreements", skip_preds),
            ("third_class_fallback", third_class_fb),
        ):
            results[name]["predictions"] = preds.tolist()

    log_base = _base_logit_matrix(rows)
    if log_base is not None:
        n_classes = log_base.shape[-1]
        log_llm = _llm_log_prior(rows, n_classes)
        if kappa_grid is None:
            kappa_grid = np.linspace(0.0, 1.0, 21)

        if kappa is not None:
            best_k, selected_on = float(kappa), "fixed"
        elif val_rows is not None and _base_logit_matrix(val_rows) is not None:
            v_labels = np.asarray([r["label"] for r in val_rows], dtype=np.int64)
            v_base = np.asarray([r["reference_prediction"] for r in val_rows], dtype=np.int64)
            v_adm = np.asarray([bool(r.get("admitted", False)) for r in val_rows], dtype=bool)
            v_log_base = _base_logit_matrix(val_rows)
            v_log_llm = _llm_log_prior(val_rows, v_log_base.shape[-1])
            best_k, best_v = 0.0, -1.0
            for k in kappa_grid:
                comb_v = (1.0 - k) * v_log_base + k * v_log_llm
                pred_v = np.where(v_adm, comb_v.argmax(axis=-1), v_base)
                sc_v = _wf1(v_labels, pred_v)
                if sc_v > best_v:
                    best_k, best_v = float(k), sc_v
            selected_on = "validation"
        else:
            best_k, selected_on = 0.5, "fixed_default"

        comb_te = (1.0 - best_k) * log_base + best_k * log_llm
        pred_te = np.where(admitted, comb_te.argmax(axis=-1), base)
        results["logit_interpolation"] = dict(
            kappa=best_k,
            kappa_selected_on=selected_on,
            weighted_f1=_wf1(labels, pred_te),
            macro_f1=_mf1(labels, pred_te),
            accuracy=float(100.0 * accuracy_score(labels, pred_te)),
        )

    if (
        "base_logits" in rows[0]
        and rows[0]["base_logits"] is not None
        and "rel_logits" in rows[0]
        and rows[0]["rel_logits"] is not None
    ):
        base_z = np.asarray([r["base_logits"] for r in rows], dtype=np.float64)
        rel_z = np.asarray([r["rel_logits"] for r in rows], dtype=np.float64)
        eta = np.asarray([float(r.get("eta", 0.0)) for r in rows], dtype=np.float64)
        xi = np.asarray([float(r.get("xi", 0.0)) for r in rows], dtype=np.float64)
        tau = np.asarray([float(r.get("tau", 0.0)) for r in rows], dtype=np.float64)
        ell = np.asarray([float(r.get("proposal_distance", 0.0)) for r in rows], dtype=np.float64)
        agree = base == llm

        eta_cp = consensus_preserving_step(
            torch.tensor(base_z),
            torch.tensor(rel_z),
            torch.tensor(eta),
            torch.tensor(agree),
            eps=eps,
        ).numpy()
        results["consensus_preserving"] = _step_replay_metrics(
            labels, base, base_z, rel_z, admitted, eta_cp
        )

        if admitted.any():
            step_replays = dict()
            step_replays["no_trust_scaling"] = _step_replay_metrics(
                labels, base, base_z, rel_z, admitted, xi
            )
            denom_l = float(ell[admitted].sum())
            c_s = float((eta[admitted] * ell[admitted]).sum() / denom_l) if denom_l > 0 else 0.0
            step_replays["matched_step"] = dict(
                constant_c=c_s,
                **_step_replay_metrics(
                    labels, base, base_z, rel_z, admitted, np.full_like(eta, c_s)
                ),
            )
            if val_rows is not None and any(bool(r.get("admitted", False)) for r in val_rows):
                v_adm = np.asarray([bool(r.get("admitted", False)) for r in val_rows], dtype=bool)
                v_eta = np.asarray([float(r.get("eta", 0.0)) for r in val_rows], dtype=np.float64)
                v_ell = np.asarray([float(r.get("proposal_distance", 0.0)) for r in val_rows], dtype=np.float64)
                v_den = float(v_ell[v_adm].sum())
                c_val = float((v_eta[v_adm] * v_ell[v_adm]).sum() / v_den) if v_den > 0 else 0.0
                step_replays["validation_step"] = dict(
                    constant_c=c_val,
                    **_step_replay_metrics(
                        labels, base, base_z, rel_z, admitted, np.full_like(eta, c_val)
                    ),
                )
            denom_tl = float((xi[admitted] * ell[admitted]).sum())
            tau_bar = (
                float((tau[admitted] * xi[admitted] * ell[admitted]).sum() / denom_tl)
                if denom_tl > 0
                else 0.0
            )
            step_replays["fixed_trust"] = dict(
                mean_tau=tau_bar,
                **_step_replay_metrics(
                    labels, base, base_z, rel_z, admitted, tau_bar * xi
                ),
            )
            rng = np.random.RandomState(shuffle_seed)
            adm_idx = np.flatnonzero(admitted)
            shuf_wf1, shuf_rep, shuf_harm = [], [], []
            for _ in range(10):
                tau_shuf = tau.copy()
                tau_shuf[adm_idx] = rng.permutation(tau[adm_idx])
                res_s = _step_replay_metrics(
                    labels, base, base_z, rel_z, admitted, tau_shuf * xi
                )
                shuf_wf1.append(res_s["weighted_f1"])
                shuf_rep.append(res_s["repairs"])
                shuf_harm.append(res_s["harms"])
            step_replays["shuffled_trust"] = dict(
                weighted_f1=float(np.mean(shuf_wf1)),
                repairs=float(np.mean(shuf_rep)),
                harms=float(np.mean(shuf_harm)),
            )
            results["step_size_replays"] = step_replays

    n_adm = int(admitted.sum())
    if n_adm > 0:
        agree_frac = float((admitted & (base == llm)).sum() / n_adm)
        results["random_skip_expected"] = dict(
            expected_harms_avoided_pct=100.0 * agree_frac,
            expected_repairs_kept_pct=100.0 * (1.0 - agree_frac),
        )

    return results


def _fit_platt_per_class(train_rows, pred_key, prob_key, target_fn):
    models = {}
    for cls in sorted({int(r[pred_key]) for r in train_rows}):
        sub = [r for r in train_rows if int(r[pred_key]) == cls]
        x = _safe_logit([float(r.get(prob_key, 0.5)) for r in sub]).reshape(-1, 1)
        y = np.asarray([int(target_fn(r)) for r in sub], dtype=np.int64)
        if len(np.unique(y)) < 2:
            models[cls] = float(y.mean()) if y.size else 0.5
        else:
            lr = LogisticRegression(C=1.0, max_iter=500)
            lr.fit(x, y)
            models[cls] = lr
    global_y = np.asarray([int(target_fn(r)) for r in train_rows], dtype=np.int64)
    models["_default"] = float(global_y.mean()) if global_y.size else 0.5
    return models


def _apply_platt_per_class(rows, models, pred_key, prob_key):
    out = np.empty(len(rows), dtype=np.float64)
    for i, r in enumerate(rows):
        cls = int(r[pred_key])
        m = models.get(cls, models["_default"])
        if isinstance(m, float):
            out[i] = m
        else:
            x = _safe_logit([float(r.get(prob_key, 0.5))]).reshape(-1, 1)
            out[i] = float(m.predict_proba(x)[0, 1])
    return out


def _gate_features(rows, level="c", platt_ref=None, platt_llm=None):
    margin = np.asarray([float(r.get("reference_margin", 0.0)) for r in rows], dtype=np.float64)
    max_p = np.asarray([float(r.get("reference_max_prob", 0.0)) for r in rows], dtype=np.float64)
    ent = np.asarray([float(r.get("reference_entropy", 0.0)) for r in rows], dtype=np.float64)
    gamma = np.asarray([float(r.get("gamma", 0.0)) for r in rows], dtype=np.float64)
    rho = np.asarray([float(r.get("rho", 0.0)) for r in rows], dtype=np.float64)
    agree = np.asarray(
        [
            1.0
            if (bool(r["agreement"]) if "agreement" in r else (r.get("reference_prediction") == r.get("llm_label")))
            else 0.0
            for r in rows
        ],
        dtype=np.float64,
    )

    if level == "a":
        return np.column_stack([margin, max_p, ent])
    if level == "b":
        return np.column_stack([margin, max_p, ent, gamma, rho])
    if level == "c":
        return np.column_stack([margin, max_p, ent, gamma, rho, agree])
    if level == "b+":
        tau = np.asarray([float(r.get("tau", 0.0)) for r in rows], dtype=np.float64)
        ref_cal = _apply_platt_per_class(rows, platt_ref, "reference_prediction", "reference_max_prob")
        llm_cal = _apply_platt_per_class(rows, platt_llm, "llm_label", "gamma")
        quad = [margin, ent, gamma, rho]
        squares = [q * q for q in quad]
        prods = [quad[i] * quad[j] for i in range(4) for j in range(i + 1, 4)]
        return np.column_stack(
            [margin, max_p, ent, gamma, rho, ref_cal, llm_cal, tau] + squares + prods
        )
    if level == "full":
        base_p = np.asarray([r["base_probs"] for r in rows], dtype=np.float64)
        n_c = base_p.shape[-1]
        if "rel_probs" in rows[0] and rows[0]["rel_probs"] is not None:
            rel_p = np.asarray([r["rel_probs"] for r in rows], dtype=np.float64)
        elif "rel_logits" in rows[0] and rows[0]["rel_logits"] is not None:
            rl = np.asarray([r["rel_logits"] for r in rows], dtype=np.float64)
            rl = rl - rl.max(axis=-1, keepdims=True)
            rel_p = np.exp(rl) / np.exp(rl).sum(axis=-1, keepdims=True)
        else:
            rel_p = base_p
        if "llm_prior" in rows[0] and rows[0]["llm_prior"] is not None:
            llm_p = np.asarray([r["llm_prior"] for r in rows], dtype=np.float64)
        else:
            llm_p = np.exp(_llm_log_prior(rows, n_c))
        eta = np.asarray([float(r.get("eta", 0.0)) for r in rows], dtype=np.float64)
        pnorm = np.asarray([float(r.get("proposal_distance", 0.0)) for r in rows], dtype=np.float64)
        return np.column_stack([base_p, rel_p, llm_p, agree, margin, gamma, rho, eta, pnorm])
    raise ValueError(f"Unknown gate level: {level}")


def _train_gelu_mlp(X_tr, y_tr, out_dim, X_val=None, y_val=None, hidden=(32,), dropout=0.0, seed=42, epochs=30, batch_size=64, lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    layers = []
    in_dim = X_tr.shape[1]
    for h in hidden:
        layers.append(nn.Linear(in_dim, h))
        layers.append(nn.GELU())
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        in_dim = h
    layers.append(nn.Linear(in_dim, out_dim))
    net = nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss() if out_dim > 1 else nn.BCEWithLogitsLoss()

    x_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long if out_dim > 1 else torch.float32)
    has_val = X_val is not None and len(X_val) > 0
    if has_val:
        x_va_t = torch.tensor(X_val, dtype=torch.float32)
        y_va_t = torch.tensor(y_val, dtype=torch.long if out_dim > 1 else torch.float32)

    best_loss = math.inf
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    n = len(X_tr)
    for _ in range(epochs):
        net.train()
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            xb, yb = x_tr_t[idx], y_tr_t[idx]
            logits = net(xb)
            if out_dim == 1:
                logits = logits.squeeze(-1)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if has_val:
            net.eval()
            with torch.no_grad():
                vl = net(x_va_t)
                if out_dim == 1:
                    vl = vl.squeeze(-1)
                val_loss = float(loss_fn(vl, y_va_t))
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return net


def _utility_targets(rows):
    return np.asarray(
        [
            int(r["prediction"] == r["label"]) - int(r["reference_prediction"] == r["label"]) + 1
            for r in rows
        ],
        dtype=np.int64,
    )


def fit_and_eval_learned_gate(
    train_rows,
    test_rows,
    val_rows=None,
    level="c",
    seed=42,
    tune_threshold=None,
    epochs=30,
    batch_size=64,
    lr=1e-3,
    return_predictions=False,
):
    tr_adm = [r for r in train_rows if r.get("admitted", False)]
    te_adm_mask = np.asarray([bool(r.get("admitted", False)) for r in test_rows], dtype=bool)
    y_te = np.asarray([r["label"] for r in test_rows], dtype=np.int64)
    b_te = np.asarray([r["reference_prediction"] for r in test_rows], dtype=np.int64)
    f_te = np.asarray([r["prediction"] for r in test_rows], dtype=np.int64)

    if tune_threshold is None:
        tune_threshold = level in ("a", "b", "b+", "c") and val_rows is not None

    if len(tr_adm) < 5 or not te_adm_mask.any():
        res = dict(
            weighted_f1=_wf1(y_te, f_te),
            macro_f1=_mf1(y_te, f_te),
            coverage=float(100.0 * te_adm_mask.mean()),
            threshold=0.0,
            feature_dim=0,
        )
        if return_predictions:
            res["predictions"] = f_te.tolist()
        return res

    platt_ref, platt_llm = None, None
    if level == "b+":
        platt_ref = _fit_platt_per_class(
            tr_adm, "reference_prediction", "reference_max_prob", lambda r: r["reference_prediction"] == r["label"]
        )
        platt_llm = _fit_platt_per_class(
            tr_adm, "llm_label", "gamma", lambda r: r["llm_label"] == r["label"]
        )

    X_tr_raw = _gate_features(tr_adm, level=level, platt_ref=platt_ref, platt_llm=platt_llm)
    y_tr = _utility_targets(tr_adm)
    X_te_raw = _gate_features(test_rows, level=level, platt_ref=platt_ref, platt_llm=platt_llm)

    if val_rows is not None:
        va_adm = [r for r in val_rows if r.get("admitted", False)]
        va_adm_mask = np.asarray([bool(r.get("admitted", False)) for r in val_rows], dtype=bool)
        X_va_all_raw = _gate_features(val_rows, level=level, platt_ref=platt_ref, platt_llm=platt_llm)
        X_tr, X_te, X_va_all = _standardize(X_tr_raw, X_te_raw, X_va_all_raw)
        X_va_sub = X_va_all[va_adm_mask] if va_adm_mask.any() else None
        y_va_sub = _utility_targets(va_adm) if va_adm else None
    else:
        X_tr, X_te = _standardize(X_tr_raw, X_te_raw)
        X_va_all, X_va_sub, y_va_sub = None, None, None

    hidden = (64, 32) if level == "b+" else (32,)
    dropout = 0.1 if level == "b+" else 0.0
    net = _train_gelu_mlp(
        X_tr,
        y_tr,
        out_dim=3,
        X_val=X_va_sub,
        y_val=y_va_sub,
        hidden=hidden,
        dropout=dropout,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
    )

    def _margin_score(X):
        with torch.no_grad():
            probs = torch.softmax(net(torch.tensor(X, dtype=torch.float32)), dim=-1).numpy()
        return probs[:, 2] - probs[:, 0]

    theta = 0.0
    if tune_threshold and val_rows is not None and va_adm_mask.any():
        v_scores = _margin_score(X_va_all)
        y_va = np.asarray([r["label"] for r in val_rows], dtype=np.int64)
        b_va = np.asarray([r["reference_prediction"] for r in val_rows], dtype=np.int64)
        f_va = np.asarray([r["prediction"] for r in val_rows], dtype=np.int64)
        grid = np.linspace(-0.5, 0.5, 101)
        best_sc = -1.0
        for th in grid:
            upd = va_adm_mask & (v_scores > th)
            sc = _wf1(y_va, np.where(upd, f_va, b_va))
            if sc > best_sc:
                best_sc = sc
                theta = float(th)

    te_scores = _margin_score(X_te)
    update = te_adm_mask & (te_scores > theta)
    preds = np.where(update, f_te, b_te)
    res = dict(
        weighted_f1=_wf1(y_te, preds),
        macro_f1=_mf1(y_te, preds),
        coverage=float(100.0 * update.mean()),
        threshold=theta,
        feature_dim=int(X_tr_raw.shape[1]),
    )
    if return_predictions:
        res["predictions"] = preds.tolist()
    return res


def _router_features(rows, feature_set="3scalar"):
    margin = np.asarray([float(r.get("reference_margin", 0.0)) for r in rows], dtype=np.float64)
    gamma = np.asarray([float(r.get("gamma", 0.0)) for r in rows], dtype=np.float64)
    rho = np.asarray([float(r.get("rho", 0.0)) for r in rows], dtype=np.float64)
    if feature_set == "3scalar":
        return np.column_stack([margin, gamma, rho])
    if feature_set == "full":
        base_p = np.asarray([r["base_probs"] for r in rows], dtype=np.float64)
        n_c = base_p.shape[-1]
        if "llm_prior" in rows[0] and rows[0]["llm_prior"] is not None:
            llm_p = np.asarray([r["llm_prior"] for r in rows], dtype=np.float64)
        else:
            llm_p = np.exp(_llm_log_prior(rows, n_c))
        agree = np.asarray(
            [
                1.0
                if (bool(r["agreement"]) if "agreement" in r else (r.get("reference_prediction") == r.get("llm_label")))
                else 0.0
                for r in rows
            ],
            dtype=np.float64,
        )
        tau = np.asarray([float(r.get("tau", 0.0)) for r in rows], dtype=np.float64)
        appraisal = np.asarray(
            [r.get("appraisal", [0.0, 0.0, 0.0, 0.0]) for r in rows], dtype=np.float64
        )
        hints = np.asarray(
            [r.get("hints", [1 / 3, 1 / 3, 1 / 3]) for r in rows], dtype=np.float64
        )
        return np.column_stack([base_p, llm_p, agree, margin, gamma, rho, tau, appraisal, hints])
    raise ValueError(f"Unknown router feature_set: {feature_set}")


def fit_and_eval_two_label_router(
    train_rows,
    test_rows,
    val_rows=None,
    model_type="mlp",
    feature_set="full",
    seed=42,
    tune_threshold=False,
    reference_wf1=None,
    skip_wf1=None,
    epochs=30,
    batch_size=64,
    lr=1e-3,
    return_predictions=False,
):
    tr_dis = [
        r
        for r in train_rows
        if r.get("admitted", False)
        and r.get("reference_prediction") != r.get("llm_label")
        and (r["reference_prediction"] == r["label"] or r["llm_label"] == r["label"])
    ]
    y_te = np.asarray([r["label"] for r in test_rows], dtype=np.int64)
    b_te = np.asarray([r["reference_prediction"] for r in test_rows], dtype=np.int64)
    l_te = np.asarray([int(r.get("llm_label", -1)) for r in test_rows], dtype=np.int64)
    dis_te = np.asarray(
        [
            bool(r.get("admitted", False)) and r.get("reference_prediction") != r.get("llm_label")
            for r in test_rows
        ],
        dtype=bool,
    )

    if len(tr_dis) < 5 or not dis_te.any():
        wf1_val = _wf1(y_te, b_te)
        res = dict(
            weighted_f1=wf1_val,
            macro_f1=_mf1(y_te, b_te),
            adopt_rate=0.0,
            retention_pct=0.0,
            threshold=0.5,
            feature_dim=0,
        )
        if return_predictions:
            res["predictions"] = b_te.tolist()
        return res

    X_tr_raw = _router_features(tr_dis, feature_set=feature_set)
    y_tr = np.asarray([1 if r["llm_label"] == r["label"] else 0 for r in tr_dis], dtype=np.int64)
    X_te_raw = _router_features(test_rows, feature_set=feature_set)

    if len(np.unique(y_tr)) < 2:
        adopt = dis_te & (y_tr[0] == 1)
        preds = np.where(adopt, l_te, b_te)
        res = dict(
            weighted_f1=_wf1(y_te, preds),
            macro_f1=_mf1(y_te, preds),
            adopt_rate=float(100.0 * adopt.sum() / max(dis_te.sum(), 1)),
            retention_pct=None,
            threshold=0.5,
            feature_dim=int(X_tr_raw.shape[1]),
        )
        if return_predictions:
            res["predictions"] = preds.tolist()
        return res

    if val_rows is not None:
        X_va_all_raw = _router_features(val_rows, feature_set=feature_set)
        X_tr, X_te, X_va_all = _standardize(X_tr_raw, X_te_raw, X_va_all_raw)
        va_dis_mask = np.asarray(
            [
                bool(r.get("admitted", False))
                and r.get("reference_prediction") != r.get("llm_label")
                for r in val_rows
            ],
            dtype=bool,
        )
        va_one_mask = va_dis_mask & np.asarray(
            [
                r["reference_prediction"] == r["label"] or r["llm_label"] == r["label"]
                for r in val_rows
            ],
            dtype=bool,
        )
        X_va_sub = X_va_all[va_one_mask] if va_one_mask.any() else None
        y_va_sub = (
            np.asarray(
                [1 if r["llm_label"] == r["label"] else 0 for r, m in zip(val_rows, va_one_mask) if m],
                dtype=np.float32,
            )
            if va_one_mask.any()
            else None
        )
    else:
        X_tr, X_te = _standardize(X_tr_raw, X_te_raw)
        X_va_all, X_va_sub, y_va_sub = None, None, None

    if model_type == "linear":
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
        clf.fit(X_tr, y_tr)
        prob_fn = lambda X: clf.predict_proba(X)[:, 1]
    elif model_type == "mlp":
        net = _train_gelu_mlp(
            X_tr,
            y_tr.astype(np.float32),
            out_dim=1,
            X_val=X_va_sub,
            y_val=y_va_sub,
            hidden=(32,),
            dropout=0.0,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
        )

        def prob_fn(X):
            with torch.no_grad():
                logits = net(torch.tensor(X, dtype=torch.float32)).squeeze(-1)
                return torch.sigmoid(logits).numpy()
    else:
        raise ValueError(f"Unknown router model_type: {model_type}")

    threshold = 0.5
    if tune_threshold and val_rows is not None and va_dis_mask.any():
        v_probs = prob_fn(X_va_all)
        y_va = np.asarray([r["label"] for r in val_rows], dtype=np.int64)
        b_va = np.asarray([r["reference_prediction"] for r in val_rows], dtype=np.int64)
        l_va = np.asarray([int(r.get("llm_label", -1)) for r in val_rows], dtype=np.int64)
        best_sc = -1.0
        for th in np.linspace(0.1, 0.9, 81):
            upd = va_dis_mask & (v_probs >= th)
            sc = _wf1(y_va, np.where(upd, l_va, b_va))
            if sc > best_sc:
                best_sc = sc
                threshold = float(th)

    te_probs = prob_fn(X_te)
    adopt = dis_te & (te_probs >= threshold)
    preds = np.where(adopt, l_te, b_te)
    wf1_val = _wf1(y_te, preds)

    if reference_wf1 is None:
        reference_wf1 = _wf1(y_te, b_te)
    if skip_wf1 is None:
        f_te = np.asarray([r["prediction"] for r in test_rows], dtype=np.int64)
        skip_wf1 = _wf1(y_te, np.where(dis_te, f_te, b_te))
    denom = skip_wf1 - reference_wf1
    retention = float(100.0 * (wf1_val - reference_wf1) / denom) if abs(denom) > 1e-12 else None

    res = dict(
        weighted_f1=wf1_val,
        macro_f1=_mf1(y_te, preds),
        adopt_rate=float(100.0 * adopt.sum() / max(dis_te.sum(), 1)),
        retention_pct=retention,
        threshold=threshold,
        feature_dim=int(X_tr_raw.shape[1]),
    )
    if return_predictions:
        res["predictions"] = preds.tolist()
    return res


def matched_rate_disagreement_adoption(val_rows, test_rows, return_predictions=False):
    y_te = np.asarray([r["label"] for r in test_rows], dtype=np.int64)
    b_te = np.asarray([r["reference_prediction"] for r in test_rows], dtype=np.int64)
    f_te = np.asarray([r["prediction"] for r in test_rows], dtype=np.int64)
    l_te = np.asarray([int(r.get("llm_label", -1)) for r in test_rows], dtype=np.int64)
    dis_te = np.asarray(
        [
            bool(r.get("admitted", False)) and r["reference_prediction"] != r.get("llm_label", -1)
            for r in test_rows
        ],
        dtype=bool,
    )
    ecra_adopt = dis_te & (f_te == l_te)
    target_rate = float(ecra_adopt.sum() / max(dis_te.sum(), 1))

    def _p_llm(rows):
        vals = []
        for r in rows:
            lbl = int(r.get("llm_label", -1))
            bp = r.get("base_probs")
            vals.append(float(bp[lbl]) if (bp is not None and 0 <= lbl < len(bp)) else 0.0)
        return np.asarray(vals, dtype=np.float64)

    def _eval_rule(score_fn):
        v_dis = np.asarray(
            [
                bool(r.get("admitted", False)) and r["reference_prediction"] != r.get("llm_label", -1)
                for r in val_rows
            ],
            dtype=bool,
        )
        v_scores = score_fn(val_rows)[v_dis]
        if v_scores.size == 0:
            thr = math.inf
        else:
            q = float(np.clip(1.0 - target_rate, 0.0, 1.0))
            thr = float(np.quantile(v_scores, q))
        te_scores = score_fn(test_rows)
        adopt = dis_te & (te_scores >= thr)
        preds = np.where(adopt, l_te, b_te)
        st = break_even_stats(y_te, b_te, preds, dis_te)
        prec = float(100.0 * (l_te[adopt] == y_te[adopt]).mean()) if adopt.any() else 0.0
        entry = dict(
            threshold=thr,
            disagree_count=int(dis_te.sum()),
            adopt_count=int(adopt.sum()),
            adopt_correct=int((l_te[adopt] == y_te[adopt]).sum()) if adopt.any() else 0,
            adopt_rate_pct=float(100.0 * adopt.sum() / max(dis_te.sum(), 1)),
            precision_pct=prec,
            weighted_f1=_wf1(y_te, preds),
            repairs=st["repairs"],
            harms=st["harms"],
        )
        if return_predictions:
            entry["predictions"] = preds.tolist()
        return entry

    ecra_prec = float(100.0 * (l_te[ecra_adopt] == y_te[ecra_adopt]).mean()) if ecra_adopt.any() else 0.0
    return dict(
        ecra_dis=dict(
            disagree_count=int(dis_te.sum()),
            adopt_count=int(ecra_adopt.sum()),
            adopt_correct=int((l_te[ecra_adopt] == y_te[ecra_adopt]).sum()) if ecra_adopt.any() else 0,
            adopt_rate_pct=100.0 * target_rate,
            precision_pct=ecra_prec,
            weighted_f1=_wf1(y_te, np.where(dis_te, f_te, b_te)),
        ),
        gamma_threshold=_eval_rule(lambda rs: np.asarray([float(r.get("gamma", 0.0)) for r in rs])),
        p_llm_threshold=_eval_rule(_p_llm),
    )


def conditional_calibration_audit(train_rows, test_rows, n_splits=5, seed=42, delta_gamma=0.85):
    adm_te = [r for r in test_rows if r.get("admitted", False)]
    if not adm_te:
        return None
    y = np.asarray([r["label"] for r in adm_te], dtype=np.int64)
    b = np.asarray([r["reference_prediction"] for r in adm_te], dtype=np.int64)
    l = np.asarray([int(r.get("llm_label", -1)) for r in adm_te], dtype=np.int64)
    g = np.asarray([float(r.get("gamma", 0.5)) for r in adm_te], dtype=np.float64)
    agree = b == l
    dis = ~agree
    llm_ok = (l == y).astype(np.float64)

    def _split_gap():
        if not dis.any():
            return None
        g_d = float(g[dis].mean())
        p_d = float((b[dis] == y[dis]).mean())
        w_d = float(((b[dis] != y[dis]) & (l[dis] != y[dis])).mean())
        acc_d = float(llm_ok[dis].mean())
        raw_brier_d = float(np.mean((g[dis] - llm_ok[dis]) ** 2))
        brier_lb_d = float((1.0 - acc_d) * (delta_gamma ** 2))
        return dict(
            gap_pp=100.0 * (g_d - acc_d),
            built_in_term_pp=100.0 * (g_d + p_d - 1.0),
            both_wrong_term_pp=100.0 * w_d,
            ece_agree=_ece_10bin(g[agree], llm_ok[agree]) if agree.any() else 0.0,
            ece_disagree=_ece_10bin(g[dis], llm_ok[dis]),
            raw_brier_agree=float(np.mean((g[agree] - llm_ok[agree]) ** 2)) if agree.any() else None,
            raw_brier_disagree=raw_brier_d,
            brier_disagree_lower_bound=brier_lb_d,
        )

    bins_out = {}
    for name, mask in (
        ("0.85_to_0.90", (g >= 0.85) & (g < 0.90)),
        ("ge_0.90", g >= 0.90),
    ):
        ma = mask & agree
        md = mask & dis
        if ma.any() and md.any():
            bins_out[name] = float(100.0 * (llm_ok[ma].mean() - llm_ok[md].mean()))
        else:
            bins_out[name] = None

    te_vids = np.asarray(sorted({str(r["vid"]) for r in adm_te}))
    if te_vids.size >= n_splits:
        adm_eval = adm_te
        eval_source = "test_admitted"
    elif train_rows:
        adm_eval = [r for r in train_rows if r.get("admitted", False)]
        eval_source = "train_admitted_fallback"
    else:
        adm_eval = adm_te
        eval_source = "test_admitted"

    recal = {}
    if len(adm_eval) >= n_splits:
        vids = np.asarray(sorted({str(r["vid"]) for r in adm_eval}))
        if vids.size >= n_splits:
            g_ev = np.asarray([float(r.get("gamma", 0.5)) for r in adm_eval], dtype=np.float64)
            lg = _safe_logit(g_ev)
            ag = np.asarray([1.0 if r["reference_prediction"] == r.get("llm_label", -1) else 0.0 for r in adm_eval])
            mg = np.asarray([float(r.get("reference_margin", 0.0)) for r in adm_eval])
            rh = np.asarray([float(r.get("rho", 0.0)) for r in adm_eval])
            yk = np.asarray([1 if r.get("llm_label", -1) == r["label"] else 0 for r in adm_eval], dtype=np.int64)
            vid_arr = np.asarray([str(r["vid"]) for r in adm_eval])
            ag_m = ag == 1.0
            di_m = ag == 0.0

            acc_di = float(yk[di_m].mean()) if di_m.any() else None
            n_ag_ev, n_di_ev = int(ag_m.sum()), int(di_m.sum())
            recal["raw_gamma"] = dict(
                n_agree=n_ag_ev,
                n_disagree=n_di_ev,
                brier_agree=float(np.mean((g_ev[ag_m] - yk[ag_m]) ** 2)) if ag_m.any() else None,
                brier_disagree=float(np.mean((g_ev[di_m] - yk[di_m]) ** 2)) if di_m.any() else None,
                brier_disagree_lower_bound=(
                    float((1.0 - acc_di) * (delta_gamma ** 2)) if acc_di is not None else None
                ),
                nll_agree=float(log_loss(yk[ag_m], np.clip(g_ev[ag_m], 1e-6, 1 - 1e-6), labels=[0, 1])) if ag_m.any() else None,
                nll_disagree=float(log_loss(yk[di_m], np.clip(g_ev[di_m], 1e-6, 1 - 1e-6), labels=[0, 1])) if di_m.any() else None,
                acc_disagree_pct=100.0 * acc_di if acc_di is not None else None,
            )

            feature_sets = {
                "gamma_only": lg.reshape(-1, 1),
                "gamma_plus_agree": np.column_stack([lg, ag, lg * ag]),
                "full": np.column_stack([lg, ag, lg * ag, mg, rh]),
            }
            for fname, X in feature_sets.items():
                oof_p = np.zeros(len(adm_eval), dtype=np.float64)
                kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
                for fit_i, hold_i in kf.split(vids):
                    fit_v = set(vids[fit_i].tolist())
                    hold_v = set(vids[hold_i].tolist())
                    fm = np.isin(vid_arr, list(fit_v))
                    hm = np.isin(vid_arr, list(hold_v))
                    if len(np.unique(yk[fm])) < 2:
                        oof_p[hm] = float(yk[fm].mean())
                    else:
                        lr = LogisticRegression(C=1.0, max_iter=500)
                        lr.fit(X[fm], yk[fm])
                        oof_p[hm] = lr.predict_proba(X[hm])[:, 1]
                recal[fname] = dict(
                    n_agree=n_ag_ev,
                    n_disagree=n_di_ev,
                    brier_agree=float(np.mean((oof_p[ag_m] - yk[ag_m]) ** 2)) if ag_m.any() else None,
                    brier_disagree=float(np.mean((oof_p[di_m] - yk[di_m]) ** 2)) if di_m.any() else None,
                    nll_agree=float(log_loss(yk[ag_m], np.clip(oof_p[ag_m], 1e-6, 1 - 1e-6), labels=[0, 1])) if ag_m.any() else None,
                    nll_disagree=float(log_loss(yk[di_m], np.clip(oof_p[di_m], 1e-6, 1 - 1e-6), labels=[0, 1])) if di_m.any() else None,
                )

    return dict(
        gap_decomposition=_split_gap(),
        fixed_confidence_bin_gaps_pp=bins_out,
        recalibration_source=eval_source,
        recalibration_5fold=recal,
    )


def _evidence_aligned_replacement_label(
    row, n_classes, rng, retrieved_labels=None, corruption_target="non_gold", *, require_evidence=False,
):
    if corruption_target == "non_gold":
        excluded = int(row["label"])
    elif corruption_target == "non_cached":
        excluded = int(row.get("llm_label", -1))
    else:
        raise ValueError(f"Unknown corruption_target: {corruption_target}")
    candidates = [k for k in range(n_classes) if k != excluded]
    neighbors = row.get("retrieved_labels")
    if not neighbors and retrieved_labels is not None:
        neighbors = retrieved_labels.get((str(row["vid"]), int(row["turn_id"])))
    if require_evidence and not neighbors:
        raise ValueError(
            f"Missing retrieved labels for {row['vid']} turn {row['turn_id']}. "
            "Use the annotation cache for this checkpoint with --cache-file."
        )
    if neighbors:
        counts = Counter()
        first_rank = {}
        for rank, ex_lbl in enumerate(neighbors):
            ex_i = int(ex_lbl)
            if ex_i != excluded and 0 <= ex_i < n_classes:
                counts[ex_i] += 1
                first_rank.setdefault(ex_i, rank)
        if counts:
            return int(min(counts.keys(), key=lambda lbl: (-counts[lbl], first_rank[lbl])))
    return int(rng.choice(candidates))


def degradation_crossing_pct(levels, metric="obs_delta_wf1"):
    """Interpolate in test agreement accuracy where the observed gain crosses zero."""
    for left, right in zip(levels, levels[1:]):
        a, b = left.get(metric), right.get(metric)
        if a is None or b is None or not np.isfinite([a, b]).all():
            continue
        if a != b and (a <= 0 <= b or b <= 0 <= a):
            fraction = -a / (b - a)
            return float(left["p"] + fraction * (right["p"] - left["p"]))
    return None


def degradation_forecast_summary(levels):
    """Evaluate the accuracy forecast on levels with an available validation estimate."""
    evaluated = [level for level in levels if level.get("val_pred_delta_acc") is not None]
    errors = [abs(level["val_pred_delta_acc"] - level["obs_delta_acc"]) for level in evaluated]
    wrong_sign = [level["level"] for level in evaluated
                  if (level["val_pred_delta_acc"] > 1e-12) != (level["obs_delta_acc"] > 1e-12)]
    return dict(n_forecast_available=len(evaluated), sign_correct=len(evaluated) - len(wrong_sign),
                wrong_sign_levels=wrong_sign, mae_pp=float(np.mean(errors)) if errors else None)


def recognizer_degradation_sweep(
    rows,
    val_agree_stats,
    noise_scales=(0.0, 0.5, 1.0, 1.5, 2.0),
    corruption_rates=None,
    perturbation_seeds=tuple(range(2026, 2036)),
    seed=None,
    val_rows=None,
    retrieved_labels=None,
    val_retrieved_labels=None,
    corruption_target="non_gold",
    return_draw_predictions=False,
    recompute_fn=None,
    return_validation_draws=False,
    require_retrieval_evidence=False,
    val_recompute_fn=None,
):
    """Degrade reference logits and choose cache corruptions from clean admitted turns.

    Implements Figure 4, Table 10, and the fixed-layer controls of Table 11:
    levels L1-L5 pair isotropic Gaussian logit noise sigma_l in {0, 0.5, 1.0, 1.5, 2.0}
    with evidence-aligned cache-label corruption on {0, 10, 20, 35, 50}% of admitted turns,
    averaged over 10 independent perturbation draws (RNG seeds 2026-2035).

    The main protocol holds the clean proposals and steps fixed. Cache label
    corruption only changes agreement. The separate layer-rerun control supplies
    recompute_fn to update admission, proposals and steps on perturbed inputs.
    """
    noise_scales = tuple(float(s) for s in noise_scales)
    if corruption_rates is None:
        if noise_scales == (0.0, 0.5, 1.0, 1.5, 2.0):
            corruption_rates = (0.0, 0.10, 0.20, 0.35, 0.50)
        else:
            corruption_rates = tuple(0.0 for _ in noise_scales)
    else:
        corruption_rates = tuple(float(c) for c in corruption_rates)
    if len(corruption_rates) != len(noise_scales):
        raise ValueError("corruption_rates must match noise_scales length")
    if not noise_scales or any(not np.isfinite(s) or s < 0 for s in noise_scales):
        raise ValueError("noise_scales must contain finite nonnegative values")
    if any(not 0 <= rate <= 1 for rate in corruption_rates):
        raise ValueError("corruption_rates must be between 0 and 1")
    if perturbation_seeds is None:
        perturbation_seeds = (int(seed),) if seed is not None else tuple(range(2026, 2036))
    else:
        perturbation_seeds = tuple(int(s) for s in perturbation_seeds)
    if not perturbation_seeds:
        raise ValueError("at least one perturbation seed is required")

    base_z = np.asarray([r["base_logits"] for r in rows], dtype=np.float64)
    rel_z = np.asarray([r["rel_logits"] for r in rows], dtype=np.float64)
    eta = np.asarray([float(r.get("eta", 0.0)) for r in rows], dtype=np.float64)
    adm = np.asarray([bool(r.get("admitted", False)) for r in rows], dtype=bool)
    llm = np.asarray([int(r.get("llm_label", -1)) for r in rows], dtype=np.int64)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    clean_f = np.asarray([r["prediction"] for r in rows], dtype=np.int64)
    n_classes = int(base_z.shape[-1])
    adm_idx = np.flatnonzero(adm)
    logit_std = float(base_z.std()) if base_z.size else 1.0
    p_star_val = float(val_agree_stats["ceiling"]) if val_agree_stats.get("ceiling") is not None else None
    recompute_mode = "checkpoint_full" if recompute_fn is not None else "logit_gate_only"

    has_val = val_rows is not None and len(val_rows) > 0 and "base_logits" in val_rows[0]
    if has_val:
        v_base_z = np.asarray([r["base_logits"] for r in val_rows], dtype=np.float64)
        v_adm = np.asarray([bool(r.get("admitted", False)) for r in val_rows], dtype=bool)
        v_llm = np.asarray([int(r.get("llm_label", -1)) for r in val_rows], dtype=np.int64)
        v_labels = np.asarray([r["label"] for r in val_rows], dtype=np.int64)
        v_adm_idx = np.flatnonzero(v_adm)
        v_logit_std = float(v_base_z.std()) if v_base_z.size else 1.0
        v_ret = val_retrieved_labels if val_retrieved_labels is not None else retrieved_labels
        if return_validation_draws:
            v_rel_z = np.asarray([r["rel_logits"] for r in val_rows], dtype=np.float64)
            v_eta = np.asarray([r["eta"] for r in val_rows], dtype=np.float64)
            v_clean_f = np.asarray([r["prediction"] for r in val_rows], dtype=np.int64)

    levels = []
    val_errors = []
    val_sign_ok = 0
    draw_predictions = {} if return_draw_predictions else None
    validation_draws = {} if return_validation_draws and has_val else None

    for idx, (scale, corr_rate) in enumerate(zip(noise_scales, corruption_rates), start=1):
        draw_G, draw_W, draw_B, draw_H = [], [], [], []
        draw_admitted = []
        val_admitted_count = 0
        draw_obs_dacc, draw_obs_dwf1, draw_wf1_terms = [], [], []
        val_agreement_count, val_agreement_correct = 0, 0
        corrupted_wrong_reference, corrupted_wrong_agreements = 0, 0
        level_preds = []
        level_val_preds = []

        for pseed in perturbation_seeds:
            rng = np.random.RandomState(pseed)
            unit_noise = rng.randn(*base_z.shape)
            z_deg = base_z + scale * logit_std * unit_noise
            b_deg = z_deg.argmax(axis=-1)

            llm_deg = llm.copy()
            chosen_list = []
            k_corr = int(round(corr_rate * len(adm_idx)))
            if k_corr > 0 and len(adm_idx) > 0:
                chosen = rng.choice(adm_idx, size=min(k_corr, len(adm_idx)), replace=False)
                chosen_list = chosen.tolist()
                for ci in chosen_list:
                    llm_deg[ci] = _evidence_aligned_replacement_label(
                        rows[ci],
                        n_classes,
                        rng,
                        retrieved_labels=retrieved_labels,
                        corruption_target=corruption_target,
                        require_evidence=require_retrieval_evidence,
                    )

            deg_adm = adm
            if recompute_fn is not None and (scale > 0 or chosen_list):
                final_z_deg, deg_adm = recompute_fn(z_deg, llm_deg, chosen_list)
                f_deg = np.where(deg_adm, np.asarray(final_z_deg).argmax(axis=-1), b_deg)
            elif scale == 0:
                f_deg = np.where(adm, clean_f, b_deg)
            else:
                comb = (1.0 - eta[:, None]) * z_deg + eta[:, None] * rel_z
                f_deg = np.where(adm, comb.argmax(axis=-1), b_deg)

            agree = deg_adm & (b_deg == llm_deg)
            draw_admitted.append(int(deg_adm.sum()))
            corrupted_wrong = np.asarray(chosen_list, dtype=int)
            corrupted_wrong = corrupted_wrong[b_deg[corrupted_wrong] != labels[corrupted_wrong]]
            corrupted_wrong_reference += len(corrupted_wrong)
            corrupted_wrong_agreements += int(agree[corrupted_wrong].sum())
            skip_pred = np.where(agree, b_deg, f_deg)
            st = break_even_stats(labels, b_deg, f_deg, agree)
            wrong_ag = int(np.sum(agree & (b_deg != labels)))
            obs_dacc = float(100.0 * (accuracy_score(labels, skip_pred) - accuracy_score(labels, f_deg)))
            obs_dwf1 = float(_wf1(labels, skip_pred) - _wf1(labels, f_deg))

            draw_G.append(st["count"])
            draw_W.append(wrong_ag)
            draw_B.append(st["repairs"])
            draw_H.append(st["harms"])
            draw_obs_dacc.append(obs_dacc)
            draw_obs_dwf1.append(obs_dwf1)
            draw_wf1_terms.append(weighted_f1_change_terms(labels, f_deg, skip_pred, n_classes))
            if return_draw_predictions:
                level_preds.append((skip_pred.tolist(), f_deg.tolist()))

            if has_val:
                val_rng = np.random.RandomState(pseed)
                v_unit_noise = val_rng.randn(*v_base_z.shape)
                vz_deg = v_base_z + scale * v_logit_std * v_unit_noise
                vb_deg = vz_deg.argmax(axis=-1)
                v_llm_deg = v_llm.copy()
                v_chosen = []
                vk_corr = int(round(corr_rate * len(v_adm_idx)))
                if vk_corr > 0 and len(v_adm_idx) > 0:
                    v_chosen = val_rng.choice(
                        v_adm_idx, size=min(vk_corr, len(v_adm_idx)), replace=False
                    )
                    for ci in v_chosen.tolist():
                        v_llm_deg[ci] = _evidence_aligned_replacement_label(
                            val_rows[ci],
                            n_classes,
                            val_rng,
                            retrieved_labels=v_ret,
                            corruption_target=corruption_target,
                            require_evidence=require_retrieval_evidence,
                        )
                v_deg_adm = v_adm
                v_fused = None
                if val_recompute_fn is not None and (scale > 0 or len(v_chosen)):
                    final_val_z, v_deg_adm = val_recompute_fn(vz_deg, v_llm_deg, v_chosen)
                    v_fused = np.asarray(final_val_z).argmax(axis=-1)
                v_agree = v_deg_adm & (vb_deg == v_llm_deg)
                val_admitted_count += int(v_deg_adm.sum())
                val_agreement_count += int(v_agree.sum())
                val_agreement_correct += int((v_agree & (vb_deg == v_labels)).sum())
                if validation_draws is not None:
                    if v_fused is not None:
                        fused = v_fused
                    elif scale == 0:
                        fused = v_clean_f
                    else:
                        fused = ((1.0 - v_eta[:, None]) * vz_deg + v_eta[:, None] * v_rel_z).argmax(axis=-1)
                    level_val_preds.append((v_agree, vb_deg, np.where(v_deg_adm, fused, vb_deg)))

        sum_G = float(np.sum(draw_G))
        sum_W = float(np.sum(draw_W))
        sum_ok = sum_G - sum_W
        sum_B = float(np.sum(draw_B))
        sum_H = float(np.sum(draw_H))
        pooled_p = float(100.0 * sum_ok / sum_G) if sum_G > 0 else 0.0
        pooled_r = float(100.0 * sum_B / sum_W) if sum_W > 0 else 0.0
        pooled_q = float(100.0 * sum_H / sum_ok) if sum_ok > 0 else 0.0

        mean_obs_dacc = float(np.mean(draw_obs_dacc))
        mean_obs_dwf1 = float(np.mean(draw_obs_dwf1))
        sd_obs_dacc = (
            0.0
            if len(draw_obs_dacc) <= 1 or len(set(draw_obs_dacc)) == 1
            else float(np.std(draw_obs_dacc, ddof=1))
        )
        sd_obs_dwf1 = (
            0.0
            if len(draw_obs_dwf1) <= 1 or len(set(draw_obs_dwf1)) == 1
            else float(np.std(draw_obs_dwf1, ddof=1))
        )
        level_name = f"L{idx}"
        level_entry = dict(
            level=level_name,
            noise_scale=float(scale),
            corruption_rate=float(corr_rate),
            admitted_count=float(np.mean(draw_admitted)),
            agree_count=float(np.mean(draw_G)),
            correct_agreements=sum_ok / len(perturbation_seeds),
            wrong_agreements=float(np.mean(draw_W)),
            corrupted_wrong_reference=corrupted_wrong_reference,
            corrupted_wrong_agreements=corrupted_wrong_agreements,
            repairs=float(np.mean(draw_B)),
            harms=float(np.mean(draw_H)),
            p=pooled_p,
            r=pooled_r,
            q=pooled_q,
            obs_delta_acc=mean_obs_dacc,
            obs_delta_acc_sd=sd_obs_dacc,
            obs_delta_wf1=mean_obs_dwf1,
            obs_delta_wf1_sd=sd_obs_dwf1,
            wf1_first_order={
                key: np.mean([terms[key] for terms in draw_wf1_terms], axis=0).tolist()
                for key in draw_wf1_terms[0]
            },
        )
        if has_val:
            level_entry["val_admitted_count"] = val_admitted_count / len(perturbation_seeds)
            level_entry["val_agree_count"] = val_agreement_count
            level_entry["val_correct_agreements"] = val_agreement_correct
            level_entry["p_val"] = None
            level_entry["val_pred_delta_acc"] = None
            if val_agreement_count:
                p_val = val_agreement_correct / val_agreement_count
                forecast = forecast_skip_accuracy(
                    val_agree_stats, level_entry["agree_count"], len(labels), test_agree_acc=p_val
                )["pred_delta_acc"]
                level_entry.update(p_val=100.0 * p_val, val_pred_delta_acc=forecast)
                val_errors.append(abs(forecast - mean_obs_dacc))
                val_sign_ok += int((forecast > 1e-12) == (mean_obs_dacc > 1e-12))
            level_entry["pred_delta_acc"] = level_entry["val_pred_delta_acc"]
        levels.append(level_entry)
        if return_draw_predictions:
            draw_predictions[level_name] = level_preds
        if validation_draws is not None:
            validation_draws[level_name] = level_val_preds

    result = dict(
        recompute_mode=recompute_mode,
        val_ceiling_pct=p_star_val,
        p_cross_pct=degradation_crossing_pct(levels),
        p_cross_acc_pct=degradation_crossing_pct(levels, "obs_delta_acc"),
        total_levels=len(levels),
        n_draws=len(perturbation_seeds),
        perturbation_seeds=list(perturbation_seeds),
        corruption_target=corruption_target,
        levels=levels,
    )
    if has_val:
        degraded = [level for level in levels if level["noise_scale"] > 0 or level["corruption_rate"] > 0]
        result["degraded_validation_forecast"] = degradation_forecast_summary(degraded)
        result["val_sign_correct"] = val_sign_ok
        result["val_mae_pp"] = float(np.mean(val_errors)) if val_errors else None
        result["mae_pp"] = result["val_mae_pp"]
        result["sign_correct"] = val_sign_ok
    if return_draw_predictions:
        result["draw_predictions"] = draw_predictions
    if validation_draws is not None:
        result["validation_draws"] = validation_draws
    return result


def validation_policy_risk(
    val_runs, perturbations, test_delta_acc, cluster_key="vid", draws=10000, seed=42,
    *, test_delta_wf1=None,
):
    """Compare the forecast with direct selection by validation accuracy or W-F1 (Figure 8)."""
    if len(val_runs) != len(perturbations) or not val_runs or not all(val_runs):
        raise ValueError("validation rows and perturbations must match by seed")
    validate_cluster_ids(val_runs, cluster_key)
    clusters = sorted({str(r[cluster_key]) for rows in val_runs for r in rows})
    indices = {key: idx for idx, key in enumerate(clusters)}
    n_clusters = len(clusters)
    weights = np.random.default_rng(seed).multinomial(
        n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=draws
    ).astype(float)
    clean = np.zeros((n_clusters, 4))
    shifted = np.zeros((n_clusters, 2))
    accuracy_change = np.zeros(n_clusters)
    wf1_deltas = np.zeros(draws)
    n_measurements = 0

    def divide(numer, denom):
        return np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)

    for rows, repeats in zip(val_runs, perturbations):
        gold = np.asarray([r["label"] for r in rows])
        base = np.asarray([r["reference_prediction"] for r in rows])
        fused = np.asarray([r["prediction"] for r in rows])
        agree = np.asarray([r.get("admitted", False) and r["reference_prediction"] == r.get("llm_label") for r in rows])
        cluster = np.asarray([indices[str(r[cluster_key])] for r in rows])
        correct = base == gold
        for i, mask in enumerate((agree & correct, agree & ~correct, agree & ~correct & (fused == gold),
                                  agree & correct & (fused != gold))):
            np.add.at(clean[:, i], cluster, mask)

        if repeats is None:
            repeats = [(agree, base, fused)]
        if not repeats:
            raise ValueError("each seed must have at least one validation perturbation")
        classes = 1 + int(max(gold.max(), max(max(b.max(), f.max()) for _, b, f in repeats)))
        support_by_cluster = np.zeros((n_clusters, classes))
        np.add.at(support_by_cluster, (cluster, gold), 1)
        support = weights @ support_by_cluster
        count = support.sum(axis=1)
        for deg_agree, deg_base, deg_fused in repeats:
            np.add.at(shifted[:, 0], cluster, deg_agree)
            np.add.at(shifted[:, 1], cluster, deg_agree & (deg_base == gold))
            skipped = np.where(deg_agree, deg_base, deg_fused)
            np.add.at(accuracy_change, cluster, (skipped == gold).astype(int) - (deg_fused == gold))
            for preds, sign in ((skipped, 1), (deg_fused, -1)):
                tp = np.zeros((n_clusters, classes))
                predicted = np.zeros_like(tp)
                np.add.at(tp, (cluster, gold), preds == gold)
                np.add.at(predicted, (cluster, preds), 1)
                f1 = divide(2 * (weights @ tp), support + weights @ predicted)
                wf1_deltas += sign * divide((support * f1).sum(axis=1), count)
            n_measurements += 1

    n_right, n_wrong, repairs, harms = (weights @ clean).T
    n_agree, agree_correct = (weights @ shifted).T
    r, q = divide(repairs, n_wrong), divide(harms, n_right)
    forecast_gain = agree_correct * q - (n_agree - agree_correct) * r
    decisions = dict(
        forecast=forecast_gain > 1e-12,
        direct_acc=weights @ accuracy_change > 0,
        direct_wf1=wf1_deltas / n_measurements > 1e-12,
    )
    result = dict(draws=draws, n_clusters=n_clusters)
    if all(repeats is None for repeats in perturbations):
        choose_skip = bool(accuracy_change.sum() > 0)
        result["clean_skip_selected"] = choose_skip
        result["clean_validation_reversal_pct"] = float(100 * np.mean(decisions["direct_acc"] != choose_skip))
    for name, chosen in decisions.items():
        wrong = float(np.mean(chosen != (test_delta_acc > 0))) if abs(test_delta_acc) > 1e-12 else 0.0
        result[name] = dict(wrong_choice_pct=100 * wrong, expected_loss_pp=wrong * abs(test_delta_acc))
        if test_delta_wf1 is not None:
            wrong_wf1 = float(np.mean(chosen != (test_delta_wf1 > 0))) if abs(test_delta_wf1) > 1e-12 else 0.0
            result[name]["wrong_choice_wf1_pct"] = 100 * wrong_wf1
            result[name]["expected_loss_wf1_pp"] = wrong_wf1 * abs(test_delta_wf1)
    return result


def bonferroni_alpha(family_size=9, alpha=0.05):
    return float(alpha / max(int(family_size), 1))


def cluster_bootstrap_wf1_diff(rows_a, preds_b, cluster_key="vid", n_draws=10000, alpha=0.05, seed=42):
    if not rows_a or len(rows_a) != len(preds_b):
        raise ValueError("rows_a and preds_b must be non-empty and match in length")
    validate_cluster_ids([rows_a], cluster_key)
    labels = np.asarray([r["label"] for r in rows_a], dtype=np.int64)
    preds_a = np.asarray([r["prediction"] for r in rows_a], dtype=np.int64)
    preds_b = np.asarray(preds_b, dtype=np.int64)
    clusters = np.asarray([str(r[cluster_key]) for r in rows_a])
    uniq = np.unique(clusters)
    n_c = len(uniq)
    n_classes = int(max(labels.max(), preds_a.max(), preds_b.max())) + 1

    def _counts(p):
        tp = np.zeros((n_c, n_classes), dtype=np.float64)
        fp = np.zeros((n_c, n_classes), dtype=np.float64)
        fn = np.zeros((n_c, n_classes), dtype=np.float64)
        sup = np.zeros((n_c, n_classes), dtype=np.float64)
        for ci, cid in enumerate(uniq):
            m = clusters == cid
            yc, pc = labels[m], p[m]
            for k in range(n_classes):
                yk, pk = (yc == k), (pc == k)
                tp[ci, k] = np.sum(yk & pk)
                fp[ci, k] = np.sum(~yk & pk)
                fn[ci, k] = np.sum(yk & ~pk)
                sup[ci, k] = np.sum(yk)
        return tp, fp, fn, sup

    def _score(st, w):
        tp, fp, fn, sup = (w @ x for x in st)
        denom = 2.0 * tp + fp + fn
        f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)
        return float(100.0 * np.sum(sup * f1) / max(sup.sum(), 1e-12))

    st_a, st_b = _counts(preds_a), _counts(preds_b)
    ones = np.ones(n_c, dtype=np.float64)
    point = _score(st_a, ones) - _score(st_b, ones)

    rng = np.random.RandomState(seed)
    diffs = np.empty(n_draws, dtype=np.float64)
    for d in range(n_draws):
        draws = rng.randint(0, n_c, size=n_c)
        w = np.bincount(draws, minlength=n_c).astype(np.float64)
        diffs[d] = _score(st_a, w) - _score(st_b, w)

    lo, hi = np.percentile(diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return dict(mean=float(point), ci_low=float(lo), ci_high=float(hi), n_clusters=int(n_c), alpha=float(alpha))


def paired_multiseed_cluster_bootstrap_metric_diff(
    runs_a, runs_b_preds, metric="weighted_f1", cluster_key="vid", n_draws=10000, alpha=0.05, seed=42,
    *, n_permutations=0,
):
    """Paired cluster-bootstrap CI averaging W-F1 or Macro-F1 diffs over matched seeds per draw."""
    if metric not in ("weighted_f1", "macro_f1"):
        raise ValueError(f"Unknown metric: {metric}")
    if not runs_a or len(runs_a) != len(runs_b_preds):
        raise ValueError("runs_a and runs_b_preds must be non-empty and match in length")
    if any(not ra or len(ra) != len(pb) for ra, pb in zip(runs_a, runs_b_preds)):
        raise ValueError("each seed's runs_a and runs_b_preds must be non-empty and match in length")
    validate_cluster_ids(runs_a, cluster_key)
    uniq = sorted({str(r[cluster_key]) for rows in runs_a for r in rows})
    n_c = len(uniq)
    pos = {c: i for i, c in enumerate(uniq)}

    max_cls = 0
    for rows_a, preds_b in zip(runs_a, runs_b_preds):
        for r, pb in zip(rows_a, preds_b):
            max_cls = max(max_cls, int(r["label"]), int(r["prediction"]), int(pb))
    n_classes = max_cls + 1

    def _seed_counts(rows_a, preds_b):
        labels = np.asarray([int(r["label"]) for r in rows_a], dtype=np.int64)
        pa = np.asarray([int(r["prediction"]) for r in rows_a], dtype=np.int64)
        pb = np.asarray(preds_b, dtype=np.int64)
        c_idx = np.asarray([pos[str(r[cluster_key])] for r in rows_a], dtype=np.int64)

        def _tab(p):
            tp = np.zeros((n_c, n_classes), dtype=np.float64)
            fp = np.zeros((n_c, n_classes), dtype=np.float64)
            fn = np.zeros((n_c, n_classes), dtype=np.float64)
            sup = np.zeros((n_c, n_classes), dtype=np.float64)
            for k in range(n_classes):
                yk, pk = (labels == k), (p == k)
                np.add.at(tp[:, k], c_idx, (yk & pk).astype(np.float64))
                np.add.at(fp[:, k], c_idx, (~yk & pk).astype(np.float64))
                np.add.at(fn[:, k], c_idx, (yk & ~pk).astype(np.float64))
                np.add.at(sup[:, k], c_idx, yk.astype(np.float64))
            return tp, fp, fn, sup

        return _tab(pa), _tab(pb)

    def _score_counts(tp, fp, fn, sup):
        denom = 2.0 * tp + fp + fn
        f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)
        if metric == "weighted_f1":
            return 100.0 * np.sum(sup * f1, axis=-1) / np.maximum(sup.sum(axis=-1), 1e-12)
        present = (sup + fp) > 0
        return 100.0 * np.sum(np.where(present, f1, 0.0), axis=-1) / np.maximum(
            present.sum(axis=-1), 1.0
        )

    def _batch_score(st, w_mat):
        return _score_counts(*(w_mat @ counts for counts in st))

    seed_tabs = [_seed_counts(ra, pb) for ra, pb in zip(runs_a, runs_b_preds)]
    ones = np.ones((1, n_c), dtype=np.float64)
    point = float(
        np.mean([float(_batch_score(sa, ones)[0] - _batch_score(sb, ones)[0]) for sa, sb in seed_tabs])
    )

    weights = np.random.default_rng(seed).multinomial(
        n_c, np.full(n_c, 1.0 / n_c), size=n_draws
    ).astype(np.float64)
    diffs = np.zeros(n_draws, dtype=np.float64)
    for sa, sb in seed_tabs:
        diffs += _batch_score(sa, weights) - _batch_score(sb, weights)
    diffs /= len(seed_tabs)

    lo, hi = np.percentile(diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    p_le = float((np.sum(diffs <= 0.0) + 1) / (n_draws + 1))
    p_ge = float((np.sum(diffs >= 0.0) + 1) / (n_draws + 1))
    pval = float(min(1.0, 2.0 * min(p_le, p_ge)))
    result = dict(
        metric=metric,
        mean=point,
        ci_low=float(lo),
        ci_high=float(hi),
        pvalue=pval,
        n_clusters=int(n_c),
        n_seeds=len(seed_tabs),
        alpha=float(alpha),
    )
    if n_permutations:
        swaps = np.random.default_rng(seed).integers(0, 2, size=(n_permutations, n_c)).astype(float)
        null_diffs = np.zeros(n_permutations)
        for sa, sb in seed_tabs:
            changes = [swaps @ (b - a) for a, b in zip(sa, sb)]
            null_diffs += _score_counts(*(a.sum(axis=0) + d for a, d in zip(sa, changes)))
            null_diffs -= _score_counts(*(b.sum(axis=0) - d for b, d in zip(sb, changes)))
        null_diffs /= len(seed_tabs)
        extreme = int(np.count_nonzero(np.abs(null_diffs) >= abs(point) - 1e-12))
        result["permutation_pvalue"] = (extreme + 1) / (n_permutations + 1)
        result["n_permutations"] = n_permutations
    return result


def paired_multiseed_cluster_bootstrap_wf1_diff(
    runs_a, runs_b_preds, cluster_key="vid", n_draws=10000, alpha=0.05, seed=42, *, n_permutations=0,
):
    """Paired cluster-bootstrap CI averaging W-F1 diffs over matched seeds per draw."""
    return paired_multiseed_cluster_bootstrap_metric_diff(
        runs_a,
        runs_b_preds,
        metric="weighted_f1",
        cluster_key=cluster_key,
        n_draws=n_draws,
        alpha=alpha,
        seed=seed,
        n_permutations=n_permutations,
    )


def paired_skip_agreement_gain(runs, cluster_key="vid", draws=10000, seed=42):
    """Measure the full-test gain from returning the reference on admitted agreements."""
    fused = [[row["prediction"] for row in rows] for rows in runs]
    skipped = [
        [dict(row, prediction=row["reference_prediction"])
         if row.get("admitted", False) and row["reference_prediction"] == row["llm_label"] else row
         for row in rows]
        for rows in runs
    ]
    return paired_multiseed_cluster_bootstrap_wf1_diff(
        skipped, fused, cluster_key=cluster_key, n_draws=draws, seed=seed,
    )


def pooled_session_bootstrap_wf1_diff(
    session_runs_a, session_runs_b_preds, cluster_key="vid", n_draws=10000, alpha=0.05, seed=42
):
    """Stratified dialogue cluster-bootstrap across held-out sessions (Appendix E LOSO).

    Resamples dialogues within each session independently in every draw and averages the
    per-session W-F1 differences.
    """
    if not session_runs_a or len(session_runs_a) != len(session_runs_b_preds):
        raise ValueError("session_runs_a and session_runs_b_preds must match in length")
    rng = np.random.default_rng(seed)
    n_sessions = len(session_runs_a)
    pooled_draws = np.zeros(n_draws, dtype=np.float64)
    per_session = []

    for s_idx, (runs_a, runs_b_preds) in enumerate(zip(session_runs_a, session_runs_b_preds)):
        if not runs_a or len(runs_a) != len(runs_b_preds):
            raise ValueError("each session's runs_a and runs_b_preds must be non-empty and match in length")
        if any(not ra or len(ra) != len(pbs) for ra, pbs in zip(runs_a, runs_b_preds)):
            raise ValueError("each seed's runs_a and runs_b_preds must be non-empty and match in length")
        validate_cluster_ids(runs_a, cluster_key)
        uniq = sorted({str(r[cluster_key]) for rows in runs_a for r in rows})
        n_c = len(uniq)
        pos = {c: i for i, c in enumerate(uniq)}
        max_cls = max(
            max(int(r["label"]), int(r["prediction"]), int(pb))
            for ra, pbs in zip(runs_a, runs_b_preds)
            for r, pb in zip(ra, pbs)
        )
        n_classes = max_cls + 1

        def _tab(rows, preds):
            labels = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
            p = np.asarray(preds, dtype=np.int64)
            c_idx = np.asarray([pos[str(r[cluster_key])] for r in rows], dtype=np.int64)
            tp = np.zeros((n_c, n_classes), dtype=np.float64)
            fp = np.zeros((n_c, n_classes), dtype=np.float64)
            fn = np.zeros((n_c, n_classes), dtype=np.float64)
            sup = np.zeros((n_c, n_classes), dtype=np.float64)
            for k in range(n_classes):
                yk, pk = (labels == k), (p == k)
                np.add.at(tp[:, k], c_idx, (yk & pk).astype(np.float64))
                np.add.at(fp[:, k], c_idx, (~yk & pk).astype(np.float64))
                np.add.at(fn[:, k], c_idx, (yk & ~pk).astype(np.float64))
                np.add.at(sup[:, k], c_idx, yk.astype(np.float64))
            return tp, fp, fn, sup

        def _batch_wf1(st, w_mat):
            tp, fp, fn, sup = (w_mat @ x for x in st)
            denom = 2.0 * tp + fp + fn
            f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)
            return 100.0 * np.sum(sup * f1, axis=-1) / np.maximum(sup.sum(axis=-1), 1e-12)

        tabs = [(_tab(ra, [int(r["prediction"]) for r in ra]), _tab(ra, pbs)) for ra, pbs in zip(runs_a, runs_b_preds)]
        ones = np.ones((1, n_c), dtype=np.float64)
        s_point = float(np.mean([float(_batch_wf1(sa, ones)[0] - _batch_wf1(sb, ones)[0]) for sa, sb in tabs]))
        w = rng.multinomial(n_c, np.full(n_c, 1.0 / n_c), size=n_draws).astype(np.float64)
        s_diffs = np.zeros(n_draws, dtype=np.float64)
        for sa, sb in tabs:
            s_diffs += _batch_wf1(sa, w) - _batch_wf1(sb, w)
        s_diffs /= len(tabs)
        s_lo, s_hi = np.percentile(s_diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
        per_session.append(dict(session=s_idx + 1, mean=s_point, ci_low=float(s_lo), ci_high=float(s_hi), n_clusters=int(n_c)))
        pooled_draws += s_diffs

    pooled_draws /= n_sessions
    lo, hi = np.percentile(pooled_draws, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return dict(
        mean=float(np.mean([s["mean"] for s in per_session])),
        ci_low=float(lo),
        ci_high=float(hi),
        n_sessions=n_sessions,
        alpha=float(alpha),
        per_session=per_session,
    )


def holm_bonferroni_correction(pvalues, alpha=0.05):
    """Holm step-down multiplicity correction (Appendix F Table 18 over nine baselines)."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order.tolist()):
        val = min(1.0, float((m - rank) * p[idx]))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    rejected = [bool(v <= alpha) for v in adjusted.tolist()]
    return dict(
        alpha=float(alpha),
        raw_pvalues=[float(v) for v in p.tolist()],
        adjusted_pvalues=[float(v) for v in adjusted.tolist()],
        rejected=rejected,
        all_significant=all(rejected) if rejected else False,
    )


def cremad_unimodal_consensus_break_rate(both_right_fused_right, both_right_fused_wrong):
    """Conditional consensus-breaking rate (%) from unimodal/multimodal outcome percentages.

    Matches Section 4.6 and Appendix E ('Audio-video fusion on CREMA-D', Kontras et al. 2025 Fig. 4).
    """
    denom = float(both_right_fused_right) + float(both_right_fused_wrong)
    if denom <= 0.0:
        return 0.0
    return float(100.0 * float(both_right_fused_wrong) / denom)


def fit_frozen_prefusion_reference_head(
    train_states,
    train_labels,
    eval_states,
    epochs=50,
    lr=1e-3,
    weight_decay=1e-5,
    batch_size=64,
    seed=42,
):
    """Train a cross-entropy linear probe on frozen pre-fusion states (Appendix E MKFM+ACS)."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    x_tr = np.asarray(train_states, dtype=np.float32)
    y_tr = np.asarray(train_labels, dtype=np.int64)
    x_ev = np.asarray(eval_states, dtype=np.float32)
    n_classes = int(y_tr.max()) + 1
    head = nn.Linear(x_tr.shape[1], n_classes)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    x_tr_t = torch.from_numpy(x_tr)
    y_tr_t = torch.from_numpy(y_tr)
    n = len(x_tr)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            loss = loss_fn(head(x_tr_t[idx]), y_tr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        logits = head(torch.from_numpy(x_ev)).numpy()
    return dict(
        logits=logits,
        predictions=logits.argmax(axis=-1).tolist(),
    )


def external_filter_replay(
    test_runs,
    score_key=None,
    delta_gamma=0.85,
    delta_rho=0.60,
    coverage=0.40,
    cluster_key="vid",
    draws=10000,
    seed=42,
):
    """Replay reliability filtering on an external fusion system (e.g., MKFM+ACS).

    If rows provide both 'gamma' and 'rho' and score_key is None, runs full ECRA threshold
    replay via filter_replay_analysis. Otherwise ranks valid turns by score_key (auto-detecting
    'reliability_score', 'self_consistency', 'confidence', or 'gamma') at matched coverage and
    computes paired cluster-bootstrap CIs and the log-odds selection decomposition.
    """
    if not test_runs or not test_runs[0]:
        return None
    sample = test_runs[0][0]
    if score_key is None and sample.get("gamma") is not None and sample.get("rho") is not None:
        return filter_replay_analysis(
            test_runs,
            delta_gamma=delta_gamma,
            delta_rho=delta_rho,
            cluster_key=cluster_key,
            draws=draws,
            seed=seed,
        )

    eff_score_key = score_key
    if eff_score_key is None:
        for cand in ("reliability_score", "self_consistency", "confidence", "gamma"):
            if cand in sample and sample[cand] is not None:
                eff_score_key = cand
                break
    if eff_score_key is None:
        return None

    if not 0.0 <= coverage <= 1.0:
        raise ValueError("filter coverage must be between 0 and 1")

    # Encode the exact top-k selection in descending rank order, including ties.
    norm_runs = []
    for rows in test_runs:
        candidates = [i for i, row in enumerate(rows) if row.get("valid", True)
                      and row.get(eff_score_key) is not None and np.isfinite(float(row[eff_score_key]))]
        if not candidates:
            return None
        ordered = sorted(candidates, key=lambda i: -float(rows[i][eff_score_key]))
        k = int(round(coverage * len(ordered)))
        scores = {i: 1.0 + (k - rank - 0.5) / len(ordered) for rank, i in enumerate(ordered)}
        norm_runs.append([dict(row, gamma=scores.get(i, 0.0), rho=1.0) for i, row in enumerate(rows)])

    rep = filter_replay_analysis(
        norm_runs,
        delta_gamma=1.0,
        delta_rho=0.5,
        cluster_key=cluster_key,
        draws=draws,
        seed=seed,
    )
    rep["score_key"] = eff_score_key
    rep["target_coverage"] = float(coverage)
    return rep


def series_exact_tests(runs_a, runs_b_preds, cluster_key="series"):
    """Per-series W-F1 diffs, leave-one-series-out range, and exact sign / sign-flip tests."""
    if not runs_a or len(runs_a) != len(runs_b_preds):
        raise ValueError("runs_a and runs_b_preds must be non-empty and match in length")
    validate_cluster_ids(runs_a, cluster_key)
    groups = []
    for rows, predictions in zip(runs_a, runs_b_preds):
        if not rows or len(rows) != len(predictions):
            raise ValueError("Each seed needs paired predictions for every test turn")
        by_series = {}
        for index, row in enumerate(rows):
            by_series.setdefault(str(row[cluster_key]), []).append(index)
        groups.append(by_series)
    sizes = {sid: len(indices) for sid, indices in groups[0].items()}
    if any({sid: len(indices) for sid, indices in group.items()} != sizes for group in groups[1:]):
        raise ValueError("All seeds must cover the same number of turns per series")
    series_ids = sorted(sizes, key=lambda sid: (sizes[sid], sid))

    per_series = {}
    changed_per_run = {}
    for sid in series_ids:
        seed_diffs = []
        seed_changes = []
        for rows_a, preds_b, group in zip(runs_a, runs_b_preds, groups):
            idx = group[sid]
            y = [int(rows_a[i]["label"]) for i in idx]
            pa = [int(rows_a[i]["prediction"]) for i in idx]
            pb = [int(preds_b[i]) for i in idx]
            seed_diffs.append(_wf1(y, pa) - _wf1(y, pb))
            seed_changes.append(sum(a != b for a, b in zip(pa, pb)))
        per_series[sid] = float(np.mean(seed_diffs))
        changed_per_run[sid] = float(np.mean(seed_changes))

    diffs = [per_series[sid] for sid in series_ids]
    loso = []
    if len(series_ids) > 1:
        for drop in series_ids:
            seed_diffs = []
            for rows_a, preds_b in zip(runs_a, runs_b_preds):
                idx = [i for i, r in enumerate(rows_a) if str(r[cluster_key]) != drop]
                y = [int(rows_a[i]["label"]) for i in idx]
                pa = [int(rows_a[i]["prediction"]) for i in idx]
                pb = [int(preds_b[i]) for i in idx]
                seed_diffs.append(_wf1(y, pa) - _wf1(y, pb))
            loso.append(float(np.mean(seed_diffs)))

    return dict(
        cluster_key=cluster_key,
        n_series=len(series_ids),
        series_by_size=series_ids,
        series_turn_counts=sizes,
        per_series_predictions_changed_per_run=changed_per_run,
        per_series_delta_wf1=per_series,
        n_improved=int(sum(1 for d in diffs if d > 0)),
        n_declined=int(sum(1 for d in diffs if d < 0)),
        median_delta_wf1=float(np.median(diffs)) if diffs else 0.0,
        min_delta_wf1=float(min(diffs)) if diffs else 0.0,
        max_delta_wf1=float(max(diffs)) if diffs else 0.0,
        leave_one_out_min=float(min(loso)) if loso else None,
        leave_one_out_max=float(max(loso)) if loso else None,
        sign_flip_pvalue=exact_sign_flip_pvalue(diffs) if diffs else 1.0,
        sign_test_pvalue=exact_sign_test_pvalue(diffs) if diffs else 1.0,
    )


def exact_sign_flip_pvalue(diffs):
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    obs = abs(float(d.mean()))
    if n <= 16:
        count = 0
        total = 1 << n
        for mask in range(total):
            signs = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(n)])
            if abs(float((signs * d).mean())) >= obs - 1e-12:
                count += 1
        return float(count / total)
    rng = np.random.RandomState(42)
    sims = 20000
    signs = rng.choice([-1.0, 1.0], size=(sims, n))
    extreme = int(np.count_nonzero(np.abs((signs * d).mean(axis=1)) >= obs - 1e-12))
    return float((extreme + 1) / (sims + 1))


def exact_sign_test_pvalue(diffs):
    d = np.asarray(diffs, dtype=np.float64)
    nz = d[d != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    k = int(np.sum(nz > 0))
    m = max(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m, n + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def evaluate_external_predictions(
    test_runs,
    val_runs=None,
    cluster_key="vid",
    n_draws=10000,
    seed=42,
    filter_score_key=None,
    filter_coverage=0.40,
):
    per_seed = []
    skip_runs = []
    default_pred_runs = []
    validate_cluster_ids(test_runs, cluster_key)
    if val_runs is not None:
        validate_cluster_ids(val_runs, cluster_key)

    val_pooled_ag = (
        pooled_break_even_stats(val_runs, group="agree", admitted_only=False)
        if val_runs is not None
        else None
    )
    val_be_ci = (
        validation_breakeven_ci(
            val_runs,
            cluster_key=cluster_key,
            draws=n_draws,
            seed=seed,
            admitted_only=False,
        )
        if val_runs is not None
        else None
    )

    test_pooled_ag = pooled_break_even_stats(test_runs, group="agree", admitted_only=False)
    test_pooled_dis = pooled_break_even_stats(test_runs, group="disagree", admitted_only=False)

    for t_rows in test_runs:
        y = np.asarray([int(r["label"]) for r in t_rows], dtype=np.int64)
        b = np.asarray([int(r["reference_prediction"]) for r in t_rows], dtype=np.int64)
        f = np.asarray([int(r["prediction"]) for r in t_rows], dtype=np.int64)
        l = np.asarray([int(r.get("llm_label", -1)) for r in t_rows], dtype=np.int64)
        valid = np.asarray([bool(r.get("valid", True)) for r in t_rows], dtype=bool)
        agree = valid & (b == l)
        skip = np.where(agree, b, f)

        ag_st = break_even_stats(y, b, f, agree)
        dis_st = break_even_stats(y, b, f, valid & ~agree)
        tot_h = ag_st["harms"] + dis_st["harms"]
        cb_share = float(100.0 * ag_st["harms"] / tot_h) if tot_h > 0 else 0.0
        def_wf1 = _wf1(y, f)
        skip_wf1 = _wf1(y, skip)
        per_seed.append(
            dict(
                agreement_share_pct=float(100.0 * agree.mean()) if len(t_rows) else 0.0,
                agree=ag_st,
                disagree=dis_st,
                consensus_breaking_share_pct=cb_share,
                default_wf1=def_wf1,
                skip_wf1=skip_wf1,
                delta_wf1=skip_wf1 - def_wf1,
            )
        )
        skip_runs.append(
            [dict(row, prediction=int(pred)) for row, pred in zip(t_rows, skip)]
        )
        default_pred_runs.append(f.tolist())

    def _mean(key):
        return float(np.mean([p[key] for p in per_seed])) if per_seed else 0.0

    tot_h_pooled = test_pooled_ag["total_harms"] + test_pooled_dis["total_harms"]
    cb_share_pooled = (
        float(100.0 * test_pooled_ag["total_harms"] / tot_h_pooled)
        if tot_h_pooled > 0
        else 0.0
    )

    ci = (
        paired_multiseed_cluster_bootstrap_wf1_diff(
            skip_runs,
            default_pred_runs,
            cluster_key=cluster_key,
            n_draws=n_draws,
            seed=seed,
        )
        if skip_runs and skip_runs[0]
        else None
    )
    ext_filter = external_filter_replay(
        test_runs,
        score_key=filter_score_key,
        coverage=filter_coverage,
        cluster_key=cluster_key,
        draws=n_draws,
        seed=seed,
    )
    mean_test_turns = float(np.mean([len(rows) for rows in test_runs])) if test_runs else 0.0
    forecast_delta_acc = None
    if val_pooled_ag is not None and val_pooled_ag["total_count"] and mean_test_turns:
        forecast_delta_acc = forecast_skip_accuracy(
            val_pooled_ag, test_pooled_ag["count"], mean_test_turns,
        )["pred_delta_acc"]
    return dict(
        n_seeds=len(per_seed),
        agreement_share_pct=_mean("agreement_share_pct"),
        forecast_delta_acc=forecast_delta_acc,
        observed_delta_acc=(
            100 * (test_pooled_ag["harms"] - test_pooled_ag["repairs"]) / mean_test_turns
            if mean_test_turns else None
        ),
        val_seeds_harm_gt_repair=(
            val_pooled_ag["seeds_harm_gt_repair"] if val_pooled_ag is not None else None
        ),
        val_pooled_agreements=val_pooled_ag,
        val_breakeven_ci=val_be_ci,
        agree_ref_acc_pct=test_pooled_ag["ref_acc"],
        agree_repair_rate_pct=test_pooled_ag["repair_rate"],
        agree_harm_rate_pct=test_pooled_ag["harm_rate"],
        agree_ceiling_pct=test_pooled_ag["ceiling"],
        agree_repairs_per_run=test_pooled_ag["repairs"],
        agree_harms_per_run=test_pooled_ag["harms"],
        agree_net_per_100=test_pooled_ag["net_per_100"],
        consensus_breaking_share_pct=cb_share_pooled,
        consensus_breaking_share_per_seed_mean_pct=_mean("consensus_breaking_share_pct"),
        default_wf1=_mean("default_wf1"),
        default_wf1_sd=(
            float(np.std([p["default_wf1"] for p in per_seed], ddof=1))
            if len(per_seed) > 1
            else 0.0
        ),
        skip_wf1=_mean("skip_wf1"),
        skip_wf1_sd=(
            float(np.std([p["skip_wf1"] for p in per_seed], ddof=1))
            if len(per_seed) > 1
            else 0.0
        ),
        delta_wf1=_mean("delta_wf1"),
        skip_minus_default_ci=ci,
        filter_replay=ext_filter,
        per_seed=per_seed,
    )

