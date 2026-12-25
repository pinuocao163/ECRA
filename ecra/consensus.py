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


def accept_reject_harm_breakdown(rows, delta_rho=0.60, delta_gamma=0.85):
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    base = np.asarray([r["reference_prediction"] for r in rows], dtype=np.int64)
    final = np.asarray([r["prediction"] for r in rows], dtype=np.int64)
    valid = np.asarray([bool(r.get("valid", True)) for r in rows], dtype=bool)
    rho = np.asarray([float(r.get("rho", 0.0)) for r in rows], dtype=np.float64)
    gamma = np.asarray([float(r.get("gamma", 0.0)) for r in rows], dtype=np.float64)
    llm = np.asarray([int(r.get("llm_label", -1)) for r in rows], dtype=np.int64)

    would_admit = valid & (rho >= delta_rho) & (gamma >= delta_gamma)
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


def validation_check_error_bound(n, theta):
    n = int(n)
    theta = float(theta)
    if n <= 0 or theta <= 0.5:
        return dict(hoeffding_bound=1.0, exact_prob=1.0)
    hoeffding = math.exp(-2.0 * n * (theta - 0.5) ** 2)
    exact = sum(
        math.comb(n, k) * (theta ** k) * ((1.0 - theta) ** (n - k))
        for k in range(n // 2 + 1)
    )
    return dict(hoeffding_bound=float(hoeffding), exact_prob=float(exact))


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


def replay_policies(rows, val_rows=None, kappa_grid=None, kappa=None, eps=1e-4, shuffle_seed=42):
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
    if k_keep > 0 and admitted.any():
        adm_idx = np.flatnonzero(admitted)
        order = adm_idx[np.argsort(margin[adm_idx])]
        chosen = order[: min(k_keep, len(order))]
        skip_margin_preds[chosen] = final[chosen]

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
            best_k, best_v = 0.0, -1.0
            for k in kappa_grid:
                comb = (1.0 - k) * log_base + k * log_llm
                pred_k = np.where(admitted, comb.argmax(axis=-1), base)
                sc = _wf1(labels, pred_k)
                if sc > best_v:
                    best_k, best_v = float(k), sc
            selected_on = "test_fallback"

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
    agree = np.asarray([1.0 if r.get("agreement", False) else 0.0 for r in rows], dtype=np.float64)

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
):
    tr_adm = [r for r in train_rows if r.get("admitted", False)]
    te_adm_mask = np.asarray([bool(r.get("admitted", False)) for r in test_rows], dtype=bool)
    y_te = np.asarray([r["label"] for r in test_rows], dtype=np.int64)
    b_te = np.asarray([r["reference_prediction"] for r in test_rows], dtype=np.int64)
    f_te = np.asarray([r["prediction"] for r in test_rows], dtype=np.int64)

    if tune_threshold is None:
        tune_threshold = level in ("a", "b", "b+", "c") and val_rows is not None

    if len(tr_adm) < 5 or not te_adm_mask.any():
        return dict(
            weighted_f1=_wf1(y_te, f_te),
            macro_f1=_mf1(y_te, f_te),
            coverage=float(100.0 * te_adm_mask.mean()),
            threshold=0.0,
            feature_dim=0,
        )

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
    return dict(
        weighted_f1=_wf1(y_te, preds),
        macro_f1=_mf1(y_te, preds),
        coverage=float(100.0 * update.mean()),
        threshold=theta,
        feature_dim=int(X_tr_raw.shape[1]),
    )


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
        agree = np.asarray([1.0 if r.get("agreement", False) else 0.0 for r in rows], dtype=np.float64)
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
        return dict(
            weighted_f1=wf1_val,
            macro_f1=_mf1(y_te, b_te),
            adopt_rate=0.0,
            retention_pct=0.0,
            threshold=0.5,
            feature_dim=0,
        )

    X_tr_raw = _router_features(tr_dis, feature_set=feature_set)
    y_tr = np.asarray([1 if r["llm_label"] == r["label"] else 0 for r in tr_dis], dtype=np.int64)
    X_te_raw = _router_features(test_rows, feature_set=feature_set)

    if len(np.unique(y_tr)) < 2:
        adopt = dis_te & (y_tr[0] == 1)
        preds = np.where(adopt, l_te, b_te)
        return dict(
            weighted_f1=_wf1(y_te, preds),
            macro_f1=_mf1(y_te, preds),
            adopt_rate=float(100.0 * adopt.sum() / max(dis_te.sum(), 1)),
            retention_pct=None,
            threshold=0.5,
            feature_dim=int(X_tr_raw.shape[1]),
        )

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

    return dict(
        weighted_f1=wf1_val,
        macro_f1=_mf1(y_te, preds),
        adopt_rate=float(100.0 * adopt.sum() / max(dis_te.sum(), 1)),
        retention_pct=retention,
        threshold=threshold,
        feature_dim=int(X_tr_raw.shape[1]),
    )


def matched_rate_disagreement_adoption(val_rows, test_rows):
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
        return dict(
            threshold=thr,
            adopt_rate_pct=float(100.0 * adopt.sum() / max(dis_te.sum(), 1)),
            precision_pct=prec,
            weighted_f1=_wf1(y_te, preds),
            repairs=st["repairs"],
            harms=st["harms"],
        )

    ecra_prec = float(100.0 * (l_te[ecra_adopt] == y_te[ecra_adopt]).mean()) if ecra_adopt.any() else 0.0
    return dict(
        ecra_dis=dict(
            adopt_rate_pct=100.0 * target_rate,
            precision_pct=ecra_prec,
            weighted_f1=_wf1(y_te, np.where(dis_te, f_te, b_te)),
        ),
        gamma_threshold=_eval_rule(lambda rs: np.asarray([float(r.get("gamma", 0.0)) for r in rs])),
        p_llm_threshold=_eval_rule(_p_llm),
    )


def conditional_calibration_audit(train_rows, test_rows, n_splits=5, seed=42):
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
        return dict(
            gap_pp=100.0 * (g_d - acc_d),
            built_in_term_pp=100.0 * (g_d + p_d - 1.0),
            both_wrong_term_pp=100.0 * w_d,
            ece_agree=_ece_10bin(g[agree], llm_ok[agree]) if agree.any() else 0.0,
            ece_disagree=_ece_10bin(g[dis], llm_ok[dis]),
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

    adm_tr = [r for r in train_rows if r.get("admitted", False)] if train_rows else adm_te
    recal = {}
    if len(adm_tr) >= n_splits:
        vids = np.asarray(sorted({str(r["vid"]) for r in adm_tr}))
        if vids.size >= n_splits:
            lg = _safe_logit([r["gamma"] for r in adm_tr])
            ag = np.asarray([1.0 if r["reference_prediction"] == r.get("llm_label", -1) else 0.0 for r in adm_tr])
            mg = np.asarray([float(r.get("reference_margin", 0.0)) for r in adm_tr])
            rh = np.asarray([float(r.get("rho", 0.0)) for r in adm_tr])
            yk = np.asarray([1 if r.get("llm_label", -1) == r["label"] else 0 for r in adm_tr], dtype=np.int64)
            vid_arr = np.asarray([str(r["vid"]) for r in adm_tr])

            feature_sets = {
                "gamma_only": lg.reshape(-1, 1),
                "gamma_plus_agree": np.column_stack([lg, ag, lg * ag]),
                "full": np.column_stack([lg, ag, lg * ag, mg, rh]),
            }
            for fname, X in feature_sets.items():
                oof_p = np.zeros(len(adm_tr), dtype=np.float64)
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
                ag_m = ag == 1.0
                di_m = ag == 0.0
                recal[fname] = dict(
                    brier_agree=float(np.mean((oof_p[ag_m] - yk[ag_m]) ** 2)) if ag_m.any() else None,
                    brier_disagree=float(np.mean((oof_p[di_m] - yk[di_m]) ** 2)) if di_m.any() else None,
                    nll_agree=float(log_loss(yk[ag_m], np.clip(oof_p[ag_m], 1e-6, 1 - 1e-6), labels=[0, 1])) if ag_m.any() else None,
                    nll_disagree=float(log_loss(yk[di_m], np.clip(oof_p[di_m], 1e-6, 1 - 1e-6), labels=[0, 1])) if di_m.any() else None,
                )

    return dict(
        gap_decomposition=_split_gap(),
        fixed_confidence_bin_gaps_pp=bins_out,
        recalibration_5fold=recal,
    )


def recognizer_degradation_sweep(
    rows, val_agree_stats, noise_scales=(0.0, 0.5, 1.0, 1.5, 2.0), seed=42, val_rows=None
):
    base_z = np.asarray([r["base_logits"] for r in rows], dtype=np.float64)
    rel_z = np.asarray([r["rel_logits"] for r in rows], dtype=np.float64)
    eta = np.asarray([float(r.get("eta", 0.0)) for r in rows], dtype=np.float64)
    adm = np.asarray([bool(r.get("admitted", False)) for r in rows], dtype=bool)
    llm = np.asarray([int(r.get("llm_label", -1)) for r in rows], dtype=np.int64)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    p_star_val = float(val_agree_stats["ceiling"]) if val_agree_stats.get("ceiling") is not None else None

    rng = np.random.RandomState(seed)
    unit_noise = rng.randn(*base_z.shape)
    logit_std = float(base_z.std()) if base_z.size else 1.0

    has_val = val_rows is not None and len(val_rows) > 0 and "base_logits" in val_rows[0]
    if has_val:
        v_base_z = np.asarray([r["base_logits"] for r in val_rows], dtype=np.float64)
        v_adm = np.asarray([bool(r.get("admitted", False)) for r in val_rows], dtype=bool)
        v_llm = np.asarray([int(r.get("llm_label", -1)) for r in val_rows], dtype=np.int64)
        v_labels = np.asarray([r["label"] for r in val_rows], dtype=np.int64)
        v_unit_noise = rng.randn(*v_base_z.shape)
        v_logit_std = float(v_base_z.std()) if v_base_z.size else 1.0

    levels = []
    errors = []
    sign_ok = 0
    val_errors = []
    val_sign_ok = 0
    for idx, scale in enumerate(noise_scales, start=1):
        z_deg = base_z + scale * logit_std * unit_noise
        b_deg = z_deg.argmax(axis=-1)
        comb = (1.0 - eta[:, None]) * z_deg + eta[:, None] * rel_z
        f_deg = np.where(adm, comb.argmax(axis=-1), b_deg)
        agree = adm & (b_deg == llm)
        skip_pred = np.where(agree, b_deg, f_deg)
        st = break_even_stats(labels, b_deg, f_deg, agree)
        fc = forecast_skip_accuracy(
            val_agree_stats, st["count"], len(labels), test_agree_acc=st["ref_acc"] / 100.0
        )
        obs_dacc = float(100.0 * (accuracy_score(labels, skip_pred) - accuracy_score(labels, f_deg)))
        obs_dwf1 = float(_wf1(labels, skip_pred) - _wf1(labels, f_deg))
        pred_dacc = fc["pred_delta_acc"]
        errors.append(abs(pred_dacc - obs_dacc))
        if (pred_dacc >= 0 and obs_dacc >= 0) or (pred_dacc < 0 and obs_dacc < 0):
            sign_ok += 1
        level_entry = dict(
            level=f"L{idx}",
            noise_scale=float(scale),
            agree_count=st["count"],
            p=st["ref_acc"],
            r=st["repair_rate"],
            q=st["harm_rate"],
            pred_delta_acc=pred_dacc,
            obs_delta_acc=obs_dacc,
            obs_delta_wf1=obs_dwf1,
        )
        if has_val:
            vz_deg = v_base_z + scale * v_logit_std * v_unit_noise
            vb_deg = vz_deg.argmax(axis=-1)
            v_agree = v_adm & (vb_deg == v_llm)
            p_val = float(100.0 * (vb_deg[v_agree] == v_labels[v_agree]).mean()) if v_agree.any() else 0.0
            v_fc = forecast_skip_accuracy(
                val_agree_stats, st["count"], len(labels), test_agree_acc=p_val / 100.0
            )
            v_pred_dacc = v_fc["pred_delta_acc"]
            val_errors.append(abs(v_pred_dacc - obs_dacc))
            if (v_pred_dacc >= 0 and obs_dacc >= 0) or (v_pred_dacc < 0 and obs_dacc < 0):
                val_sign_ok += 1
            level_entry["p_val"] = p_val
            level_entry["val_pred_delta_acc"] = v_pred_dacc
        levels.append(level_entry)

    p_cross = None
    for a, b in zip(levels, levels[1:]):
        if (a["obs_delta_acc"] >= 0 > b["obs_delta_acc"]) or (a["obs_delta_acc"] < 0 <= b["obs_delta_acc"]):
            denom = b["obs_delta_acc"] - a["obs_delta_acc"]
            t = -a["obs_delta_acc"] / denom if abs(denom) > 1e-12 else 0.5
            p_cross = float(a["p"] + t * (b["p"] - a["p"]))
            break

    result = dict(
        val_ceiling_pct=p_star_val,
        p_cross_pct=p_cross,
        sign_correct=sign_ok,
        total_levels=len(levels),
        mae_pp=float(np.mean(errors)) if errors else 0.0,
        levels=levels,
    )
    if has_val:
        result["val_sign_correct"] = val_sign_ok
        result["val_mae_pp"] = float(np.mean(val_errors)) if val_errors else 0.0
    return result


def bonferroni_alpha(family_size=9, alpha=0.05):
    return float(alpha / max(int(family_size), 1))


def cluster_bootstrap_wf1_diff(rows_a, preds_b, cluster_key="vid", n_draws=10000, alpha=0.05, seed=42):
    labels = np.asarray([r["label"] for r in rows_a], dtype=np.int64)
    preds_a = np.asarray([r["prediction"] for r in rows_a], dtype=np.int64)
    preds_b = np.asarray(preds_b, dtype=np.int64)
    clusters = np.asarray([str(r.get(cluster_key, r["vid"])) for r in rows_a])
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
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= obs - 1e-12))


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
):
    per_seed = []
    pooled_skip_rows = []
    pooled_default_preds = []
    val_harm_gt_repair = 0

    if val_runs is not None:
        for v_rows in val_runs:
            valid_v = [r for r in v_rows if r.get("valid", True)]
            if not valid_v:
                continue
            y = np.asarray([int(r["label"]) for r in valid_v], dtype=np.int64)
            b = np.asarray([int(r["reference_prediction"]) for r in valid_v], dtype=np.int64)
            f = np.asarray([int(r["prediction"]) for r in valid_v], dtype=np.int64)
            l = np.asarray([int(r["llm_label"]) for r in valid_v], dtype=np.int64)
            st = break_even_stats(y, b, f, b == l)
            if st["harms"] > st["repairs"]:
                val_harm_gt_repair += 1

    for s_idx, t_rows in enumerate(test_runs):
        valid_t = [r for r in t_rows if r.get("valid", True)]
        y = np.asarray([int(r["label"]) for r in valid_t], dtype=np.int64)
        b = np.asarray([int(r["reference_prediction"]) for r in valid_t], dtype=np.int64)
        f = np.asarray([int(r["prediction"]) for r in valid_t], dtype=np.int64)
        l = np.asarray([int(r["llm_label"]) for r in valid_t], dtype=np.int64)
        agree = b == l
        skip = np.where(agree, b, f)

        ag_st = break_even_stats(y, b, f, agree)
        dis_st = break_even_stats(y, b, f, ~agree)
        tot_h = ag_st["harms"] + dis_st["harms"]
        cb_share = float(100.0 * ag_st["harms"] / tot_h) if tot_h > 0 else 0.0
        def_wf1 = _wf1(y, f)
        skip_wf1 = _wf1(y, skip)
        per_seed.append(
            dict(
                agreement_share_pct=float(100.0 * agree.mean()) if len(valid_t) else 0.0,
                agree=ag_st,
                disagree=dis_st,
                consensus_breaking_share_pct=cb_share,
                default_wf1=def_wf1,
                skip_wf1=skip_wf1,
                delta_wf1=skip_wf1 - def_wf1,
            )
        )
        for r, sp in zip(valid_t, skip.tolist()):
            pooled_skip_rows.append(
                dict(
                    vid=str(r["vid"]),
                    series=str(r.get("series", r["vid"])),
                    label=int(r["label"]),
                    prediction=int(sp),
                )
            )
        pooled_default_preds.extend(f.tolist())

    def _mean(key):
        return float(np.mean([p[key] for p in per_seed])) if per_seed else 0.0

    def _ag_mean(key):
        vals = [p["agree"][key] for p in per_seed if p["agree"][key] is not None]
        return float(np.mean(vals)) if vals else None

    eff_cluster = (
        cluster_key
        if (pooled_skip_rows and cluster_key in pooled_skip_rows[0])
        else "vid"
    )
    ci = (
        cluster_bootstrap_wf1_diff(
            pooled_skip_rows,
            pooled_default_preds,
            cluster_key=eff_cluster,
            n_draws=n_draws,
            seed=seed,
        )
        if pooled_skip_rows
        else None
    )
    return dict(
        n_seeds=len(per_seed),
        agreement_share_pct=_mean("agreement_share_pct"),
        val_seeds_harm_gt_repair=(
            f"{val_harm_gt_repair}/{len(val_runs)}" if val_runs is not None else None
        ),
        agree_ref_acc_pct=_ag_mean("ref_acc"),
        agree_repair_rate_pct=_ag_mean("repair_rate"),
        agree_harm_rate_pct=_ag_mean("harm_rate"),
        agree_ceiling_pct=_ag_mean("ceiling"),
        agree_repairs_per_run=_ag_mean("repairs"),
        agree_harms_per_run=_ag_mean("harms"),
        agree_net_per_100=_ag_mean("net_per_100"),
        consensus_breaking_share_pct=_mean("consensus_breaking_share_pct"),
        default_wf1=_mean("default_wf1"),
        skip_wf1=_mean("skip_wf1"),
        delta_wf1=_mean("delta_wf1"),
        skip_minus_default_ci=ci,
        per_seed=per_seed,
    )

