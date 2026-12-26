#!/usr/bin/env python3
"""Stage 8 (Local CPU): Targeted ablations on cached Qwen2.5-3B-Instruct data.

Runs 3 lightweight analyses (no GPU required):
  1. Soft/partial length deconfounding sweep: h_gamma = h - gamma * (h @ U) @ U.T
     across gamma in {0.0, 0.25, 0.50, 0.75, 0.90, 1.0} at the selected layer (L26)
     for all 3 trajectory anchors (pre_box, answer_end, mean_pool).
  2. 20-split GSM8K ID CRC finite-sample verification (300 cal / 300 test_id).
  3. MATH-500 difficulty-level breakdown (Levels 1-5).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, pointbiserialr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.common.conformal import (  # noqa: E402
    FusedStepScorer,
    agreement_scores,
    build_prefix_arrays,
    calibrate_crc_threshold,
    default_lambda_grid,
    evaluate_stopping_policy,
    probe_only_scores,
)
from scripts.common.probes import (  # noqa: E402
    TemperatureScaler,
    compute_brier,
    compute_ece,
    fit_length_subspace,
    length_matched_auroc,
    safe_auroc,
)
from scripts.common.schema import (  # noqa: E402
    TRAJ_ANCHOR_NAMES,
    load_hidden_states_npz,
    load_jsonl,
)


def _extract_tabular(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    q = len(records)
    n = len(records[0]["trajectories"])
    labels = np.zeros((q, n), dtype=np.int64)
    lens = np.zeros((q, n), dtype=np.float64)
    qids: list[str] = []
    levels: list[str] = []

    for i, rec in enumerate(records):
        qids.append(rec["question_id"])
        levels.append(str(rec.get("level", "unknown")))
        for j, tr in enumerate(rec["trajectories"]):
            labels[i, j] = int(bool(tr["is_correct"]))
            lens[i, j] = float(tr["token_len"])

    return {
        "qids": np.asarray(qids, dtype=str),
        "levels": np.asarray(levels, dtype=str),
        "labels": labels,
        "lens": lens,
        "log_len": np.log1p(lens),
    }


def _align_npz(records: list[dict[str, Any]], npz: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    qid_to_idx = {str(q): i for i, q in enumerate(npz["question_ids"])}
    order = [qid_to_idx[r["question_id"]] for r in records]
    return {
        "layer_indices": npz["layer_indices"],
        "traj_states": npz["traj_states"][order].astype(np.float64),
    }


def _pearson_safe(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    r, _ = pearsonr(x, y)
    return float(r)


def _soft_project(H_std: np.ndarray, U: np.ndarray, gamma: float) -> np.ndarray:
    if gamma == 0.0 or U.shape[1] == 0:
        return H_std
    return H_std - gamma * ((H_std @ U) @ U.T)


def _eval_probs(
    probs: np.ndarray, labels: np.ndarray, lens: np.ndarray, log_len: np.ndarray, max_len_diff: int
) -> dict[str, Any]:
    lm_auc, lm_pairs = length_matched_auroc(probs, labels, lens, max_len_diff=max_len_diff)
    return {
        "auroc": safe_auroc(labels, probs),
        "lm_auroc": lm_auc,
        "lm_pairs": lm_pairs,
        "ece": compute_ece(probs, labels, n_bins=15),
        "brier": compute_brier(probs, labels),
        "r_pred_loglen": _pearson_safe(probs, log_len),
    }


def _parse_level_num(lvl: str) -> int:
    s = str(lvl).lower().replace("level", "").strip()
    try:
        return int(s)
    except ValueError:
        return -1


def run_soft_deconfounding(
    gsm_h: np.ndarray,
    math_h: np.ndarray,
    gsm_tab: dict[str, np.ndarray],
    math_tab: dict[str, np.ndarray],
    train_mask: np.ndarray,
    test_id_mask: np.ndarray,
    layer_pos: int,
    layer_idx: int,
    gammas: list[float],
    max_len_diff: int,
    c_val: float = 0.001,
) -> dict[str, Any]:
    """Sweep partial orthogonal projection strength gamma in [0, 1] at fixed layer."""
    n_gsm = gsm_tab["labels"].shape[1]
    groups_tr = np.repeat(np.where(train_mask)[0], n_gsm)
    y_tr = gsm_tab["labels"][train_mask].reshape(-1)
    Z_tr = gsm_tab["log_len"][train_mask].reshape(-1, 1)

    y_te = gsm_tab["labels"][test_id_mask].reshape(-1)
    lens_te = gsm_tab["lens"][test_id_mask].reshape(-1)
    logl_te = gsm_tab["log_len"][test_id_mask].reshape(-1)

    y_ood = math_tab["labels"].reshape(-1)
    lens_ood = math_tab["lens"].reshape(-1)
    logl_ood = math_tab["log_len"].reshape(-1)

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(np.zeros(len(y_tr)), y_tr, groups_tr))

    results: dict[str, list[dict[str, Any]]] = {}
    print(f"\n[Ablation 1] Soft deconfounding sweep at L{layer_idx} (C={c_val}):")
    for a_idx, a_name in enumerate(TRAJ_ANCHOR_NAMES):
        X_tr_raw = gsm_h[train_mask, :, layer_pos, a_idx, :].reshape(-1, gsm_h.shape[-1])
        X_te_raw = gsm_h[test_id_mask, :, layer_pos, a_idx, :].reshape(-1, gsm_h.shape[-1])
        X_ood_raw = math_h[:, :, layer_pos, a_idx, :].reshape(-1, math_h.shape[-1])

        scaler = StandardScaler().fit(X_tr_raw)
        X_tr_std = scaler.transform(X_tr_raw)
        X_te_std = scaler.transform(X_te_raw)
        X_ood_std = scaler.transform(X_ood_raw)
        U_len = fit_length_subspace(X_tr_std, Z_tr)

        rows: list[dict[str, Any]] = []
        for gamma in gammas:
            X_tr_g = _soft_project(X_tr_std, U_len, gamma)
            X_te_g = _soft_project(X_te_std, U_len, gamma)
            X_ood_g = _soft_project(X_ood_std, U_len, gamma)

            oof = np.empty(len(y_tr), dtype=np.float64)
            for f_tr, f_va in folds:
                clf_f = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")
                clf_f.fit(X_tr_g[f_tr], y_tr[f_tr])
                oof[f_va] = clf_f.predict_proba(X_tr_g[f_va])[:, 1]

            clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs").fit(X_tr_g, y_tr)
            t_sc = TemperatureScaler().fit(oof, y_tr)
            p_te = t_sc.transform(clf.predict_proba(X_te_g)[:, 1])
            p_ood = t_sc.transform(clf.predict_proba(X_ood_g)[:, 1])

            id_m = _eval_probs(p_te, y_te, lens_te, logl_te, max_len_diff)
            ood_m = _eval_probs(p_ood, y_ood, lens_ood, logl_ood, max_len_diff)
            rows.append(
                {
                    "gamma": float(gamma),
                    "temperature": float(t_sc.temperature),
                    "id": id_m,
                    "ood": ood_m,
                }
            )
            print(
                f"  {a_name:10s} g={gamma:.2f} | "
                f"ID AUC={id_m['auroc']:.3f} LM={id_m['lm_auroc']:.3f} ECE={id_m['ece']:.3f} r={id_m['r_pred_loglen']:+.3f} | "
                f"OOD AUC={ood_m['auroc']:.3f} LM={ood_m['lm_auroc']:.3f} ECE={ood_m['ece']:.3f} r={ood_m['r_pred_loglen']:+.3f}"
            )
        results[a_name] = rows

    return {"layer_idx": layer_idx, "c_val": c_val, "gammas": gammas, "anchors": results}


def run_multiseed_id_crc(
    gsm_recs: list[dict[str, Any]],
    preds: dict[str, np.ndarray],
    alphas: list[float],
    n_splits: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify CRC finite-sample bound across 20 random 300/300 splits of non-train GSM8K."""
    gsm_id_map = {str(q): i for i, q in enumerate(preds["gsm_qids"])}
    gsm_order = [gsm_id_map[r["question_id"]] for r in gsm_recs]
    train_ids = set(str(x) for x in preds["train_ids"])

    tr_idx = [i for i, r in enumerate(gsm_recs) if r["question_id"] in train_ids]
    pool_idx = [i for i, r in enumerate(gsm_recs) if r["question_id"] not in train_ids]
    gsm_tr = [gsm_recs[i] for i in tr_idx]
    gsm_pool = [gsm_recs[i] for i in pool_idx]
    pool_n = len(gsm_pool)
    cal_n = pool_n // 2
    lam_grid = default_lambda_grid(201)

    # Precompute full score matrices on the 600-question held-out pool once.
    base_pool = build_prefix_arrays(gsm_pool)
    pool_scores: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {
        "esc_agreement": (agreement_scores(base_pool), base_pool)
    }

    for name, suffix, fused in (
        ("raw_probe_crc", "raw_probe", False),
        ("deconf_proj_crc", "deconf_proj", False),
        ("raw_fused_crc", "raw_probe", True),
        ("deconf_fused_crc", "deconf_proj", True),
    ):
        p_all = preds[f"gsm_{suffix}"][gsm_order]
        pref_pool = build_prefix_arrays(gsm_pool, p_all[pool_idx])
        if fused:
            pref_tr = build_prefix_arrays(gsm_tr, p_all[tr_idx])
            sc = FusedStepScorer().fit(pref_tr).predict(pref_pool)
        else:
            sc = probe_only_scores(pref_pool)
        pool_scores[name] = (sc, pref_pool)

    rng = np.random.default_rng(seed + 999)
    perms = [rng.permutation(pool_n) for _ in range(n_splits)]

    out: dict[str, list[dict[str, float]]] = {}
    print(f"\n[Ablation 2] {n_splits}-split ID CRC check ({cal_n} cal / {pool_n - cal_n} test):")
    for name, (sc_pool, pref_pool) in pool_scores.items():
        lc = pref_pool["leader_correct"]
        fc = pref_pool["full_correct"]
        tl = pref_pool["token_lens"]
        rows: list[dict[str, float]] = []
        for alpha in alphas:
            errs, accs, toks, savs, lams = [], [], [], [], []
            for perm in perms:
                c_i = perm[:cal_n]
                t_i = perm[cal_n:]
                lam = calibrate_crc_threshold(sc_pool[c_i], lc[c_i], fc[c_i], alpha, lambda_grid=lam_grid)
                ev = evaluate_stopping_policy(sc_pool[t_i], lc[t_i], fc[t_i], tl[t_i], lam, n_bootstrap=0)
                errs.append(float(ev["excess_error"]))
                accs.append(float(ev["accuracy"]))
                toks.append(float(ev["avg_tokens"]))
                savs.append(float(ev["token_savings_pct"]))
                lams.append(lam)
            rows.append(
                {
                    "alpha": alpha,
                    "lambda_mean": float(np.mean(lams)),
                    "excess_error_mean": float(np.mean(errs)),
                    "excess_error_std": float(np.std(errs)),
                    "accuracy_mean": float(np.mean(accs)),
                    "avg_tokens_mean": float(np.mean(toks)),
                    "token_savings_mean": float(np.mean(savs)),
                }
            )
        out[name] = rows
        r05 = next(r for r in rows if abs(r["alpha"] - 0.05) < 1e-9)
        r02 = next(r for r in rows if abs(r["alpha"] - 0.02) < 1e-9)
        print(
            f"  {name:18s} | a=0.02: err={r02['excess_error_mean']:.3f}+-{r02['excess_error_std']:.3f} sav={r02['token_savings_mean']:.1f}% "
            f"| a=0.05: err={r05['excess_error_mean']:.3f}+-{r05['excess_error_std']:.3f} sav={r05['token_savings_mean']:.1f}%"
        )
    return {"n_splits": n_splits, "cal_n": cal_n, "test_n": pool_n - cal_n, "policies": out}


def run_math500_level_breakdown(
    math_recs: list[dict[str, Any]],
    preds: dict[str, np.ndarray],
    conf_res: dict[str, Any],
    max_len_diff: int,
) -> list[dict[str, Any]]:
    """Stratify MATH-500 probe and CRC performance across difficulty Levels 1-5."""
    math_id_map = {str(q): i for i, q in enumerate(preds["math_qids"])}
    math_order = [math_id_map[r["question_id"]] for r in math_recs]
    base = build_prefix_arrays(math_recs)
    levels = np.array([_parse_level_num(r.get("level", "")) for r in math_recs])

    probe_arrays = {
        "surface_only": preds["math_surface_only"][math_order],
        "raw_probe": preds["math_raw_probe"][math_order],
        "deconf_proj": preds["math_deconf_proj"][math_order],
        "deconf_reweight": preds["math_deconf_reweight"][math_order],
    }

    # Grab frozen GSM8K-calibrated thresholds at alpha=0.02 and 0.05.
    target_alphas = (0.02, 0.05)
    lam_lookup: dict[tuple[str, float], float] = {}
    for pol in ("esc_agreement", "raw_probe_crc", "deconf_proj_crc"):
        for row in conf_res["policies"][pol]["crc"]:
            for ta in target_alphas:
                if abs(row["alpha"] - ta) < 1e-9:
                    lam_lookup[(pol, ta)] = float(row["lambda"])

    rows: list[dict[str, Any]] = []
    print("\n[Ablation 3] MATH-500 difficulty-level breakdown:")
    for lv in sorted(x for x in np.unique(levels) if x > 0):
        q_mask = levels == lv
        sub_recs = [r for r, m in zip(math_recs, q_mask) if m]
        y_flat = base["traj_correct"][q_mask].reshape(-1).astype(np.int64)
        l_flat = base["token_lens"][q_mask].reshape(-1)
        logl_flat = np.log1p(l_flat)

        r_pb = float(pointbiserialr(y_flat, logl_flat)[0]) if len(np.unique(y_flat)) >= 2 else float("nan")
        entry: dict[str, Any] = {
            "level": int(lv),
            "n_questions": int(q_mask.sum()),
            "pass1": float(y_flat.mean()),
            "maj_vote": float(base["full_correct"][q_mask].mean()),
            "token_len_mean": float(l_flat.mean()),
            "token_len_median": float(np.median(l_flat)),
            "r_correct_loglen": r_pb,
            "probes": {},
            "crc": {},
        }

        for m_name, p_mat in probe_arrays.items():
            p_flat = p_mat[q_mask].reshape(-1)
            entry["probes"][m_name] = _eval_probs(p_flat, y_flat, l_flat, logl_flat, max_len_diff)

        for pol, p_key in (
            ("esc_agreement", None),
            ("raw_probe_crc", "raw_probe"),
            ("deconf_proj_crc", "deconf_proj"),
        ):
            sub_pref = build_prefix_arrays(sub_recs, probe_arrays[p_key][q_mask] if p_key else None)
            sc = agreement_scores(sub_pref) if p_key is None else probe_only_scores(sub_pref)
            entry["crc"][pol] = {}
            for ta in target_alphas:
                lam = lam_lookup[(pol, ta)]
                ev = evaluate_stopping_policy(
                    sc, sub_pref["leader_correct"], sub_pref["full_correct"], sub_pref["token_lens"], lam, n_bootstrap=0
                )
                entry["crc"][pol][f"alpha_{ta:.2f}"] = {
                    "excess_error": float(ev["excess_error"]),
                    "accuracy": float(ev["accuracy"]),
                    "token_savings_pct": float(ev["token_savings_pct"]),
                }

        rp = entry["probes"]["raw_probe"]
        dp = entry["probes"]["deconf_proj"]
        print(
            f"  L{lv} (n={entry['n_questions']:3d}) pass1={entry['pass1']:.3f} maj={entry['maj_vote']:.3f} "
            f"len={entry['token_len_mean']:5.0f} r={r_pb:+.3f} | "
            f"raw={rp['auroc']:.3f}(ECE={rp['ece']:.3f}) dec={dp['auroc']:.3f}(ECE={dp['ece']:.3f})"
        )
        rows.append(entry)
    return rows


def _train_soft_probe_preds(
    gsm_h: np.ndarray,
    math_h: np.ndarray,
    gsm_tab: dict[str, np.ndarray],
    train_mask: np.ndarray,
    layer_pos: int,
    anchor_idx: int,
    gamma: float,
    confound_mode: str = "linear",
    c_val: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Fit soft-deconfounded probe on train_probe and return full (gsm, math) probs."""
    q_gsm, n_gsm = gsm_tab["labels"].shape
    q_math = math_h.shape[0]
    groups_tr = np.repeat(np.where(train_mask)[0], n_gsm)
    y_tr = gsm_tab["labels"][train_mask].reshape(-1)
    logl_tr = gsm_tab["log_len"][train_mask].reshape(-1, 1)
    Z_tr = np.hstack([logl_tr, logl_tr ** 2]) if confound_mode == "quadratic" else logl_tr

    X_tr_raw = gsm_h[train_mask, :, layer_pos, anchor_idx, :].reshape(-1, gsm_h.shape[-1])
    X_gsm_raw = gsm_h[:, :, layer_pos, anchor_idx, :].reshape(-1, gsm_h.shape[-1])
    X_math_raw = math_h[:, :, layer_pos, anchor_idx, :].reshape(-1, math_h.shape[-1])

    scaler = StandardScaler().fit(X_tr_raw)
    X_tr_std = scaler.transform(X_tr_raw)
    X_gsm_std = scaler.transform(X_gsm_raw)
    X_math_std = scaler.transform(X_math_raw)
    U = fit_length_subspace(X_tr_std, Z_tr)

    X_tr_g = _soft_project(X_tr_std, U, gamma)
    X_gsm_g = _soft_project(X_gsm_std, U, gamma)
    X_math_g = _soft_project(X_math_std, U, gamma)

    gkf = GroupKFold(n_splits=5)
    oof = np.empty(len(y_tr), dtype=np.float64)
    for f_tr, f_va in gkf.split(X_tr_g, y_tr, groups_tr):
        clf_f = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs").fit(X_tr_g[f_tr], y_tr[f_tr])
        oof[f_va] = clf_f.predict_proba(X_tr_g[f_va])[:, 1]

    clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs").fit(X_tr_g, y_tr)
    t_sc = TemperatureScaler().fit(oof, y_tr)
    p_gsm = t_sc.transform(clf.predict_proba(X_gsm_g)[:, 1]).reshape(q_gsm, n_gsm)
    p_math = t_sc.transform(clf.predict_proba(X_math_g)[:, 1]).reshape(q_math, math_h.shape[1])
    return p_gsm, p_math, float(t_sc.temperature), int(U.shape[1])


def run_partial_damping_crc(
    gsm_recs: list[dict[str, Any]],
    math_recs: list[dict[str, Any]],
    gsm_h: np.ndarray,
    math_h: np.ndarray,
    gsm_tab: dict[str, np.ndarray],
    preds: dict[str, np.ndarray],
    layer_pos: int,
    c_val: float = 0.001,
    seed: int = 42,
) -> dict[str, Any]:
    """End-to-end CRC evaluation for partial damping (gamma=0.50) and pre_box sweep."""
    alphas = [0.01, 0.02, 0.05, 0.10]
    lam_grid = default_lambda_grid(201)
    train_ids = set(str(x) for x in preds["train_ids"])
    cal_ids = set(str(x) for x in preds["cal_ids"])
    train_mask = np.array([r["question_id"] in train_ids for r in gsm_recs], dtype=bool)
    cal_idx = [i for i, r in enumerate(gsm_recs) if r["question_id"] in cal_ids]
    pool_idx = [i for i, r in enumerate(gsm_recs) if r["question_id"] not in train_ids]
    gsm_cal = [gsm_recs[i] for i in cal_idx]
    gsm_pool = [gsm_recs[i] for i in pool_idx]
    cal_n = len(gsm_pool) // 2

    rng_id = np.random.default_rng(seed + 999)
    id_perms = [rng_id.permutation(len(gsm_pool)) for _ in range(20)]
    rng_ood = np.random.default_rng(seed + 777)
    ood_perms = [rng_ood.permutation(len(math_recs)) for _ in range(10)]

    configs = [
        ("mean_pool_g050", "mean_pool", 0.50),
        ("pre_box_g000", "pre_box", 0.00),
        ("pre_box_g050", "pre_box", 0.50),
        ("pre_box_g100", "pre_box", 1.00),
    ]
    out: dict[str, Any] = {}
    print("\n[Ablation 4] End-to-end CRC for partial damping (alpha in [0.01, 0.02, 0.05, 0.10]):")
    for cfg_name, anchor_name, gamma in configs:
        a_idx = TRAJ_ANCHOR_NAMES.index(anchor_name)
        p_gsm, p_math, temp, rank = _train_soft_probe_preds(
            gsm_h, math_h, gsm_tab, train_mask, layer_pos, a_idx, gamma, "linear", c_val
        )
        pref_cal = build_prefix_arrays(gsm_cal, p_gsm[cal_idx])
        pref_pool = build_prefix_arrays(gsm_pool, p_gsm[pool_idx])
        pref_ood = build_prefix_arrays(math_recs, p_math)
        sc_cal = probe_only_scores(pref_cal)
        sc_pool = probe_only_scores(pref_pool)
        sc_ood = probe_only_scores(pref_ood)

        rows: list[dict[str, Any]] = []
        for alpha in alphas:
            # 20-split ID CRC
            id_errs, id_savs = [], []
            for perm in id_perms:
                c_i, t_i = perm[:cal_n], perm[cal_n:]
                lam_i = calibrate_crc_threshold(
                    sc_pool[c_i], pref_pool["leader_correct"][c_i], pref_pool["full_correct"][c_i], alpha, lam_grid
                )
                ev_i = evaluate_stopping_policy(
                    sc_pool[t_i], pref_pool["leader_correct"][t_i], pref_pool["full_correct"][t_i], pref_pool["token_lens"][t_i], lam_i, n_bootstrap=0
                )
                id_errs.append(float(ev_i["excess_error"]))
                id_savs.append(float(ev_i["token_savings_pct"]))

            # Zero-shot OOD (calibrated on the fixed 300-question cal split)
            lam_zs = calibrate_crc_threshold(
                sc_cal, pref_cal["leader_correct"], pref_cal["full_correct"], alpha, lam_grid
            )
            ev_zs = evaluate_stopping_policy(
                sc_ood, pref_ood["leader_correct"], pref_ood["full_correct"], pref_ood["token_lens"], lam_zs, n_bootstrap=0
            )

            # 50-sample target-domain recalibration on MATH-500 (10 repeats)
            rec_errs, rec_savs = [], []
            for perm in ood_perms:
                r_i, e_i = perm[:50], perm[50:]
                lam_r = calibrate_crc_threshold(
                    sc_ood[r_i], pref_ood["leader_correct"][r_i], pref_ood["full_correct"][r_i], alpha, lam_grid
                )
                ev_r = evaluate_stopping_policy(
                    sc_ood[e_i], pref_ood["leader_correct"][e_i], pref_ood["full_correct"][e_i], pref_ood["token_lens"][e_i], lam_r, n_bootstrap=0
                )
                rec_errs.append(float(ev_r["excess_error"]))
                rec_savs.append(float(ev_r["token_savings_pct"]))

            rows.append(
                {
                    "alpha": alpha,
                    "lambda_zeroshot": float(lam_zs),
                    "id_err_mean": float(np.mean(id_errs)),
                    "id_err_std": float(np.std(id_errs)),
                    "id_sav_mean": float(np.mean(id_savs)),
                    "ood_zeroshot_err": float(ev_zs["excess_error"]),
                    "ood_zeroshot_sav": float(ev_zs["token_savings_pct"]),
                    "ood_recal50_err_mean": float(np.mean(rec_errs)),
                    "ood_recal50_err_std": float(np.std(rec_errs)),
                    "ood_recal50_sav_mean": float(np.mean(rec_savs)),
                }
            )
        out[cfg_name] = {"anchor": anchor_name, "gamma": gamma, "temperature": temp, "rank": rank, "rows": rows}
        r02 = rows[1]
        r05 = rows[2]
        print(
            f"  {cfg_name:15s} | a=0.02: ID={r02['id_err_mean']:.3f}({r02['id_sav_mean']:.1f}%) "
            f"OOD_zs={r02['ood_zeroshot_err']:.3f}({r02['ood_zeroshot_sav']:.1f}%) recal50={r02['ood_recal50_err_mean']:.3f}({r02['ood_recal50_sav_mean']:.1f}%) "
            f"| a=0.05: ID={r05['id_err_mean']:.3f}({r05['id_sav_mean']:.1f}%) "
            f"OOD_zs={r05['ood_zeroshot_err']:.3f}({r05['ood_zeroshot_sav']:.1f}%) recal50={r05['ood_recal50_err_mean']:.3f}({r05['ood_recal50_sav_mean']:.1f}%)"
        )
    return out


def run_quadratic_subspace_ablation(
    gsm_h: np.ndarray,
    math_h: np.ndarray,
    gsm_tab: dict[str, np.ndarray],
    math_tab: dict[str, np.ndarray],
    train_mask: np.ndarray,
    test_id_mask: np.ndarray,
    layer_pos: int,
    max_len_diff: int,
    c_val: float = 0.001,
) -> list[dict[str, Any]]:
    """Compare linear (k=1) vs. quadratic (k=2) length subspace projection at L26."""
    y_te = gsm_tab["labels"][test_id_mask].reshape(-1)
    lens_te = gsm_tab["lens"][test_id_mask].reshape(-1)
    logl_te = gsm_tab["log_len"][test_id_mask].reshape(-1)

    y_ood = math_tab["labels"].reshape(-1)
    lens_ood = math_tab["lens"].reshape(-1)
    logl_ood = math_tab["log_len"].reshape(-1)

    rows: list[dict[str, Any]] = []
    print("\n[Ablation 5] Linear (k=1) vs. Quadratic (k=2) length subspace at L26:")
    for anchor_name in ("mean_pool", "pre_box"):
        a_idx = TRAJ_ANCHOR_NAMES.index(anchor_name)
        for mode in ("linear", "quadratic"):
            for gamma in (0.50, 1.00):
                p_gsm, p_math, temp, rank = _train_soft_probe_preds(
                    gsm_h, math_h, gsm_tab, train_mask, layer_pos, a_idx, gamma, mode, c_val
                )
                id_m = _eval_probs(p_gsm[test_id_mask].reshape(-1), y_te, lens_te, logl_te, max_len_diff)
                ood_m = _eval_probs(p_math.reshape(-1), y_ood, lens_ood, logl_ood, max_len_diff)
                rows.append(
                    {
                        "anchor": anchor_name,
                        "mode": mode,
                        "rank": rank,
                        "gamma": gamma,
                        "temperature": temp,
                        "id": id_m,
                        "ood": ood_m,
                    }
                )
                print(
                    f"  {anchor_name:9s} {mode:9s} (k={rank}) g={gamma:.2f} | "
                    f"ID AUC={id_m['auroc']:.3f} LM={id_m['lm_auroc']:.3f} ECE={id_m['ece']:.3f} r={id_m['r_pred_loglen']:+.3f} | "
                    f"OOD AUC={ood_m['auroc']:.3f} LM={ood_m['lm_auroc']:.3f} ECE={ood_m['ece']:.3f} r={ood_m['r_pred_loglen']:+.3f}"
                )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Run lightweight CPU ablations on cached data.")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    p.add_argument("--out-json", type=Path, default=REPO_ROOT / "data" / "ablation_results.json")
    p.add_argument("--gammas", type=str, default="0.0,0.25,0.5,0.75,0.9,1.0")
    p.add_argument("--c-val", type=float, default=0.001)
    p.add_argument("--n-id-splits", type=int, default=20)
    p.add_argument("--max-len-diff", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    gammas = [float(x) for x in args.gammas.split(",") if x.strip()]
    gsm_recs = load_jsonl(args.data_dir / "gsm8k_trajs.jsonl")
    math_recs = load_jsonl(args.data_dir / "math500_trajs.jsonl")
    probe_res = json.loads((args.data_dir / "probe_results.json").read_text(encoding="utf-8"))
    conf_res = json.loads((args.data_dir / "conformal_results.json").read_text(encoding="utf-8"))
    preds_npz = np.load(args.data_dir / "probe_preds.npz", allow_pickle=False)
    preds = {k: preds_npz[k] for k in preds_npz.files}

    gsm_tab = _extract_tabular(gsm_recs)
    math_tab = _extract_tabular(math_recs)
    gsm_h = _align_npz(gsm_recs, load_hidden_states_npz(args.data_dir / "gsm8k_hidden.npz"))
    math_h = _align_npz(math_recs, load_hidden_states_npz(args.data_dir / "math500_hidden.npz"))

    train_set = set(str(x) for x in preds["train_ids"])
    test_id_set = set(str(x) for x in preds["test_id_ids"])
    train_mask = np.array([q in train_set for q in gsm_tab["qids"]], dtype=bool)
    test_id_mask = np.array([q in test_id_set for q in gsm_tab["qids"]], dtype=bool)

    soft_res = run_soft_deconfounding(
        gsm_h=gsm_h["traj_states"],
        math_h=math_h["traj_states"],
        gsm_tab=gsm_tab,
        math_tab=math_tab,
        train_mask=train_mask,
        test_id_mask=test_id_mask,
        layer_pos=int(probe_res["config"]["best_layer_pos"]),
        layer_idx=int(probe_res["config"]["best_layer_idx"]),
        gammas=gammas,
        max_len_diff=args.max_len_diff,
        c_val=args.c_val,
    )

    multiseed_res = run_multiseed_id_crc(
        gsm_recs=gsm_recs,
        preds=preds,
        alphas=list(conf_res["alphas"]),
        n_splits=args.n_id_splits,
        seed=args.seed,
    )

    level_res = run_math500_level_breakdown(
        math_recs=math_recs,
        preds=preds,
        conf_res=conf_res,
        max_len_diff=args.max_len_diff,
    )

    partial_crc_res = run_partial_damping_crc(
        gsm_recs=gsm_recs,
        math_recs=math_recs,
        gsm_h=gsm_h["traj_states"],
        math_h=math_h["traj_states"],
        gsm_tab=gsm_tab,
        preds=preds,
        layer_pos=int(probe_res["config"]["best_layer_pos"]),
        c_val=args.c_val,
        seed=args.seed,
    )

    quad_res = run_quadratic_subspace_ablation(
        gsm_h=gsm_h["traj_states"],
        math_h=math_h["traj_states"],
        gsm_tab=gsm_tab,
        math_tab=math_tab,
        train_mask=train_mask,
        test_id_mask=test_id_mask,
        layer_pos=int(probe_res["config"]["best_layer_pos"]),
        max_len_diff=args.max_len_diff,
        c_val=args.c_val,
    )

    output = {
        "soft_deconfounding": soft_res,
        "multiseed_id_crc": multiseed_res,
        "math500_levels": level_res,
        "partial_damping_crc": partial_crc_res,
        "quadratic_subspace": quad_res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved ablation results -> {args.out_json}")


if __name__ == "__main__":
    main()
