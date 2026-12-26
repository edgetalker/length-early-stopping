#!/usr/bin/env python3
"""Stage 5 (Local CPU): Train hidden-state probes, deconfounding controls, and calibration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.common.probes import (  # noqa: E402
    TemperatureScaler,
    compute_brier,
    compute_ece,
    compute_length_reweights,
    fit_grouped_linear_probe,
    fit_length_subspace,
    length_matched_auroc,
    predict_linear_probe,
    project_orthogonal,
    reliability_diagram_stats,
    safe_auroc,
    sample_random_subspace,
)
from scripts.common.schema import (  # noqa: E402
    TRAJ_ANCHOR_NAMES,
    load_hidden_states_npz,
    load_jsonl,
    split_question_ids,
)


def _extract_tabular(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    q = len(records)
    n = len(records[0]["trajectories"])
    labels = np.zeros((q, n), dtype=np.int64)
    lens = np.zeros((q, n), dtype=np.float64)
    mean_nll = np.zeros((q, n), dtype=np.float64)
    max_nll = np.zeros((q, n), dtype=np.float64)
    mean_ent = np.zeros((q, n), dtype=np.float64)
    max_ent = np.zeros((q, n), dtype=np.float64)
    qids: list[str] = []

    for i, rec in enumerate(records):
        qids.append(rec["question_id"])
        for j, tr in enumerate(rec["trajectories"]):
            labels[i, j] = int(bool(tr["is_correct"]))
            lens[i, j] = float(tr["token_len"])
            mean_nll[i, j] = float(tr.get("mean_nll", 0.0))
            max_nll[i, j] = float(tr.get("max_nll", 0.0))
            mean_ent[i, j] = float(tr.get("mean_entropy", 0.0))
            max_ent[i, j] = float(tr.get("max_entropy", 0.0))

    # Fill rare NaNs with column medians safely.
    for arr in (mean_nll, max_nll, mean_ent, max_ent):
        finite = np.isfinite(arr)
        if not finite.all():
            med = float(np.median(arr[finite])) if finite.any() else 0.0
            arr[~finite] = med

    return {
        "qids": np.asarray(qids, dtype=str),
        "labels": labels,
        "lens": lens,
        "log_len": np.log1p(lens),
        "surface": np.stack([np.log1p(lens), mean_nll, max_nll, mean_ent, max_ent], axis=-1),
    }


def _align_npz_to_records(records: list[dict[str, Any]], npz: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    qid_to_idx = {str(qid): i for i, qid in enumerate(npz["question_ids"])}
    order = [qid_to_idx[r["question_id"]] for r in records]
    return {
        "layer_indices": npz["layer_indices"],
        "prompt_states": npz["prompt_states"][order].astype(np.float64),
        "traj_states": npz["traj_states"][order].astype(np.float64),
        "has_pre_box": npz["has_pre_box"][order].astype(bool),
    }


def _build_confounder_matrix(log_len: np.ndarray, mode: str) -> np.ndarray:
    flat = log_len.reshape(-1, 1)
    if mode == "quadratic":
        return np.hstack([flat, flat ** 2])
    return flat


def _oof_probs(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    c_val: float,
    sample_weight: np.ndarray | None = None,
    projection_subspace: np.ndarray | None = None,
) -> np.ndarray:
    """Compute GroupKFold out-of-fold probabilities on Train_probe for temperature scaling."""
    n_groups = len(np.unique(groups))
    n_splits = min(5, n_groups)
    oof = np.full(len(y_train), float(np.mean(y_train)), dtype=np.float64)
    if n_splits < 2 or len(np.unique(y_train)) < 2:
        return oof
    gkf = GroupKFold(n_splits=n_splits)
    for tr_idx, va_idx in gkf.split(X_train, y_train, groups):
        if len(np.unique(y_train[tr_idx])) < 2:
            continue
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_train[tr_idx])
        X_va = sc.transform(X_train[va_idx])
        if projection_subspace is not None:
            X_tr = project_orthogonal(X_tr, projection_subspace)
            X_va = project_orthogonal(X_va, projection_subspace)
        clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")
        if sample_weight is not None:
            clf.fit(X_tr, y_train[tr_idx], sample_weight=sample_weight[tr_idx])
        else:
            clf.fit(X_tr, y_train[tr_idx])
        oof[va_idx] = clf.predict_proba(X_va)[:, 1]
    return oof


def _eval_split(
    probs: np.ndarray,
    labels: np.ndarray,
    lens: np.ndarray,
    max_len_diff: int,
    include_diagram: bool = False,
) -> dict[str, Any]:
    lm_auc, lm_pairs = length_matched_auroc(probs, labels, lens, max_len_diff=max_len_diff)
    out: dict[str, Any] = {
        "auroc": safe_auroc(labels, probs),
        "lm_auroc": lm_auc,
        "lm_pairs": lm_pairs,
        "ece": compute_ece(probs, labels, n_bins=15),
        "brier": compute_brier(probs, labels),
        "pos_rate": float(np.mean(labels)),
    }
    if include_diagram:
        out["reliability"] = reliability_diagram_stats(probs, labels, n_bins=10)
    return out


def _fit_and_predict_method(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_gsm_all: np.ndarray,
    X_math_all: np.ndarray,
    sample_weight: np.ndarray | None = None,
    proj_U: np.ndarray | None = None,
    c_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
) -> tuple[np.ndarray, np.ndarray, float, float]:
    scaler, clf, best_c = fit_grouped_linear_probe(
        X_tr,
        y_tr,
        groups=groups_tr,
        sample_weight=sample_weight,
        c_grid=c_grid,
        projection_subspace=proj_U,
    )
    oof = _oof_probs(
        X_tr,
        y_tr,
        groups=groups_tr,
        c_val=best_c,
        sample_weight=sample_weight,
        projection_subspace=proj_U,
    )
    t_scaler = TemperatureScaler().fit(oof, y_tr)
    p_gsm = t_scaler.transform(predict_linear_probe(scaler, clf, X_gsm_all, proj_U))
    p_math = t_scaler.transform(predict_linear_probe(scaler, clf, X_math_all, proj_U))
    return p_gsm, p_math, best_c, t_scaler.temperature


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train probes, deconfounding controls, and calibration.")
    p.add_argument("--gsm8k-jsonl", type=Path, default=REPO_ROOT / "data" / "gsm8k_trajs.jsonl")
    p.add_argument("--gsm8k-npz", type=Path, default=REPO_ROOT / "data" / "gsm8k_hidden.npz")
    p.add_argument("--math500-jsonl", type=Path, default=REPO_ROOT / "data" / "math500_trajs.jsonl")
    p.add_argument("--math500-npz", type=Path, default=REPO_ROOT / "data" / "math500_hidden.npz")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data")
    p.add_argument("--train-n", type=int, default=400)
    p.add_argument("--cal-n", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-random-seeds", type=int, default=5)
    p.add_argument("--confound-mode", choices=["linear", "quadratic"], default="linear")
    p.add_argument("--max-len-diff", type=int, default=10)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gsm_recs = load_jsonl(args.gsm8k_jsonl)
    math_recs = load_jsonl(args.math500_jsonl)
    gsm_tab = _extract_tabular(gsm_recs)
    math_tab = _extract_tabular(math_recs)
    gsm_h = _align_npz_to_records(gsm_recs, load_hidden_states_npz(args.gsm8k_npz))
    math_h = _align_npz_to_records(math_recs, load_hidden_states_npz(args.math500_npz))

    layer_indices = [int(x) for x in gsm_h["layer_indices"]]
    q_gsm, n_gsm = gsm_tab["labels"].shape
    q_math, n_math = math_tab["labels"].shape

    splits = split_question_ids(gsm_tab["qids"].tolist(), args.train_n, args.cal_n, seed=args.seed)
    train_set = set(splits["train_probe"])
    test_id_set = set(splits["test_id"])

    tr_q_mask = np.array([q in train_set for q in gsm_tab["qids"]], dtype=bool)
    te_q_mask = np.array([q in test_id_set for q in gsm_tab["qids"]], dtype=bool)

    groups_tr = np.repeat(np.where(tr_q_mask)[0], n_gsm)
    y_tr = gsm_tab["labels"][tr_q_mask].reshape(-1)
    lens_tr = gsm_tab["lens"][tr_q_mask].reshape(-1)
    Z_tr = _build_confounder_matrix(gsm_tab["log_len"][tr_q_mask], args.confound_mode)
    reweights_tr = compute_length_reweights(lens_tr, y_tr, n_bins=8)

    y_te_id = gsm_tab["labels"][te_q_mask].reshape(-1)
    lens_te_id = gsm_tab["lens"][te_q_mask].reshape(-1)
    y_ood = math_tab["labels"].reshape(-1)
    lens_ood = math_tab["lens"].reshape(-1)

    # Sweep all (layer, anchor) combinations with zero peeking at cal/test/OOD.
    sweep_rows: list[dict[str, Any]] = []
    best_key = (0, 0)
    best_cv_auc = -1.0

    print(f"Sweeping {len(layer_indices)} layers x {len(TRAJ_ANCHOR_NAMES)} anchors...")
    for l_pos, l_idx in enumerate(layer_indices):
        for a_idx, a_name in enumerate(TRAJ_ANCHOR_NAMES):
            X_tr = gsm_h["traj_states"][tr_q_mask, :, l_pos, a_idx, :].reshape(-1, gsm_h["traj_states"].shape[-1])
            X_gsm_all = gsm_h["traj_states"][:, :, l_pos, a_idx, :].reshape(-1, gsm_h["traj_states"].shape[-1])
            X_math_all = math_h["traj_states"][:, :, l_pos, a_idx, :].reshape(-1, math_h["traj_states"].shape[-1])

            # Raw probe CV score used strictly for unbiased layer/anchor selection.
            _, _, best_c = fit_grouped_linear_probe(X_tr, y_tr, groups_tr)
            oof_raw = _oof_probs(X_tr, y_tr, groups_tr, best_c)
            cv_auc = safe_auroc(y_tr, oof_raw)
            if np.isfinite(cv_auc) and cv_auc > best_cv_auc:
                best_cv_auc = cv_auc
                best_key = (l_pos, a_idx)

            # Also fit deconfounded projection + random control for layer-wise diagnostic Fig 1.
            sc_tmp = StandardScaler().fit(X_tr)
            U_len = fit_length_subspace(sc_tmp.transform(X_tr), Z_tr)

            p_gsm_raw, p_math_raw, _, _ = _fit_and_predict_method(
                X_tr, y_tr, groups_tr, X_gsm_all, X_math_all
            )
            p_gsm_proj, p_math_proj, _, _ = _fit_and_predict_method(
                X_tr, y_tr, groups_tr, X_gsm_all, X_math_all, proj_U=U_len
            )
            # Single quick random subspace for sweep curve; full multi-seed run on best anchor.
            U_rand = sample_random_subspace(X_tr.shape[1], U_len.shape[1], seed=args.seed)
            p_gsm_rand, p_math_rand, _, _ = _fit_and_predict_method(
                X_tr, y_tr, groups_tr, X_gsm_all, X_math_all, proj_U=U_rand
            )

            sweep_rows.append(
                {
                    "layer_pos": l_pos,
                    "layer_idx": l_idx,
                    "anchor": a_name,
                    "cv_auroc_raw": cv_auc,
                    "raw_id": _eval_split(p_gsm_raw.reshape(q_gsm, n_gsm)[te_q_mask].reshape(-1), y_te_id, lens_te_id, args.max_len_diff),
                    "raw_ood": _eval_split(p_math_raw, y_ood, lens_ood, args.max_len_diff),
                    "deconf_proj_id": _eval_split(p_gsm_proj.reshape(q_gsm, n_gsm)[te_q_mask].reshape(-1), y_te_id, lens_te_id, args.max_len_diff),
                    "deconf_proj_ood": _eval_split(p_math_proj, y_ood, lens_ood, args.max_len_diff),
                    "random_proj_id": _eval_split(p_gsm_rand.reshape(q_gsm, n_gsm)[te_q_mask].reshape(-1), y_te_id, lens_te_id, args.max_len_diff),
                    "random_proj_ood": _eval_split(p_math_rand, y_ood, lens_ood, args.max_len_diff),
                }
            )

    best_l_pos, best_a_idx = best_key
    best_l_idx = layer_indices[best_l_pos]
    best_a_name = TRAJ_ANCHOR_NAMES[best_a_idx]
    print(f"Selected (by Train GroupKFold CV AUROC={best_cv_auc:.4f}): layer={best_l_idx}, anchor={best_a_name}")

    # Full method suite on selected (layer, anchor) + prompt_end reference.
    X_tr_best = gsm_h["traj_states"][tr_q_mask, :, best_l_pos, best_a_idx, :].reshape(-1, gsm_h["traj_states"].shape[-1])
    X_gsm_best = gsm_h["traj_states"][:, :, best_l_pos, best_a_idx, :].reshape(-1, gsm_h["traj_states"].shape[-1])
    X_math_best = math_h["traj_states"][:, :, best_l_pos, best_a_idx, :].reshape(-1, math_h["traj_states"].shape[-1])

    sc_best = StandardScaler().fit(X_tr_best)
    U_len_best = fit_length_subspace(sc_best.transform(X_tr_best), Z_tr)

    preds_gsm: dict[str, np.ndarray] = {}
    preds_math: dict[str, np.ndarray] = {}
    method_metrics: dict[str, dict[str, Any]] = {}

    def record_method(name: str, p_gsm_flat: np.ndarray, p_math_flat: np.ndarray, extra: dict[str, Any] | None = None) -> None:
        pg = p_gsm_flat.reshape(q_gsm, n_gsm)
        pm = p_math_flat.reshape(q_math, n_math)
        preds_gsm[name] = pg
        preds_math[name] = pm
        entry = {
            "id": _eval_split(pg[te_q_mask].reshape(-1), y_te_id, lens_te_id, args.max_len_diff, include_diagram=True),
            "ood": _eval_split(pm.reshape(-1), y_ood, lens_ood, args.max_len_diff, include_diagram=True),
        }
        if extra:
            entry.update(extra)
        method_metrics[name] = entry
        print(
            f"  [{name:18s}] ID AUC={entry['id']['auroc']:.3f} (LM={entry['id']['lm_auroc']:.3f}, ECE={entry['id']['ece']:.3f}) | "
            f"OOD AUC={entry['ood']['auroc']:.3f} (LM={entry['ood']['lm_auroc']:.3f}, ECE={entry['ood']['ece']:.3f})"
        )

    # 1. Length-only baseline
    pg, pm, c, temp = _fit_and_predict_method(
        gsm_tab["log_len"][tr_q_mask].reshape(-1, 1),
        y_tr,
        groups_tr,
        gsm_tab["log_len"].reshape(-1, 1),
        math_tab["log_len"].reshape(-1, 1),
    )
    record_method("length_only", pg, pm, {"best_c": c, "temperature": temp})

    # 2. Surface-only baseline (length + NLL + entropy)
    pg, pm, c, temp = _fit_and_predict_method(
        gsm_tab["surface"][tr_q_mask].reshape(-1, gsm_tab["surface"].shape[-1]),
        y_tr,
        groups_tr,
        gsm_tab["surface"].reshape(-1, gsm_tab["surface"].shape[-1]),
        math_tab["surface"].reshape(-1, math_tab["surface"].shape[-1]),
    )
    record_method("surface_only", pg, pm, {"best_c": c, "temperature": temp})

    # 3. Raw hidden-state probe
    pg, pm, c, temp = _fit_and_predict_method(X_tr_best, y_tr, groups_tr, X_gsm_best, X_math_best)
    record_method("raw_probe", pg, pm, {"best_c": c, "temperature": temp})

    # 4. Deconfounded via covariance-orthogonal projection
    pg, pm, c, temp = _fit_and_predict_method(
        X_tr_best, y_tr, groups_tr, X_gsm_best, X_math_best, proj_U=U_len_best
    )
    record_method(
        "deconf_proj",
        pg,
        pm,
        {"best_c": c, "temperature": temp, "subspace_rank": int(U_len_best.shape[1])},
    )

    # 5. Deconfounded via length-stratified balancing weights
    pg, pm, c, temp = _fit_and_predict_method(
        X_tr_best, y_tr, groups_tr, X_gsm_best, X_math_best, sample_weight=reweights_tr
    )
    record_method("deconf_reweight", pg, pm, {"best_c": c, "temperature": temp})

    # 6. Combined projection + reweighting
    pg, pm, c, temp = _fit_and_predict_method(
        X_tr_best,
        y_tr,
        groups_tr,
        X_gsm_best,
        X_math_best,
        sample_weight=reweights_tr,
        proj_U=U_len_best,
    )
    record_method(
        "deconf_both",
        pg,
        pm,
        {"best_c": c, "temperature": temp, "subspace_rank": int(U_len_best.shape[1])},
    )

    # 7. Random subspace control (averaged over n_random_seeds)
    rand_pg_list: list[np.ndarray] = []
    rand_pm_list: list[np.ndarray] = []
    for s_off in range(args.n_random_seeds):
        U_rand = sample_random_subspace(X_tr_best.shape[1], U_len_best.shape[1], seed=args.seed + 100 + s_off)
        pg_r, pm_r, _, _ = _fit_and_predict_method(
            X_tr_best, y_tr, groups_tr, X_gsm_best, X_math_best, proj_U=U_rand
        )
        rand_pg_list.append(pg_r)
        rand_pm_list.append(pm_r)
    record_method(
        "random_proj_control",
        np.mean(rand_pg_list, axis=0),
        np.mean(rand_pm_list, axis=0),
        {"n_seeds": args.n_random_seeds, "subspace_rank": int(U_len_best.shape[1])},
    )

    # Prompt-end question difficulty probe reference (broadcast to all N trajectories).
    Xp_tr = gsm_h["prompt_states"][tr_q_mask, best_l_pos, :]
    Xp_gsm = gsm_h["prompt_states"][:, best_l_pos, :]
    Xp_math = math_h["prompt_states"][:, best_l_pos, :]
    yp_tr = (gsm_tab["labels"][tr_q_mask].mean(axis=1) >= 0.5).astype(np.int64)
    gp_tr = np.arange(len(yp_tr))
    pg_p, pm_p, _, _ = _fit_and_predict_method(Xp_tr, yp_tr, gp_tr, Xp_gsm, Xp_math)
    prompt_ref = {
        "id_auroc": safe_auroc((gsm_tab["labels"][te_q_mask].mean(axis=1) >= 0.5).astype(np.int64), pg_p[te_q_mask]),
        "ood_auroc": safe_auroc((math_tab["labels"].mean(axis=1) >= 0.5).astype(np.int64), pm_p),
    }

    # Save predictions NPZ
    save_dict: dict[str, np.ndarray] = {
        "gsm_qids": gsm_tab["qids"],
        "math_qids": math_tab["qids"],
        "train_ids": np.asarray(splits["train_probe"], dtype=str),
        "cal_ids": np.asarray(splits["cal_conformal"], dtype=str),
        "test_id_ids": np.asarray(splits["test_id"], dtype=str),
    }
    for m_name in preds_gsm:
        save_dict[f"gsm_{m_name}"] = preds_gsm[m_name].astype(np.float32)
        save_dict[f"math_{m_name}"] = preds_math[m_name].astype(np.float32)

    preds_path = args.out_dir / "probe_preds.npz"
    np.savez_compressed(preds_path, **save_dict)

    results = {
        "config": {
            "train_n": args.train_n,
            "cal_n": args.cal_n,
            "test_id_n": len(splits["test_id"]),
            "math500_n": q_math,
            "seed": args.seed,
            "confound_mode": args.confound_mode,
            "max_len_diff": args.max_len_diff,
            "best_layer_pos": best_l_pos,
            "best_layer_idx": best_l_idx,
            "best_anchor": best_a_name,
            "best_cv_auroc": best_cv_auc,
            "layer_indices": layer_indices,
        },
        "methods": method_metrics,
        "sweep": sweep_rows,
        "prompt_end_reference": prompt_ref,
    }
    results_path = args.out_dir / "probe_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved probe results -> {results_path}")
    print(f"Saved probe predictions -> {preds_path}")


if __name__ == "__main__":
    main()
