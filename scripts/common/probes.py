"""Linear probing, length deconfounding, calibration, and matched evaluation."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) with equal-width probability bins."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    labels = np.asarray(labels, dtype=np.float64)
    n = len(labels)
    if n == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(probs[mask].mean() - labels[mask].mean())
    return float(ece)


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if len(labels) == 0:
        return float("nan")
    return float(np.mean((probs - labels) ** 2))


def safe_auroc(labels: np.ndarray, probs: np.ndarray) -> float:
    labels = np.asarray(labels)
    if len(labels) < 2 or len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, probs))


def reliability_diagram_stats(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> dict[str, list[float]]:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    labels = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs: list[float] = []
    bin_accs: list[float] = []
    bin_counts: list[int] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            bin_confs.append(float(probs[mask].mean()))
            bin_accs.append(float(labels[mask].mean()))
            bin_counts.append(int(mask.sum()))
    return {"conf": bin_confs, "acc": bin_accs, "count": bin_counts}


class TemperatureScaler:
    """Single-parameter temperature scaling minimizing binary cross-entropy (NLL)."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "TemperatureScaler":
        probs_clip = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        logits = logit(probs_clip)
        y = np.asarray(labels, dtype=np.float64)

        def nll(log_t: float) -> float:
            t = np.exp(log_t)
            scaled = logits / t
            # Numerically stable BCE with logits.
            loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
            return float(np.mean(loss))

        res = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
        self.temperature = float(np.exp(res.x))
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        probs_clip = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return expit(logit(probs_clip) / self.temperature)


def fit_length_subspace(
    H_train_std: np.ndarray, Z_conf_train: np.ndarray, sv_tol: float = 1e-10
) -> np.ndarray:
    """Fit orthonormal basis U spanning the hidden-state directions correlated with Z_conf.

    Computes cross-covariance C = H_c^T Z_c / m on centered training arrays and
    extracts an orthonormal basis U of shape (D, r) with r <= k via SVD.
    Projecting centered/standardized H via `H - (H @ U) @ U.T` ensures
    Cov(H_perp, Z_conf) == 0 on `Train_probe` without needing Z_conf at test time.
    """
    H = np.asarray(H_train_std, dtype=np.float64)
    Z = np.asarray(Z_conf_train, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    if H.shape[0] != Z.shape[0]:
        raise ValueError(f"Row mismatch: H={H.shape[0]} vs Z={Z.shape[0]}")

    H_c = H - H.mean(axis=0, keepdims=True)
    Z_c = Z - Z.mean(axis=0, keepdims=True)
    C = (H_c.T @ Z_c) / max(1, H_c.shape[0])  # (D, k)

    u_mat, s_vals, _ = np.linalg.svd(C, full_matrices=False)
    keep = s_vals > sv_tol
    if not np.any(keep):
        return np.zeros((H.shape[1], 0), dtype=np.float64)
    return u_mat[:, keep]


def project_orthogonal(H_std: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Project rows of H_std onto the orthogonal complement of column space U."""
    if U.shape[1] == 0:
        return np.asarray(H_std, dtype=np.float64)
    H = np.asarray(H_std, dtype=np.float64)
    return H - (H @ U) @ U.T


def sample_random_subspace(dim: int, k: int, seed: int = 0) -> np.ndarray:
    """Sample a Haar-random orthonormal (dim, k) matrix for random subspace controls."""
    if k <= 0:
        return np.zeros((dim, 0), dtype=np.float64)
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dim, k))
    q_mat, _ = np.linalg.qr(mat, mode="reduced")
    return q_mat[:, :k]


def compute_length_reweights(
    token_lens: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 8,
    clip_range: tuple[float, float] = (0.1, 10.0),
) -> np.ndarray:
    """Compute length-stratified balancing weights so each bin has equal class mass."""
    lens = np.asarray(token_lens, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(lens, quantiles))
    if len(edges) < 2:
        return np.ones(len(y), dtype=np.float64)

    bin_ids = np.clip(np.digitize(lens, edges[1:-1], right=False), 0, len(edges) - 2)
    weights = np.ones(len(y), dtype=np.float64)

    for b in np.unique(bin_ids):
        b_mask = bin_ids == b
        pos_mask = b_mask & (y == 1)
        neg_mask = b_mask & (y == 0)
        n_pos = int(pos_mask.sum())
        n_neg = int(neg_mask.sum())
        n_bin = n_pos + n_neg
        if n_pos > 0 and n_neg > 0:
            weights[pos_mask] = 0.5 * n_bin / n_pos
            weights[neg_mask] = 0.5 * n_bin / n_neg

    weights = np.clip(weights, clip_range[0], clip_range[1])
    weights = weights / np.mean(weights)
    return weights


def fit_grouped_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    c_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    projection_subspace: Optional[np.ndarray] = None,
) -> tuple[StandardScaler, LogisticRegression, float]:
    """Fit StandardScaler + L2 LogisticRegression with GroupKFold C selection."""
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    groups = np.asarray(groups)

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_train)
    if projection_subspace is not None:
        X_std = project_orthogonal(X_std, projection_subspace)

    n_groups = len(np.unique(groups))
    n_splits = min(5, n_groups)
    best_c = c_grid[len(c_grid) // 2]
    best_score = -1.0

    if n_splits >= 2 and len(np.unique(y_train)) >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        for c_val in c_grid:
            fold_scores: list[float] = []
            for tr_idx, va_idx in gkf.split(X_std, y_train, groups):
                if len(np.unique(y_train[tr_idx])) < 2 or len(np.unique(y_train[va_idx])) < 2:
                    continue
                clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")
                fit_kwargs = {}
                if sample_weight is not None:
                    fit_kwargs["sample_weight"] = sample_weight[tr_idx]
                clf.fit(X_std[tr_idx], y_train[tr_idx], **fit_kwargs)
                preds = clf.predict_proba(X_std[va_idx])[:, 1]
                fold_scores.append(roc_auc_score(y_train[va_idx], preds))
            if fold_scores:
                mean_auc = float(np.mean(fold_scores))
                if mean_auc > best_score:
                    best_score = mean_auc
                    best_c = c_val

    final_clf = LogisticRegression(C=best_c, max_iter=1000, solver="lbfgs")
    if sample_weight is not None:
        final_clf.fit(X_std, y_train, sample_weight=sample_weight)
    else:
        final_clf.fit(X_std, y_train)

    return scaler, final_clf, float(best_c)


def predict_linear_probe(
    scaler: StandardScaler,
    clf: LogisticRegression,
    X: np.ndarray,
    projection_subspace: Optional[np.ndarray] = None,
) -> np.ndarray:
    X_std = scaler.transform(np.asarray(X, dtype=np.float64))
    if projection_subspace is not None:
        X_std = project_orthogonal(X_std, projection_subspace)
    return clf.predict_proba(X_std)[:, 1]


def length_matched_auroc(
    probs: np.ndarray,
    labels: np.ndarray,
    token_lens: np.ndarray,
    max_len_diff: int = 10,
) -> tuple[float, int]:
    """Compute AUROC on greedy length-matched (pos, neg) pairs within max_len_diff."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    lens = np.asarray(token_lens, dtype=np.float64)

    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return float("nan"), 0

    pos_order = pos_idx[np.argsort(lens[pos_idx])]
    neg_order = neg_idx[np.argsort(lens[neg_idx])]

    paired_probs: list[float] = []
    paired_labels: list[int] = []
    n_pairs = 0
    i = 0
    j = 0
    while i < len(pos_order) and j < len(neg_order):
        p_i = pos_order[i]
        n_j = neg_order[j]
        diff = lens[p_i] - lens[n_j]
        if abs(diff) <= max_len_diff:
            paired_probs.append(float(probs[p_i]))
            paired_labels.append(1)
            paired_probs.append(float(probs[n_j]))
            paired_labels.append(0)
            n_pairs += 1
            i += 1
            j += 1
        elif diff < 0:
            i += 1
        else:
            j += 1

    if n_pairs < 5:
        return float("nan"), n_pairs
    return float(roc_auc_score(paired_labels, paired_probs)), n_pairs
