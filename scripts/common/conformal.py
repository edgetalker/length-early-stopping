"""Step-level prefix aggregation, fused scorers, and Conformal Risk Control (CRC)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .math_grader import canonicalize_answer_key


def build_prefix_arrays(
    records: list[dict],
    probe_probs: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Compute step-level prefix voting and probe summary arrays for all questions.

    Parameters
    ----------
    records:
        Question records from JSONL, each containing `trajectories` of length N_max.
    probe_probs:
        Optional array of shape `(Q, N_max)` with predicted P(correct) per trajectory.

    Returns dict of arrays shaped `(Q, N_max)` (plus `full_correct` of shape `(Q,)`).
    """
    q = len(records)
    n_max = len(records[0]["trajectories"])
    if probe_probs is not None:
        assert probe_probs.shape == (q, n_max), f"Expected {(q, n_max)}, got {probe_probs.shape}"

    token_lens = np.zeros((q, n_max), dtype=np.float64)
    traj_correct = np.zeros((q, n_max), dtype=bool)
    leader_correct = np.zeros((q, n_max), dtype=bool)
    leader_vote_frac = np.zeros((q, n_max), dtype=np.float64)
    answer_entropy = np.zeros((q, n_max), dtype=np.float64)
    mean_probe_leader = np.zeros((q, n_max), dtype=np.float64)
    max_probe_leader = np.zeros((q, n_max), dtype=np.float64)
    mean_probe_all = np.zeros((q, n_max), dtype=np.float64)

    for i, rec in enumerate(records):
        trajs = rec["trajectories"]
        counts: Counter[str] = Counter()
        key_correct: dict[str, bool] = {}
        key_probs: dict[str, list[float]] = {}
        all_probs: list[float] = []

        for t, tr in enumerate(trajs):
            token_lens[i, t] = float(tr["token_len"])
            is_corr = bool(tr["is_correct"])
            traj_correct[i, t] = is_corr

            key = tr.get("canonical_key") or canonicalize_answer_key(tr.get("extracted_answer"))
            counts[key] += 1
            # Prefer True if equivalent answers appear in the same vote bucket.
            key_correct[key] = key_correct.get(key, False) or is_corr

            p = float(probe_probs[i, t]) if probe_probs is not None else 0.5
            key_probs.setdefault(key, []).append(p)
            all_probs.append(p)

            # Tie-break deterministically by highest mean probe prob (or first seen).
            best_cnt = max(counts.values())
            tied = [k for k, v in counts.items() if v == best_cnt]
            if len(tied) == 1:
                leader_key = tied[0]
            else:
                leader_key = max(tied, key=lambda k: float(np.mean(key_probs[k])))

            total = t + 1
            leader_correct[i, t] = key_correct[leader_key]
            leader_vote_frac[i, t] = best_cnt / total

            probs_dist = [v / total for v in counts.values()]
            ent = -sum(pv * math.log(pv) for pv in probs_dist if pv > 0.0)
            answer_entropy[i, t] = ent

            l_probs = key_probs[leader_key]
            mean_probe_leader[i, t] = float(np.mean(l_probs))
            max_probe_leader[i, t] = float(np.max(l_probs))
            mean_probe_all[i, t] = float(np.mean(all_probs))

    return {
        "token_lens": token_lens,
        "traj_correct": traj_correct,
        "leader_correct": leader_correct,
        "full_correct": leader_correct[:, -1].copy(),
        "leader_vote_frac": leader_vote_frac,
        "answer_entropy": answer_entropy,
        "mean_probe_leader": mean_probe_leader,
        "max_probe_leader": max_probe_leader,
        "mean_probe_all": mean_probe_all,
    }


def agreement_scores(prefix_stats: dict[str, np.ndarray]) -> np.ndarray:
    """ESC / Adaptive-Consistency style agreement score.

    Returns -1.0 at t=1 so pure agreement voting can never halt after a single sample.
    For t >= 2, uses `leader_vote_frac * (1 - exp(-t / 2))` in (0, 1).
    """
    frac = prefix_stats["leader_vote_frac"]
    _, n_max = frac.shape
    t_steps = np.arange(1, n_max + 1, dtype=np.float64)[None, :]
    scores = frac * (1.0 - np.exp(-t_steps / 2.0))
    scores[:, 0] = -1.0
    return scores


def probe_only_scores(prefix_stats: dict[str, np.ndarray]) -> np.ndarray:
    """Stop score equal to the mean probe confidence of the leading answer at step t."""
    return prefix_stats["mean_probe_leader"].copy()


def _extract_fused_features(prefix_stats: dict[str, np.ndarray]) -> np.ndarray:
    q, n_max = prefix_stats["leader_vote_frac"].shape
    log_t = np.broadcast_to(
        np.log(np.arange(1, n_max + 1, dtype=np.float64))[None, :], (q, n_max)
    )
    feats = np.stack(
        [
            prefix_stats["mean_probe_leader"],
            prefix_stats["max_probe_leader"],
            prefix_stats["leader_vote_frac"],
            prefix_stats["answer_entropy"],
            log_t,
        ],
        axis=-1,
    )
    return feats  # (Q, N_max, 5)


class FusedStepScorer:
    """Calibrated logistic scorer fusing deconfounded probe confidence and agreement."""

    def __init__(self, c_reg: float = 0.5) -> None:
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs")

    def fit(self, prefix_stats: dict[str, np.ndarray]) -> "FusedStepScorer":
        X = _extract_fused_features(prefix_stats).reshape(-1, 5)
        y = prefix_stats["leader_correct"].reshape(-1).astype(np.int64)
        X_std = self.scaler.fit_transform(X)
        self.clf.fit(X_std, y)
        return self

    def predict(self, prefix_stats: dict[str, np.ndarray]) -> np.ndarray:
        feats = _extract_fused_features(prefix_stats)
        q, n_max, d = feats.shape
        X_std = self.scaler.transform(feats.reshape(-1, d))
        return self.clf.predict_proba(X_std)[:, 1].reshape(q, n_max)


def stopping_indices(scores: np.ndarray, lam: float) -> np.ndarray:
    """Return 0-based stopping step index per question for threshold `lam`."""
    q, n_max = scores.shape
    hit = scores >= lam
    has_hit = hit.any(axis=1)
    first_hit = np.argmax(hit, axis=1)
    return np.where(has_hit, first_hit, n_max - 1)


def compute_loss_matrix(
    scores: np.ndarray,
    leader_correct: np.ndarray,
    full_correct: np.ndarray,
    lambda_grid: np.ndarray,
) -> np.ndarray:
    """Return binary excess-error loss matrix L of shape `(Q, len(lambda_grid))`."""
    q = scores.shape[0]
    m = len(lambda_grid)
    losses = np.zeros((q, m), dtype=np.float64)
    q_idx = np.arange(q)
    for k, lam in enumerate(lambda_grid):
        stop_t = stopping_indices(scores, float(lam))
        stopped_corr = leader_correct[q_idx, stop_t]
        losses[:, k] = (full_correct & (~stopped_corr)).astype(np.float64)
    return losses


def monotone_upper_envelope(loss_matrix: np.ndarray) -> np.ndarray:
    """Compute non-increasing upper envelope across increasing lambda columns."""
    # Reverse columns, take cumulative max, reverse back.
    return np.maximum.accumulate(loss_matrix[:, ::-1], axis=1)[:, ::-1]


def default_lambda_grid(n_points: int = 201) -> np.ndarray:
    """Grid spanning [0.0, 1.0] plus conservative sentinel 1.001 (always full budget)."""
    return np.concatenate([np.linspace(0.0, 1.0, n_points), np.array([1.001])])


def calibrate_crc_threshold(
    scores_cal: np.ndarray,
    leader_correct_cal: np.ndarray,
    full_correct_cal: np.ndarray,
    alpha: float,
    lambda_grid: Optional[np.ndarray] = None,
) -> float:
    """Select the smallest lambda satisfying the finite-sample CRC bound.

    Uses monotone upper envelope of the excess-error loss:
        (n / (n + 1)) * R_hat(lambda) + 1 / (n + 1) <= alpha
    Falls back to the sentinel threshold (always full budget) if infeasible.
    """
    if lambda_grid is None:
        lambda_grid = default_lambda_grid()
    n = scores_cal.shape[0]
    if n == 0:
        return float(lambda_grid[-1])

    loss_mat = compute_loss_matrix(scores_cal, leader_correct_cal, full_correct_cal, lambda_grid)
    loss_mono = monotone_upper_envelope(loss_mat)
    r_hat = loss_mono.mean(axis=0)
    adj_risk = (n / (n + 1.0)) * r_hat + (1.0 / (n + 1.0))

    feasible = np.where(adj_risk <= alpha)[0]
    if len(feasible) == 0:
        return float(lambda_grid[-1])
    return float(lambda_grid[int(feasible[0])])


def evaluate_stopping_policy(
    scores: np.ndarray,
    leader_correct: np.ndarray,
    full_correct: np.ndarray,
    token_lens: np.ndarray,
    lam: float,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, object]:
    """Evaluate accuracy, excess error (with 95% bootstrap CI), and token savings."""
    q = scores.shape[0]
    q_idx = np.arange(q)
    stop_t = stopping_indices(scores, lam)

    stopped_corr = leader_correct[q_idx, stop_t].astype(np.float64)
    excess = (full_correct & (~leader_correct[q_idx, stop_t])).astype(np.float64)
    cum_tokens = np.cumsum(token_lens, axis=1)
    used_tokens = cum_tokens[q_idx, stop_t]
    full_tokens = cum_tokens[:, -1]

    avg_tokens = float(used_tokens.mean())
    full_avg_tokens = float(full_tokens.mean())
    savings_pct = 100.0 * (1.0 - avg_tokens / max(full_avg_tokens, 1e-12))

    # Bootstrap 95% CI on excess error across questions.
    rng = np.random.default_rng(seed)
    if q > 1 and n_bootstrap > 0:
        boot_means = np.empty(n_bootstrap, dtype=np.float64)
        for b in range(n_bootstrap):
            sample_idx = rng.integers(0, q, size=q)
            boot_means[b] = excess[sample_idx].mean()
        ci_lo = float(np.quantile(boot_means, 0.025))
        ci_hi = float(np.quantile(boot_means, 0.975))
    else:
        val = float(excess.mean()) if q > 0 else 0.0
        ci_lo, ci_hi = val, val

    return {
        "lambda": float(lam),
        "accuracy": float(stopped_corr.mean()),
        "full_accuracy": float(full_correct.astype(np.float64).mean()),
        "excess_error": float(excess.mean()),
        "excess_error_ci95": [ci_lo, ci_hi],
        "avg_samples": float((stop_t + 1).mean()),
        "avg_tokens": avg_tokens,
        "full_avg_tokens": full_avg_tokens,
        "token_savings_pct": savings_pct,
    }
