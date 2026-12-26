"""100% offline unit tests and end-to-end synthetic smoke tests.

No model weights, datasets, network calls, or GPU execution are used.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.common.conformal import (  # noqa: E402
    build_prefix_arrays,
    calibrate_crc_threshold,
    default_lambda_grid,
    monotone_upper_envelope,
)
from scripts.common.math_grader import (  # noqa: E402
    canonicalize_answer_key,
    extract_gsm8k_gold,
    extract_last_boxed,
    is_math_equivalent,
)
from scripts.common.probes import (  # noqa: E402
    compute_brier,
    compute_ece,
    compute_length_reweights,
    fit_length_subspace,
    length_matched_auroc,
    project_orthogonal,
    sample_random_subspace,
)
from scripts.common.schema import (  # noqa: E402
    load_hidden_states_npz,
    locate_anchor_token_indices,
    save_hidden_states_npz,
    save_jsonl,
    split_question_ids,
)


# ---------------------------------------------------------------------------
# Unit tests: math_grader
# ---------------------------------------------------------------------------
def test_extract_last_boxed_nested_and_fallbacks():
    ans, has_b = extract_last_boxed(r"Step 1: \boxed{99}. Final: \boxed{\frac{1}{2}}.")
    assert has_b is True
    assert ans == r"\frac{1}{2}"

    ans2, has_b2 = extract_last_boxed(r"Thus the root is \boxed{\sqrt{2} + 1}")
    assert has_b2 is True
    assert ans2 == r"\sqrt{2} + 1"

    ans3, has_b3 = extract_last_boxed(r"Answer: \boxed{1,234}")
    assert has_b3 is True
    assert ans3 == "1,234"

    ans4, has_b4 = extract_last_boxed("Reasoning...\n#### 42")
    assert has_b4 is False
    assert ans4 == "42"

    ans5, has_b5 = extract_last_boxed("No answer at all")
    assert has_b5 is False
    assert ans5 is None


def test_math_equivalence_and_canonical_keys():
    assert extract_gsm8k_gold("Some steps.\n#### 1,234") == "1234"
    assert is_math_equivalent("0.5", r"\frac{1}{2}", use_math_verify=False) is True
    assert is_math_equivalent(r"\dfrac{2}{4}", "0.5", use_math_verify=False) is True
    assert is_math_equivalent("1,234", "1234", use_math_verify=False) is True
    assert is_math_equivalent(r"(-\infty, 3]", r"(-\infty, 3]", use_math_verify=False) is True
    assert is_math_equivalent(r"(-\infty, 3)", r"(-\infty, 3]", use_math_verify=False) is False
    assert is_math_equivalent("0.5", "0.75", use_math_verify=False) is False
    assert is_math_equivalent(None, "1", use_math_verify=False) is False
    assert is_math_equivalent("2x + 4", "2(x + 2)", use_math_verify=False) is True

    assert canonicalize_answer_key("0.5") == canonicalize_answer_key(r"\frac{1}{2}")
    assert canonicalize_answer_key("1,234") == canonicalize_answer_key("1234")
    assert canonicalize_answer_key(None) == "__EMPTY__"


# ---------------------------------------------------------------------------
# Unit tests: schema
# ---------------------------------------------------------------------------
def test_split_question_ids_disjoint():
    qids = [f"q_{i:03d}" for i in range(50)]
    splits = split_question_ids(qids, train_n=20, cal_n=15, seed=7)
    assert len(splits["train_probe"]) == 20
    assert len(splits["cal_conformal"]) == 15
    assert len(splits["test_id"]) == 15
    all_ids = set(splits["train_probe"]) | set(splits["cal_conformal"]) | set(splits["test_id"])
    assert all_ids == set(qids)

    with pytest.raises(ValueError):
        split_question_ids(qids, train_n=30, cal_n=25, seed=7)


def test_locate_anchor_token_indices():
    text = "Let x=1. So \\boxed{1}."
    # Simple per-character offsets (mimics tokenizer offset mapping)
    offsets = [(i, i + 1) for i in range(len(text))]
    idx = locate_anchor_token_indices(prompt_len=5, full_len=5 + len(text), response_text=text, response_offsets=offsets)
    box_pos = text.rfind("\\boxed{")
    assert idx["prompt_end"] == 4
    assert idx["has_pre_box"] is True
    assert idx["pre_box"] == 5 + box_pos - 1
    assert idx["answer_end"] == 5 + len(text) - 1

    no_box = locate_anchor_token_indices(prompt_len=5, full_len=15, response_text="No box here", response_offsets=[(i, i + 1) for i in range(10)])
    assert no_box["has_pre_box"] is False
    assert no_box["pre_box"] == no_box["answer_end"] == 14


def test_npz_roundtrip(tmp_path: Path):
    out = tmp_path / "hidden.npz"
    p_st = np.random.default_rng(0).standard_normal((3, 5, 16)).astype(np.float16)
    t_st = np.random.default_rng(1).standard_normal((3, 4, 5, 3, 16)).astype(np.float16)
    hb = np.ones((3, 4), dtype=bool)
    save_hidden_states_npz(out, ["q0", "q1", "q2"], [7, 15, 23, 27, 35], p_st, t_st, hb)
    loaded = load_hidden_states_npz(out)
    assert loaded["prompt_states"].dtype == np.float16
    assert loaded["traj_states"].shape == (3, 4, 5, 3, 16)
    assert loaded["has_pre_box"].shape == (3, 4)
    assert np.allclose(loaded["prompt_states"], p_st)


# ---------------------------------------------------------------------------
# Unit tests: probes
# ---------------------------------------------------------------------------
def test_fit_length_subspace_exact_orthogonality():
    rng = np.random.default_rng(42)
    m, d = 500, 32
    z = rng.standard_normal((m, 2))
    w_conf = rng.standard_normal((2, d))
    H = z @ w_conf + 0.5 * rng.standard_normal((m, d))
    H_c = H - H.mean(axis=0, keepdims=True)
    z_c = z - z.mean(axis=0, keepdims=True)

    U = fit_length_subspace(H_c, z_c)
    assert U.shape == (d, 2)
    # Check orthonormality
    assert np.allclose(U.T @ U, np.eye(2), atol=1e-10)

    H_perp = project_orthogonal(H_c, U)
    cross_cov = (H_perp.T @ z_c) / m
    assert np.allclose(cross_cov, 0.0, atol=1e-10)


def test_random_subspace_and_length_matched_auroc():
    U_r = sample_random_subspace(dim=24, k=3, seed=123)
    assert U_r.shape == (24, 3)
    assert np.allclose(U_r.T @ U_r, np.eye(3), atol=1e-10)

    lens = np.array([100, 102, 105, 108, 110, 111, 200, 201, 203, 205, 207, 209])
    labels = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    probs = np.array([0.9, 0.1, 0.85, 0.2, 0.8, 0.15, 0.75, 0.3, 0.9, 0.1, 0.8, 0.25])
    auc, n_pairs = length_matched_auroc(probs, labels, lens, max_len_diff=5)
    assert n_pairs == 6
    assert auc == pytest.approx(1.0)

    assert 0.0 <= compute_ece(probs, labels) <= 1.0
    assert 0.0 <= compute_brier(probs, labels) <= 1.0

    w = compute_length_reweights(lens, labels, n_bins=2)
    assert len(w) == len(labels)
    assert np.isclose(w.mean(), 1.0)


# ---------------------------------------------------------------------------
# Unit tests: conformal
# ---------------------------------------------------------------------------
def test_monotone_envelope_and_crc_guarantee():
    raw = np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]])
    env = monotone_upper_envelope(raw)
    assert np.allclose(env, np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]]))
    assert np.all(env[:, :-1] >= env[:, 1:])

    # Monte Carlo exchangeable guarantee check
    rng = np.random.default_rng(7)
    n_cal, n_test, n_max = 200, 300, 8
    alpha = 0.05
    lam_grid = default_lambda_grid(101)
    excess_rates = []

    for trial in range(20):
        tot = n_cal + n_test
        scores = np.clip(rng.beta(2, 2, size=(tot, n_max)), 0.0, 1.0)
        # Higher score correlates with higher chance of leading answer being correct.
        leader_corr = rng.random((tot, n_max)) < (0.3 + 0.65 * scores)
        full_corr = leader_corr[:, -1].copy()

        lam = calibrate_crc_threshold(
            scores[:n_cal], leader_corr[:n_cal], full_corr[:n_cal], alpha, lam_grid
        )
        from scripts.common.conformal import stopping_indices

        st = stopping_indices(scores[n_cal:], lam)
        exc = full_corr[n_cal:] & (~leader_corr[n_cal:, :][np.arange(n_test), st])
        excess_rates.append(float(exc.mean()))

    assert float(np.mean(excess_rates)) <= alpha + 0.01

    # Small-n fallback when alpha < 1 / (n + 1)
    tiny_lam = calibrate_crc_threshold(
        np.full((5, 4), 0.9),
        np.ones((5, 4), dtype=bool),
        np.ones(5, dtype=bool),
        alpha=0.05,
        lambda_grid=lam_grid,
    )
    assert tiny_lam == pytest.approx(float(lam_grid[-1]))


# ---------------------------------------------------------------------------
# End-to-end synthetic pipeline smoke test (02 -> 03 -> 05 -> 06 -> 07)
# ---------------------------------------------------------------------------
def _make_synthetic_dataset(
    out_dir: Path,
    rng: np.random.Generator,
    n_gsm: int = 120,
    n_math: int = 80,
    n_samples: int = 16,
    hidden_dim: int = 24,
) -> tuple[Path, Path, Path, Path]:
    layer_indices = [6, 13, 20, 24, 27]
    n_layers = len(layer_indices)

    u_true = rng.standard_normal(hidden_dim)
    u_true /= np.linalg.norm(u_true)
    # Orthogonal confounder direction driven by log-length
    u_len = rng.standard_normal(hidden_dim)
    u_len -= (u_len @ u_true) * u_true
    u_len /= np.linalg.norm(u_len)

    def build_split(prefix: str, n_q: int, is_ood: bool):
        records = []
        p_states = np.zeros((n_q, n_layers, hidden_dim), dtype=np.float16)
        t_states = np.zeros((n_q, n_samples, n_layers, 3, hidden_dim), dtype=np.float16)
        has_box = np.ones((n_q, n_samples), dtype=bool)
        qids = []

        for qi in range(n_q):
            qid = f"{prefix}_{qi:04d}"
            qids.append(qid)
            # Base question difficulty
            q_logit = rng.normal(0.5 if not is_ood else 0.0, 0.9)
            trajs = []
            for si in range(n_samples):
                # True correctness probability
                p_corr = 1.0 / (1.0 + np.exp(-q_logit + rng.normal(0.0, 0.6)))
                is_c = bool(rng.random() < p_corr)

                if not is_ood:
                    # Strong spurious negative correlation: correct is shorter, wrong is longer
                    tlen = int(np.clip(rng.normal(120 if is_c else 260, 25), 40, 450))
                else:
                    # OOD length shift: correct trajectories are LONG, wrong short guesses exist
                    tlen = int(np.clip(rng.normal(520 if is_c else 320, 60), 120, 900))

                log_l = np.log1p(tlen)
                log_l_std = (log_l - 5.2) / 0.45

                for li in range(n_layers):
                    layer_gain = 0.4 + 0.35 * (li / (n_layers - 1))
                    noise = 0.55 * rng.standard_normal(hidden_dim)
                    # Hidden state carries true correctness + strong length confounder
                    sig_true = (1.0 if is_c else -1.0) * layer_gain * 0.9 * u_true
                    sig_len = log_l_std * 2.2 * u_len
                    vec = sig_true + sig_len + noise
                    for ai in range(3):
                        t_states[qi, si, li, ai] = (vec + 0.1 * rng.standard_normal(hidden_dim)).astype(np.float16)
                    if si == 0:
                        p_states[qi, li] = (q_logit * 0.3 * u_true + 0.5 * rng.standard_normal(hidden_dim)).astype(np.float16)

                ans = "42" if is_c else str(rng.integers(1, 20))
                trajs.append(
                    {
                        "sample_idx": si,
                        "text": f"Synthetic reasoning steps ending in \\boxed{{{ans}}}.",
                        "token_len": tlen,
                        "finish_reason": "stop",
                        "mean_nll": float(max(0.05, rng.normal(0.35 if is_c else 0.75, 0.15))),
                        "max_nll": float(max(0.2, rng.normal(1.8 if is_c else 3.0, 0.5))),
                        "mean_entropy": float(max(0.02, rng.normal(0.25 if is_c else 0.55, 0.1))),
                        "max_entropy": float(max(0.1, rng.normal(1.2 if is_c else 2.0, 0.3))),
                        "extracted_answer": ans,
                        "canonical_key": f"RAT:{ans}",
                        "has_boxed": True,
                        "is_correct": is_c,
                    }
                )

            records.append(
                {
                    "question_id": qid,
                    "dataset": prefix,
                    "question": f"Synthetic problem {qid}?",
                    "gold_answer": "42",
                    "level": "gsm8k" if not is_ood else f"Level {(qi % 5) + 1}",
                    "prompt": f"Solve {qid}",
                    "trajectories": trajs,
                }
            )

        jsonl_path = out_dir / f"{prefix}_trajs.jsonl"
        npz_path = out_dir / f"{prefix}_hidden.npz"
        save_jsonl(records, jsonl_path)
        save_hidden_states_npz(npz_path, qids, layer_indices, p_states, t_states, has_box)
        return jsonl_path, npz_path

    gsm_j, gsm_n = build_split("gsm8k", n_gsm, is_ood=False)
    math_j, math_n = build_split("math500", n_math, is_ood=True)
    return gsm_j, gsm_n, math_j, math_n


def test_end_to_end_synthetic_pipeline(tmp_path: Path):
    data_dir = tmp_path / "data"
    fig_dir = tmp_path / "figures"
    data_dir.mkdir()
    fig_dir.mkdir()

    rng = np.random.default_rng(2026)
    gsm_j, gsm_n, math_j, math_n = _make_synthetic_dataset(data_dir, rng)
    py = sys.executable

    def run_cli(*args: str) -> subprocess.CompletedProcess:
        proc = subprocess.run([py, *args], cwd=REPO_ROOT, capture_output=True, text=True)
        assert proc.returncode == 0, f"Command failed: {args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        return proc

    # 02: Pilot check
    p02 = run_cli("scripts/02_check_pilot.py", "--gsm8k", str(gsm_j), "--math500", str(math_j))
    assert "Admission Checklist" in p02.stdout

    # 03: Spotcheck audit
    spot_md = data_dir / "grading_spotcheck.md"
    run_cli("scripts/03_spotcheck_grading.py", "--input", str(math_j), "--out", str(spot_md), "--n-per-class", "5")
    assert spot_md.exists() and spot_md.stat().st_size > 100

    # 05: Probe training + deconfounding
    run_cli(
        "scripts/05_train_probes_and_deconfound.py",
        "--gsm8k-jsonl", str(gsm_j),
        "--gsm8k-npz", str(gsm_n),
        "--math500-jsonl", str(math_j),
        "--math500-npz", str(math_n),
        "--out-dir", str(data_dir),
        "--train-n", "50",
        "--cal-n", "35",
        "--n-random-seeds", "3",
        "--max-len-diff", "25",
    )
    probe_res_path = data_dir / "probe_results.json"
    probe_preds_path = data_dir / "probe_preds.npz"
    assert probe_res_path.exists() and probe_preds_path.exists()

    probe_res = json.loads(probe_res_path.read_text(encoding="utf-8"))
    raw_ood_auc = probe_res["methods"]["raw_probe"]["ood"]["auroc"]
    dec_ood_auc = probe_res["methods"]["deconf_proj"]["ood"]["auroc"]
    # Core scientific sanity check: deconfounding restores OOD signal under flipped length correlation.
    assert dec_ood_auc > raw_ood_auc, f"Expected deconf_proj OOD AUC ({dec_ood_auc:.3f}) > raw_probe ({raw_ood_auc:.3f})"

    # 06: CRC evaluation & OOD shift test
    conf_json = data_dir / "conformal_results.json"
    run_cli(
        "scripts/06_conformal_eval_and_ood.py",
        "--gsm8k-jsonl", str(gsm_j),
        "--math500-jsonl", str(math_j),
        "--probe-preds", str(probe_preds_path),
        "--out-json", str(conf_json),
        "--recal-n", "20",
        "--recal-repeats", "3",
    )
    assert conf_json.exists()
    conf_res = json.loads(conf_json.read_text(encoding="utf-8"))
    assert "deconf_fused_crc" in conf_res["policies"]
    assert "recalibration_ood" in conf_res

    # 07: Generate 4 figures (PDF + PNG)
    run_cli(
        "scripts/07_make_figures.py",
        "--probe-results", str(probe_res_path),
        "--conformal-results", str(conf_json),
        "--out-dir", str(fig_dir),
    )
    for stem in (
        "fig1_confounding_diagnostic",
        "fig2_calibration",
        "fig3_pareto_frontier",
        "fig4_conformal_risk",
    ):
        for ext in ("pdf", "png"):
            fp = fig_dir / f"{stem}.{ext}"
            assert fp.exists() and fp.stat().st_size > 1000, f"Missing or empty figure: {fp}"
