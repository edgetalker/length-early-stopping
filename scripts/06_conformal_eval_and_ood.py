#!/usr/bin/env python3
"""Stage 6 (Local CPU): Conformal Risk Control (CRC) early stopping & OOD evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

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
    stopping_indices,
)
from scripts.common.schema import load_jsonl  # noqa: E402


def _subset_records(records: list[dict[str, Any]], ids: set[str]) -> tuple[list[dict[str, Any]], np.ndarray]:
    idxs = [i for i, r in enumerate(records) if r["question_id"] in ids]
    return [records[i] for i in idxs], np.asarray(idxs, dtype=np.int64)


def _find_failure_cases(
    records: list[dict[str, Any]],
    scores: np.ndarray,
    leader_correct: np.ndarray,
    full_correct: np.ndarray,
    lam: float,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Collect confident false-positive early-stop failure cases on OOD."""
    stop_t = stopping_indices(scores, lam)
    cases: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        st = int(stop_t[i])
        if bool(full_correct[i]) and not bool(leader_correct[i, st]):
            tr = rec["trajectories"][st]
            cases.append(
                {
                    "question_id": rec["question_id"],
                    "level": rec.get("level", "unknown"),
                    "stop_step": st + 1,
                    "stop_score": float(scores[i, st]),
                    "lambda": float(lam),
                    "token_len": int(tr["token_len"]),
                    "extracted_answer": tr.get("extracted_answer"),
                    "gold_answer": rec.get("gold_answer"),
                    "question_snippet": rec["question"][:200],
                    "response_tail": tr["text"][-220:],
                }
            )
    cases.sort(key=lambda c: c["stop_score"], reverse=True)
    return cases[:limit]


def _pareto_curve(
    scores: np.ndarray,
    leader_correct: np.ndarray,
    full_correct: np.ndarray,
    token_lens: np.ndarray,
    n_grid: int = 51,
) -> list[dict[str, float]]:
    lams = np.linspace(0.0, 1.001, n_grid)
    pts: list[dict[str, float]] = []
    for lam in lams:
        res = evaluate_stopping_policy(
            scores, leader_correct, full_correct, token_lens, float(lam), n_bootstrap=0
        )
        pts.append(
            {
                "lambda": float(lam),
                "accuracy": float(res["accuracy"]),
                "avg_tokens": float(res["avg_tokens"]),
                "avg_samples": float(res["avg_samples"]),
                "token_savings_pct": float(res["token_savings_pct"]),
                "excess_error": float(res["excess_error"]),
            }
        )
    return pts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate CRC early stopping on ID and OOD.")
    p.add_argument("--gsm8k-jsonl", type=Path, default=REPO_ROOT / "data" / "gsm8k_trajs.jsonl")
    p.add_argument("--math500-jsonl", type=Path, default=REPO_ROOT / "data" / "math500_trajs.jsonl")
    p.add_argument("--probe-preds", type=Path, default=REPO_ROOT / "data" / "probe_preds.npz")
    p.add_argument("--out-json", type=Path, default=REPO_ROOT / "data" / "conformal_results.json")
    p.add_argument("--alphas", type=str, default="0.01,0.02,0.05,0.10,0.15,0.20")
    p.add_argument("--recal-n", type=int, default=50)
    p.add_argument("--recal-repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    lam_grid = default_lambda_grid(201)

    gsm_all = load_jsonl(args.gsm8k_jsonl)
    math_all = load_jsonl(args.math500_jsonl)
    preds = np.load(args.probe_preds, allow_pickle=False)

    gsm_id_map = {str(q): i for i, q in enumerate(preds["gsm_qids"])}
    math_id_map = {str(q): i for i, q in enumerate(preds["math_qids"])}
    gsm_order = [gsm_id_map[r["question_id"]] for r in gsm_all]
    math_order = [math_id_map[r["question_id"]] for r in math_all]

    train_ids = set(str(x) for x in preds["train_ids"])
    cal_ids = set(str(x) for x in preds["cal_ids"])
    test_id_ids = set(str(x) for x in preds["test_id_ids"])

    gsm_tr, idx_tr = _subset_records(gsm_all, train_ids)
    gsm_cal, idx_cal = _subset_records(gsm_all, cal_ids)
    gsm_te, idx_te = _subset_records(gsm_all, test_id_ids)

    # Fixed-N Self-Consistency reference points.
    base_id = build_prefix_arrays(gsm_te)
    base_ood = build_prefix_arrays(math_all)
    n_max = base_id["token_lens"].shape[1]
    fixed_ns = [n for n in (1, 2, 4, 8, 16) if n <= n_max]
    if n_max not in fixed_ns:
        fixed_ns.append(n_max)

    fixed_n_results: dict[str, list[dict[str, float]]] = {"id": [], "ood": []}
    for n_val in fixed_ns:
        t_idx = n_val - 1
        for split_name, pref in (("id", base_id), ("ood", base_ood)):
            acc = float(pref["leader_correct"][:, t_idx].mean())
            avg_tok = float(pref["token_lens"][:, :n_val].sum(axis=1).mean())
            fixed_n_results[split_name].append(
                {"n": n_val, "accuracy": acc, "avg_tokens": avg_tok, "avg_samples": float(n_val)}
            )

    # Build step-level score matrices for each policy.
    policies: dict[str, dict[str, np.ndarray]] = {}
    pref_store: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    def register_probe_policy(name: str, npz_suffix: str, fused: bool = False) -> None:
        p_gsm = preds[f"gsm_{npz_suffix}"][gsm_order]
        p_math = preds[f"math_{npz_suffix}"][math_order]

        pref_tr = build_prefix_arrays(gsm_tr, p_gsm[idx_tr])
        pref_cal = build_prefix_arrays(gsm_cal, p_gsm[idx_cal])
        pref_te = build_prefix_arrays(gsm_te, p_gsm[idx_te])
        pref_ood = build_prefix_arrays(math_all, p_math)

        if fused:
            scorer = FusedStepScorer().fit(pref_tr)
            s_cal = scorer.predict(pref_cal)
            s_te = scorer.predict(pref_te)
            s_ood = scorer.predict(pref_ood)
        else:
            s_cal = probe_only_scores(pref_cal)
            s_te = probe_only_scores(pref_te)
            s_ood = probe_only_scores(pref_ood)

        policies[name] = {"cal": s_cal, "id": s_te, "ood": s_ood}
        pref_store[name] = {"cal": pref_cal, "id": pref_te, "ood": pref_ood}

    # Pure agreement baseline (ESC / Adaptive-Consistency style)
    pref_cal_base = build_prefix_arrays(gsm_cal)
    policies["esc_agreement"] = {
        "cal": agreement_scores(pref_cal_base),
        "id": agreement_scores(base_id),
        "ood": agreement_scores(base_ood),
    }
    pref_store["esc_agreement"] = {"cal": pref_cal_base, "id": base_id, "ood": base_ood}

    register_probe_policy("surface_crc", "surface_only", fused=False)
    register_probe_policy("raw_probe_crc", "raw_probe", fused=False)
    register_probe_policy("deconf_proj_crc", "deconf_proj", fused=False)
    register_probe_policy("deconf_reweight_crc", "deconf_reweight", fused=False)
    register_probe_policy("deconf_both_crc", "deconf_both", fused=False)
    register_probe_policy("random_proj_crc", "random_proj_control", fused=False)
    register_probe_policy("raw_fused_crc", "raw_probe", fused=True)
    register_probe_policy("deconf_fused_crc", "deconf_proj", fused=True)

    # Evaluate CRC risk curves and Pareto frontiers.
    policy_results: dict[str, Any] = {}
    for name, sc in policies.items():
        p_cal = pref_store[name]["cal"]
        p_id = pref_store[name]["id"]
        p_ood = pref_store[name]["ood"]

        crc_rows: list[dict[str, Any]] = []
        for alpha in alphas:
            lam = calibrate_crc_threshold(
                sc["cal"], p_cal["leader_correct"], p_cal["full_correct"], alpha, lambda_grid=lam_grid
            )
            ev_id = evaluate_stopping_policy(
                sc["id"], p_id["leader_correct"], p_id["full_correct"], p_id["token_lens"], lam, seed=args.seed
            )
            ev_ood = evaluate_stopping_policy(
                sc["ood"], p_ood["leader_correct"], p_ood["full_correct"], p_ood["token_lens"], lam, seed=args.seed
            )
            crc_rows.append({"alpha": alpha, "lambda": lam, "id": ev_id, "ood": ev_ood})

        policy_results[name] = {
            "crc": crc_rows,
            "pareto_id": _pareto_curve(sc["id"], p_id["leader_correct"], p_id["full_correct"], p_id["token_lens"]),
            "pareto_ood": _pareto_curve(sc["ood"], p_ood["leader_correct"], p_ood["full_correct"], p_ood["token_lens"]),
        }

        mid = crc_rows[min(2, len(crc_rows) - 1)]
        print(
            f"  [{name:19s}] alpha={mid['alpha']:.2f} (lam={mid['lambda']:.3f}) | "
            f"ID err={mid['id']['excess_error']:.3f} tok={mid['id']['avg_tokens']:.0f} | "
            f"OOD err={mid['ood']['excess_error']:.3f} tok={mid['ood']['avg_tokens']:.0f}"
        )

    # 50-question target-domain recalibration ablation (split length shift vs domain shift).
    recal_results: dict[str, list[dict[str, Any]]] = {}
    q_math = len(math_all)
    recal_n = min(args.recal_n, max(10, q_math // 3))
    rng = np.random.default_rng(args.seed + 777)
    splits_ood = [rng.permutation(q_math) for _ in range(args.recal_repeats)]

    for name in ("raw_probe_crc", "deconf_proj_crc", "deconf_fused_crc"):
        sc_ood = policies[name]["ood"]
        p_ood = pref_store[name]["ood"]
        rows: list[dict[str, Any]] = []
        for alpha in alphas:
            errs: list[float] = []
            accs: list[float] = []
            toks: list[float] = []
            savings: list[float] = []
            for perm in splits_ood:
                r_idx = perm[:recal_n]
                e_idx = perm[recal_n:]
                lam_r = calibrate_crc_threshold(
                    sc_ood[r_idx],
                    p_ood["leader_correct"][r_idx],
                    p_ood["full_correct"][r_idx],
                    alpha,
                    lambda_grid=lam_grid,
                )
                ev = evaluate_stopping_policy(
                    sc_ood[e_idx],
                    p_ood["leader_correct"][e_idx],
                    p_ood["full_correct"][e_idx],
                    p_ood["token_lens"][e_idx],
                    lam_r,
                    n_bootstrap=0,
                )
                errs.append(float(ev["excess_error"]))
                accs.append(float(ev["accuracy"]))
                toks.append(float(ev["avg_tokens"]))
                savings.append(float(ev["token_savings_pct"]))
            rows.append(
                {
                    "alpha": alpha,
                    "recal_n": recal_n,
                    "excess_error_mean": float(np.mean(errs)),
                    "excess_error_std": float(np.std(errs)),
                    "accuracy_mean": float(np.mean(accs)),
                    "avg_tokens_mean": float(np.mean(toks)),
                    "token_savings_mean": float(np.mean(savings)),
                }
            )
        recal_results[name] = rows

    # Error analysis cases on OOD using alpha nearest to 0.05.
    target_idx = int(np.argmin([abs(a - 0.05) for a in alphas]))
    lam_raw_05 = float(policy_results["raw_probe_crc"]["crc"][target_idx]["lambda"])
    lam_dec_05 = float(policy_results["deconf_proj_crc"]["crc"][target_idx]["lambda"])
    error_cases = {
        "raw_probe_crc_ood": _find_failure_cases(
            math_all,
            policies["raw_probe_crc"]["ood"],
            pref_store["raw_probe_crc"]["ood"]["leader_correct"],
            pref_store["raw_probe_crc"]["ood"]["full_correct"],
            lam_raw_05,
        ),
        "deconf_proj_crc_ood": _find_failure_cases(
            math_all,
            policies["deconf_proj_crc"]["ood"],
            pref_store["deconf_proj_crc"]["ood"]["leader_correct"],
            pref_store["deconf_proj_crc"]["ood"]["full_correct"],
            lam_dec_05,
        ),
    }

    output = {
        "alphas": alphas,
        "recal_n": recal_n,
        "recal_repeats": args.recal_repeats,
        "fixed_n": fixed_n_results,
        "policies": policy_results,
        "recalibration_ood": recal_results,
        "error_cases": error_cases,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved conformal results -> {args.out_json}")


if __name__ == "__main__":
    main()
