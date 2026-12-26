#!/usr/bin/env python3
"""Stage 2 (CPU): Validate pilot sampling results against admission criteria."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import pointbiserialr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.common.math_grader import canonicalize_answer_key  # noqa: E402
from scripts.common.schema import load_jsonl  # noqa: E402


def summarize_dataset(records: list[dict], name: str) -> dict[str, float]:
    n_q = len(records)
    traj_correct: list[int] = []
    maj_correct: list[int] = []
    has_boxed_flags: list[int] = []
    trunc_flags: list[int] = []
    all_lens: list[float] = []
    corr_lens: list[float] = []
    wrong_lens: list[float] = []

    for rec in records:
        counts: Counter[str] = Counter()
        key_corr: dict[str, bool] = {}
        for tr in rec["trajectories"]:
            is_c = bool(tr["is_correct"])
            tlen = float(tr["token_len"])
            traj_correct.append(int(is_c))
            has_boxed_flags.append(int(bool(tr.get("has_boxed", False))))
            trunc_flags.append(int(tr.get("finish_reason") == "length"))
            all_lens.append(tlen)
            if is_c:
                corr_lens.append(tlen)
            else:
                wrong_lens.append(tlen)
            key = tr.get("canonical_key") or canonicalize_answer_key(tr.get("extracted_answer"))
            counts[key] += 1
            key_corr[key] = key_corr.get(key, False) or is_c
        leader = counts.most_common(1)[0][0]
        maj_correct.append(int(key_corr[leader]))

    pass1 = float(np.mean(traj_correct))
    pass_maj = float(np.mean(maj_correct))
    boxed_rate = float(np.mean(has_boxed_flags))
    trunc_rate = float(np.mean(trunc_flags))

    log_lens = np.log1p(np.asarray(all_lens, dtype=np.float64))
    y_arr = np.asarray(traj_correct, dtype=np.float64)
    if len(np.unique(y_arr)) >= 2:
        r_pb, p_val = pointbiserialr(y_arr, log_lens)
        r_pb, p_val = float(r_pb), float(p_val)
    else:
        r_pb, p_val = float("nan"), float("nan")

    stats = {
        "n_questions": float(n_q),
        "pass1": pass1,
        "pass_maj": pass_maj,
        "maj_gain": pass_maj - pass1,
        "boxed_rate": boxed_rate,
        "trunc_rate": trunc_rate,
        "len_mean": float(np.mean(all_lens)),
        "len_median": float(np.median(all_lens)),
        "len_corr_mean": float(np.mean(corr_lens)) if corr_lens else float("nan"),
        "len_wrong_mean": float(np.mean(wrong_lens)) if wrong_lens else float("nan"),
        "corr_r_loglen": r_pb,
        "corr_p_val": p_val,
    }

    print(f"\n=== {name} ({n_q} questions) ===")
    print(f"  Pass@1 (mean traj acc) : {pass1:.3f}")
    print(f"  Majority Vote Acc      : {pass_maj:.3f} (gain = {pass_maj - pass1:+.3f})")
    print(f"  has_boxed rate         : {boxed_rate:.3f}")
    print(f"  Truncation rate        : {trunc_rate:.3f}")
    print(
        f"  Token len mean/median  : {stats['len_mean']:.1f} / {stats['len_median']:.1f} "
        f"(correct={stats['len_corr_mean']:.1f}, wrong={stats['len_wrong_mean']:.1f})"
    )
    print(f"  r(is_correct, log len) : {r_pb:+.3f} (p={p_val:.2e})")
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description="Check pilot JSONL statistics before full GPU run.")
    p.add_argument("--gsm8k", type=Path, required=True)
    p.add_argument("--math500", type=Path, required=True)
    args = p.parse_args()

    gsm_recs = load_jsonl(args.gsm8k)
    math_recs = load_jsonl(args.math500)

    gsm = summarize_dataset(gsm_recs, "GSM8K")
    m500 = summarize_dataset(math_recs, "MATH-500")

    len_ratio = m500["len_mean"] / max(gsm["len_mean"], 1e-6)
    print("\n=== Admission Checklist ===")
    c1 = 0.55 <= gsm["pass1"] <= 0.85
    c2 = gsm["maj_gain"] >= 0.04
    c3 = len_ratio >= 1.5
    c4 = abs(gsm["corr_r_loglen"]) >= 0.15

    print(f"  [{'GO' if c1 else 'WARN'}] GSM8K Pass@1 in [0.55, 0.85] (ideal 0.60-0.80): {gsm['pass1']:.3f}")
    print(f"  [{'GO' if c2 else 'WARN'}] GSM8K MajVote gain >= 0.04: {gsm['maj_gain']:+.3f}")
    print(f"  [{'GO' if c3 else 'WARN'}] Length shift MATH/GSM8K >= 1.5x: {len_ratio:.2f}x")
    print(f"  [{'GO' if c4 else 'WARN'}] GSM8K |r(correct, log_len)| >= 0.15: {abs(gsm['corr_r_loglen']):.3f}")

    if gsm["len_wrong_mean"] > 0 and m500["len_corr_mean"] > 0:
        print(
            f"  [INFO] GSM8K wrong mean len ({gsm['len_wrong_mean']:.1f}) vs. "
            f"MATH-500 correct mean len ({m500['len_corr_mean']:.1f})"
        )

    if not (c1 and c2):
        print(
            "\nSuggestion: Consider switching model size (e.g., 1.5B vs 3B vs 7B) "
            "before launching the full run."
        )


if __name__ == "__main__":
    main()
