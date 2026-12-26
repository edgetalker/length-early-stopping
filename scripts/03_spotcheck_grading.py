#!/usr/bin/env python3
"""Stage 3 (CPU): Export a stratified sample of graded trajectories for manual audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.common.schema import load_jsonl  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Create a markdown spot-check sheet for grading.")
    p.add_argument("--input", type=Path, required=True, help="Input JSONL (prefer MATH-500).")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "grading_spotcheck.md")
    p.add_argument("--n-per-class", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    records = load_jsonl(args.input)
    pos_items: list[tuple[dict, dict]] = []
    neg_items: list[tuple[dict, dict]] = []
    for rec in records:
        for tr in rec["trajectories"]:
            if tr.get("is_correct"):
                pos_items.append((rec, tr))
            else:
                neg_items.append((rec, tr))

    rng = np.random.default_rng(args.seed)
    n_pos = min(args.n_per_class, len(pos_items))
    n_neg = min(args.n_per_class, len(neg_items))
    pos_sel = [pos_items[i] for i in rng.choice(len(pos_items), size=n_pos, replace=False)] if n_pos else []
    neg_sel = [neg_items[i] for i in rng.choice(len(neg_items), size=n_neg, replace=False)] if n_neg else []

    lines: list[str] = [
        "# Grading Spot-Check Audit",
        "",
        f"- Source: `{args.input}`",
        f"- Sampled: {n_pos} correct + {n_neg} wrong = {n_pos + n_neg} trajectories",
        "- Please mark any extraction or equivalence error manually (`[x]` = verified ok, `[!]` = grading bug).",
        "",
    ]

    all_sel = [(True, r, t) for r, t in pos_sel] + [(False, r, t) for r, t in neg_sel]
    for idx, (label, rec, tr) in enumerate(all_sel, start=1):
        q_snip = rec["question"].replace("\n", " ")[:240]
        tail = tr["text"].replace("\n", " ")[-260:]
        lines.extend(
            [
                f"## {idx}. `{rec['question_id']}` (sample {tr['sample_idx']}) — auto=`{label}`",
                f"- **Check**: [ ] OK / [ ] BUG",
                f"- **Gold**: `{rec['gold_answer']}`",
                f"- **Extracted**: `{tr.get('extracted_answer')}` (`has_boxed={tr.get('has_boxed')}`, `token_len={tr.get('token_len')}`)",
                f"- **Problem**: {q_snip}",
                f"- **Response tail**: `{tail}`",
                "",
            ]
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote spot-check audit ({n_pos + n_neg} items) -> {args.out}")


if __name__ == "__main__":
    main()
