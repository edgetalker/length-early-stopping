"""Shared I/O schemas, strict question-level splits, and anchor token indexing."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

TRAJ_ANCHOR_NAMES = ["pre_box", "answer_end", "mean_pool"]
_LAST_BOXED_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def save_hidden_states_npz(
    path: str | Path,
    question_ids: list[str],
    layer_indices: list[int],
    prompt_states: np.ndarray,
    traj_states: np.ndarray,
    has_pre_box: np.ndarray,
) -> None:
    """Save compact float16 hidden states following the canonical project schema.

    Expected shapes:
      - question_ids: (Q,)
      - layer_indices: (L,)
      - prompt_states: (Q, L, D) float16
      - traj_states: (Q, N, L, 3, D) float16 for ["pre_box", "answer_end", "mean_pool"]
      - has_pre_box: (Q, N) bool
    """
    q = len(question_ids)
    l_cnt = len(layer_indices)
    assert prompt_states.shape[:2] == (q, l_cnt), f"Bad prompt_states shape: {prompt_states.shape}"
    assert traj_states.shape[0] == q, f"Bad traj_states Q dim: {traj_states.shape}"
    assert traj_states.shape[2] == l_cnt, f"Bad traj_states L dim: {traj_states.shape}"
    assert traj_states.shape[3] == len(TRAJ_ANCHOR_NAMES), f"Bad anchor dim: {traj_states.shape}"
    assert traj_states.shape[4] == prompt_states.shape[2], "Hidden dim D mismatch"
    assert has_pre_box.shape == traj_states.shape[:2], f"Bad has_pre_box shape: {has_pre_box.shape}"

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        question_ids=np.asarray(question_ids, dtype=str),
        layer_indices=np.asarray(layer_indices, dtype=np.int32),
        traj_anchor_names=np.asarray(TRAJ_ANCHOR_NAMES, dtype=str),
        prompt_states=prompt_states.astype(np.float16, copy=False),
        traj_states=traj_states.astype(np.float16, copy=False),
        has_pre_box=has_pre_box.astype(bool, copy=False),
    )


def load_hidden_states_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def split_question_ids(
    question_ids: list[str],
    train_n: int,
    cal_n: int,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Deterministically partition unique question IDs into disjoint splits."""
    unique_ids = sorted(set(question_ids))
    if train_n + cal_n >= len(unique_ids):
        raise ValueError(
            f"Requested train_n={train_n} + cal_n={cal_n} >= total unique questions={len(unique_ids)}"
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_ids))
    shuffled = [unique_ids[i] for i in perm]

    splits = {
        "train_probe": sorted(shuffled[:train_n]),
        "cal_conformal": sorted(shuffled[train_n : train_n + cal_n]),
        "test_id": sorted(shuffled[train_n + cal_n :]),
    }

    s_train, s_cal, s_test = (
        set(splits["train_probe"]),
        set(splits["cal_conformal"]),
        set(splits["test_id"]),
    )
    assert s_train.isdisjoint(s_cal), "train_probe and cal_conformal overlap!"
    assert s_train.isdisjoint(s_test), "train_probe and test_id overlap!"
    assert s_cal.isdisjoint(s_test), "cal_conformal and test_id overlap!"
    return splits


def locate_anchor_token_indices(
    prompt_len: int,
    full_len: int,
    response_text: str,
    response_offsets: list[tuple[int, int]],
) -> dict[str, int | bool]:
    """Locate token indices for prompt_end, pre_box, and answer_end.

    `response_offsets` maps each generated token (relative index 0..gen_len-1)
    to its `(start_char, end_char)` span in `response_text`.
    """
    if prompt_len <= 0:
        raise ValueError(f"prompt_len must be positive, got {prompt_len}")
    if full_len <= prompt_len:
        idx = max(0, full_len - 1)
        return {
            "prompt_end": max(0, prompt_len - 1),
            "pre_box": idx,
            "answer_end": idx,
            "has_pre_box": False,
        }

    prompt_end = prompt_len - 1
    answer_end = full_len - 1
    pre_box = answer_end
    has_pre_box = False

    matches = list(_LAST_BOXED_RE.finditer(response_text))
    if matches and response_offsets:
        box_char = matches[-1].start()
        gen_len = full_len - prompt_len
        # Find the first token overlapping or immediately after `box_char`.
        box_rel_idx = None
        for rel_idx, (c_start, c_end) in enumerate(response_offsets[:gen_len]):
            if c_end > box_char:
                box_rel_idx = rel_idx
                break
        if box_rel_idx is not None:
            # Position immediately preceding `\boxed{` (staying >= prompt_end).
            pre_box = max(prompt_end, prompt_len + box_rel_idx - 1)
            has_pre_box = True

    return {
        "prompt_end": prompt_end,
        "pre_box": pre_box,
        "answer_end": answer_end,
        "has_pre_box": has_pre_box,
    }
