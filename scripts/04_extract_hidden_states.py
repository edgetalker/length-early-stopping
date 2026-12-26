#!/usr/bin/env python3
"""Stage 4 (Cloud GPU): Extract compact float16 hidden states via HF Transformers prefill.

Uses forward hooks on 5 selected decoder layers only to minimize VRAM on 24GB GPUs:
  depth fractions = [0.25, 0.50, 0.75, 0.90, 1.00]
Anchors saved:
  - prompt_states: (Q, L, D) at `prompt_end`
  - traj_states:   (Q, N, L, 3, D) at ["pre_box", "answer_end", "mean_pool"]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.common.schema import (  # noqa: E402
    load_jsonl,
    locate_anchor_token_indices,
    save_hidden_states_npz,
)


def _select_layer_indices(num_layers: int, fractions: tuple[float, ...] = (0.25, 0.50, 0.75, 0.90, 1.00)) -> list[int]:
    indices = [max(0, min(num_layers - 1, int(round(f * num_layers)) - 1)) for f in fractions]
    # Ensure strictly unique while preserving sorted order.
    dedup = sorted(set(indices))
    return dedup


def _get_decoder_layers(model: Any):
    """Locate transformer layer ModuleList for standard causal LM architectures."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError("Could not locate decoder layers on model.")


def extract_for_dataset(
    model: Any,
    tokenizer: Any,
    jsonl_path: Path,
    npz_path: Path,
    layer_indices: list[int],
    batch_size: int,
    max_seq_len: int,
    device: str,
) -> None:
    import torch
    from tqdm import tqdm

    records = load_jsonl(jsonl_path)
    q_cnt = len(records)
    n_cnt = len(records[0]["trajectories"])
    l_cnt = len(layer_indices)
    hidden_dim = int(model.config.hidden_size)

    question_ids = [r["question_id"] for r in records]
    prompt_states = np.zeros((q_cnt, l_cnt, hidden_dim), dtype=np.float16)
    traj_states = np.zeros((q_cnt, n_cnt, l_cnt, 3, hidden_dim), dtype=np.float16)
    has_pre_box = np.zeros((q_cnt, n_cnt), dtype=bool)
    prompt_filled = np.zeros(q_cnt, dtype=bool)

    captured: dict[int, torch.Tensor] = {}
    layers = _get_decoder_layers(model)
    hooks = []

    def make_hook(l_pos: int):
        def _hook(_module, _inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            captured[l_pos] = tensor.detach()
        return _hook

    for l_pos, layer_idx in enumerate(layer_indices):
        hooks.append(layers[layer_idx].register_forward_hook(make_hook(l_pos)))

    # Flatten all (q_idx, s_idx) pairs and sort by length to reduce padding overhead.
    jobs: list[tuple[int, int, str, str]] = []
    for qi, rec in enumerate(records):
        for si, tr in enumerate(rec["trajectories"]):
            jobs.append((qi, si, rec["prompt"], tr["text"]))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token

    try:
        with torch.inference_mode():
            # Tokenize prompt lengths once for deterministic boundary alignment.
            prompt_enc = [
                tokenizer(r["prompt"], add_special_tokens=False)["input_ids"]
                for r in records
            ]

            for start in tqdm(range(0, len(jobs), batch_size), desc=f"Extract {jsonl_path.stem}"):
                batch_jobs = jobs[start : start + batch_size]
                input_ids_list: list[list[int]] = []
                meta_list: list[dict[str, int | bool]] = []

                for qi, si, _p_text, r_text in batch_jobs:
                    p_ids = prompt_enc[qi]
                    r_tok = tokenizer(
                        r_text,
                        add_special_tokens=False,
                        return_offsets_mapping=True,
                    )
                    r_ids = r_tok["input_ids"]
                    r_offsets = r_tok["offset_mapping"]

                    if len(p_ids) + len(r_ids) > max_seq_len:
                        keep_r = max(1, max_seq_len - len(p_ids))
                        r_ids = r_ids[:keep_r]
                        r_offsets = r_offsets[:keep_r]
                        if len(p_ids) >= max_seq_len:
                            p_ids = p_ids[-(max_seq_len - 1) :]

                    full_ids = p_ids + r_ids
                    anchors = locate_anchor_token_indices(
                        prompt_len=len(p_ids),
                        full_len=len(full_ids),
                        response_text=r_text,
                        response_offsets=r_offsets,
                    )
                    anchors["qi"] = qi
                    anchors["si"] = si
                    anchors["prompt_len"] = len(p_ids)
                    anchors["full_len"] = len(full_ids)
                    input_ids_list.append(full_ids)
                    meta_list.append(anchors)

                max_len = max(len(ids) for ids in input_ids_list)
                bs = len(input_ids_list)
                input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
                for b_i, ids in enumerate(input_ids_list):
                    input_ids[b_i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    attn_mask[b_i, : len(ids)] = 1

                captured.clear()
                backbone = model.model if hasattr(model, "model") else model
                backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)

                for l_pos in range(l_cnt):
                    h_layer = captured[l_pos]  # (B, T, D)
                    for b_i, m in enumerate(meta_list):
                        qi = int(m["qi"])
                        si = int(m["si"])
                        p_len = int(m["prompt_len"])
                        f_len = int(m["full_len"])
                        p_end = int(m["prompt_end"])
                        pre_b = int(m["pre_box"])
                        a_end = int(m["answer_end"])

                        if l_pos == 0:
                            has_pre_box[qi, si] = bool(m["has_pre_box"])
                        if not prompt_filled[qi]:
                            prompt_states[qi, l_pos] = (
                                h_layer[b_i, p_end].to(torch.float16).cpu().numpy()
                            )

                        traj_states[qi, si, l_pos, 0] = (
                            h_layer[b_i, pre_b].to(torch.float16).cpu().numpy()
                        )
                        traj_states[qi, si, l_pos, 1] = (
                            h_layer[b_i, a_end].to(torch.float16).cpu().numpy()
                        )
                        if f_len > p_len:
                            mean_vec = h_layer[b_i, p_len:f_len].float().mean(dim=0)
                        else:
                            mean_vec = h_layer[b_i, a_end].float()
                        traj_states[qi, si, l_pos, 2] = (
                            mean_vec.to(torch.float16).cpu().numpy()
                        )

                for m in meta_list:
                    prompt_filled[int(m["qi"])] = True
    finally:
        for h in hooks:
            h.remove()

    save_hidden_states_npz(
        path=npz_path,
        question_ids=question_ids,
        layer_indices=layer_indices,
        prompt_states=prompt_states,
        traj_states=traj_states,
        has_pre_box=has_pre_box,
    )
    size_mb = npz_path.stat().st_size / (1024 * 1024)
    print(f"Saved hidden states -> {npz_path} ({size_mb:.1f} MB)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract compact float16 hidden states.")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--out-npz", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=3072)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=False)
    load_kwargs: dict[str, Any] = {
        "dtype": dtype_map[args.dtype],
        "device_map": args.device,
        "trust_remote_code": False,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, use_kernels=False, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()

    num_layers = int(model.config.num_hidden_layers)
    layer_indices = _select_layer_indices(num_layers)
    print(f"Model has {num_layers} layers; extracting indices {layer_indices}")

    extract_for_dataset(
        model=model,
        tokenizer=tokenizer,
        jsonl_path=args.input_jsonl,
        npz_path=args.out_npz,
        layer_indices=layer_indices,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        device=args.device,
    )


if __name__ == "__main__":
    main()
