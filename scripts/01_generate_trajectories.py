#!/usr/bin/env python3
"""Stage 1 (Cloud GPU): Sample CoT trajectories via vLLM and save graded JSONLs.

Supports `--pilot` (50 questions per dataset), `--resume`, and chunked writes.
Does NOT run automatically on import; execute on a GPU server with vLLM installed.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.common.math_grader import (  # noqa: E402
    canonicalize_answer_key,
    extract_gsm8k_gold,
    extract_last_boxed,
    is_math_equivalent,
    normalize_math_str,
)
from scripts.common.schema import append_jsonl, load_jsonl  # noqa: E402

SYSTEM_PROMPT = (
    "You are a careful math solver. Solve the problem step by step and place your "
    "final answer inside \\boxed{...}."
)


def _format_prompt(tokenizer: Any, question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Problem:\n{question.strip()}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return f"{SYSTEM_PROMPT}\n\nProblem:\n{question.strip()}\n\nSolution:\n"


def _step_nll_and_entropy(token_id: int, step_lp_dict: dict[int, Any] | None) -> tuple[float, float]:
    """Compute exact sampled-token NLL and top-k entropy from vLLM step logprobs."""
    if not step_lp_dict:
        return float("nan"), float("nan")

    chosen_lp = None
    probs: list[float] = []
    for tid, lp_obj in step_lp_dict.items():
        lp = float(lp_obj.logprob if hasattr(lp_obj, "logprob") else lp_obj)
        if tid == token_id:
            chosen_lp = lp
        probs.append(math.exp(lp))

    nll = -chosen_lp if chosen_lp is not None else float("nan")
    p_sum = sum(probs)
    if p_sum <= 0.0:
        return nll, float("nan")

    # Include residual tail probability mass as one lumped bucket if p_sum < 1.
    ent = 0.0
    for p in probs:
        if p > 0.0:
            p_norm = p / max(p_sum, 1.0)
            ent -= p_norm * math.log(p_norm)
    if p_sum < 1.0 - 1e-9:
        p_rem = 1.0 - p_sum
        ent -= p_rem * math.log(p_rem)
    return nll, ent


def _load_questions(name: str, limit: int | None, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset
    import numpy as np

    items: list[dict[str, Any]] = []
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for idx, row in enumerate(ds):
            items.append(
                {
                    "question_id": f"gsm8k_{idx:04d}",
                    "dataset": "gsm8k",
                    "question": row["question"],
                    "gold_answer": extract_gsm8k_gold(row["answer"]),
                    "level": "gsm8k",
                }
            )
    elif name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for idx, row in enumerate(ds):
            items.append(
                {
                    "question_id": f"math500_{idx:04d}",
                    "dataset": "math500",
                    "question": row["problem"],
                    "gold_answer": normalize_math_str(str(row["answer"])),
                    "level": str(row.get("level", "unknown")),
                    "subject": str(row.get("subject", "unknown")),
                }
            )
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    if limit is not None and limit < len(items):
        rng = np.random.default_rng(seed)
        chosen = sorted(rng.choice(len(items), size=limit, replace=False).tolist())
        items = [items[i] for i in chosen]
    return items


def run_dataset(
    llm: Any,
    tokenizer: Any,
    dataset_name: str,
    out_path: Path,
    args: argparse.Namespace,
) -> None:
    from vllm import SamplingParams

    limit = args.pilot_n if args.pilot else args.max_questions
    if dataset_name == "gsm8k" and not args.pilot and args.gsm8k_n is not None:
        limit = args.gsm8k_n
    if dataset_name == "math500" and not args.pilot and args.math500_n is not None:
        limit = args.math500_n

    questions = _load_questions(dataset_name, limit=limit, seed=args.seed)

    done_ids: set[str] = set()
    if args.resume and out_path.exists():
        for rec in load_jsonl(out_path):
            done_ids.add(rec["question_id"])
        print(f"[{dataset_name}] Resuming: skipping {len(done_ids)} completed questions.")
    elif out_path.exists():
        out_path.unlink()

    pending = [q for q in questions if q["question_id"] not in done_ids]
    if not pending:
        print(f"[{dataset_name}] Nothing to generate -> {out_path}")
        return

    sampling_params = SamplingParams(
        n=args.n_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        logprobs=args.logprobs,
        seed=args.seed,
    )

    print(
        f"[{dataset_name}] Generating {len(pending)} questions x {args.n_samples} samples "
        f"(chunk_size={args.chunk_size}) -> {out_path}"
    )

    for start in range(0, len(pending), args.chunk_size):
        chunk = pending[start : start + args.chunk_size]
        prompts = [_format_prompt(tokenizer, q["question"]) for q in chunk]
        outputs = llm.generate(prompts, sampling_params)

        chunk_records: list[dict[str, Any]] = []
        for q, prompt_text, req_out in zip(chunk, prompts, outputs):
            trajectories: list[dict[str, Any]] = []
            for s_idx, comp in enumerate(req_out.outputs):
                text = comp.text
                tok_ids = list(comp.token_ids)
                step_lps = comp.logprobs or []

                nlls: list[float] = []
                ents: list[float] = []
                for tid, lp_dict in zip(tok_ids, step_lps):
                    nll, ent = _step_nll_and_entropy(tid, lp_dict)
                    if math.isfinite(nll):
                        nlls.append(nll)
                    if math.isfinite(ent):
                        ents.append(ent)

                extracted, has_boxed = extract_last_boxed(text)
                is_corr = is_math_equivalent(
                    extracted, q["gold_answer"], use_math_verify=not args.no_math_verify
                )
                canon_key = canonicalize_answer_key(extracted)

                trajectories.append(
                    {
                        "sample_idx": s_idx,
                        "text": text,
                        "token_len": len(tok_ids),
                        "finish_reason": comp.finish_reason,
                        "mean_nll": float(sum(nlls) / len(nlls)) if nlls else float("nan"),
                        "max_nll": float(max(nlls)) if nlls else float("nan"),
                        "mean_entropy": float(sum(ents) / len(ents)) if ents else float("nan"),
                        "max_entropy": float(max(ents)) if ents else float("nan"),
                        "extracted_answer": extracted,
                        "canonical_key": canon_key,
                        "has_boxed": bool(has_boxed),
                        "is_correct": bool(is_corr),
                    }
                )

            rec = dict(q)
            rec["prompt"] = prompt_text
            rec["trajectories"] = trajectories
            chunk_records.append(rec)

        append_jsonl(chunk_records, out_path)
        print(
            f"[{dataset_name}] Progress: {min(start + args.chunk_size, len(pending))}/{len(pending)}"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample CoT trajectories with vLLM and grade them.")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--dataset", choices=["gsm8k", "math500", "both"], default="both")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data")
    p.add_argument("--pilot", action="store_true", help="Sample 50 questions per dataset.")
    p.add_argument("--pilot-n", type=int, default=50)
    p.add_argument("--gsm8k-n", type=int, default=1000)
    p.add_argument("--math500-n", type=int, default=500)
    p.add_argument("--max-questions", type=int, default=None)
    p.add_argument("--n-samples", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--logprobs", type=int, default=5)
    p.add_argument("--chunk-size", type=int, default=50)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-math-verify", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        trust_remote_code=False,
    )

    datasets_to_run = ["gsm8k", "math500"] if args.dataset == "both" else [args.dataset]
    suffix = "_pilot" if args.pilot else ""
    for ds_name in datasets_to_run:
        out_path = args.out_dir / f"{ds_name}{suffix}_trajs.jsonl"
        run_dataset(llm, tokenizer, ds_name, out_path, args)


if __name__ == "__main__":
    main()
