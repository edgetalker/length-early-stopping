#!/usr/bin/env python3
"""Stage 7 (Local CPU): Generate the 4 core experiment figures (PDF + PNG)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "lines.linewidth": 1.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=200)
    plt.close(fig)


# Colorblind-safe Okabe-Ito palette
COLORS = {
    "raw": "#D55E00",
    "deconf": "#0072B2",
    "fused": "#009E73",
    "random": "#CC79A7",
    "surface": "#E69F00",
    "esc": "#56B4E9",
    "fixed": "#4D4D4D",
    "recal": "#7B3294",
}


def make_fig1_confounding(probe_res: dict, out_dir: Path) -> None:
    anchor = probe_res["config"]["best_anchor"]
    rows = [r for r in probe_res["sweep"] if r["anchor"] == anchor]
    rows.sort(key=lambda r: r["layer_idx"])
    layers = [r["layer_idx"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), sharey=True)

    # Left: GSM8K ID (raw vs length-matched AUROC)
    ax = axes[0]
    ax.plot(layers, [r["raw_id"]["auroc"] for r in rows], "o-", color=COLORS["raw"], label="Raw Probe (Overall)")
    ax.plot(layers, [r["raw_id"]["lm_auroc"] for r in rows], "o--", color=COLORS["raw"], alpha=0.65, label="Raw Probe (Len-Matched)")
    ax.plot(layers, [r["deconf_proj_id"]["auroc"] for r in rows], "s-", color=COLORS["deconf"], label="Deconf Proj (Overall)")
    ax.plot(layers, [r["deconf_proj_id"]["lm_auroc"] for r in rows], "s--", color=COLORS["deconf"], alpha=0.65, label="Deconf Proj (Len-Matched)")
    ax.plot(layers, [r["random_proj_id"]["auroc"] for r in rows], "^:", color=COLORS["random"], label="Random Subspace Ctrl")
    ax.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_title(f"GSM8K (ID) — anchor: {anchor}")
    ax.set_xlabel("Transformer Layer Index")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.35, 1.0)
    ax.legend(loc="lower right", frameon=True)

    # Right: MATH-500 OOD
    ax = axes[1]
    ax.plot(layers, [r["raw_ood"]["auroc"] for r in rows], "o-", color=COLORS["raw"], label="Raw Probe (Overall)")
    ax.plot(layers, [r["raw_ood"]["lm_auroc"] for r in rows], "o--", color=COLORS["raw"], alpha=0.65, label="Raw Probe (Len-Matched)")
    ax.plot(layers, [r["deconf_proj_ood"]["auroc"] for r in rows], "s-", color=COLORS["deconf"], label="Deconf Proj (Overall)")
    ax.plot(layers, [r["deconf_proj_ood"]["lm_auroc"] for r in rows], "s--", color=COLORS["deconf"], alpha=0.65, label="Deconf Proj (Len-Matched)")
    ax.plot(layers, [r["random_proj_ood"]["auroc"] for r in rows], "^:", color=COLORS["random"], label="Random Subspace Ctrl")
    ax.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_title(f"MATH-500 (OOD) — anchor: {anchor}")
    ax.set_xlabel("Transformer Layer Index")
    ax.legend(loc="lower right", frameon=True)

    fig.suptitle("Layer-wise Probe AUROC & Length-Confounding Diagnostic", y=1.03)
    fig.tight_layout()
    _save(fig, out_dir, "fig1_confounding_diagnostic")


def make_fig2_calibration(probe_res: dict, out_dir: Path) -> None:
    methods = probe_res["methods"]
    specs = [
        ("surface_only", "Surface Only", COLORS["surface"], "^"),
        ("raw_probe", "Raw Probe", COLORS["raw"], "o"),
        ("deconf_proj", "Deconf Proj", COLORS["deconf"], "s"),
        ("deconf_reweight", "Deconf Reweight", COLORS["fused"], "D"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.1), sharey=True)
    for ax, split_key, title in (
        (axes[0], "id", "GSM8K (ID)"),
        (axes[1], "ood", "MATH-500 (OOD)"),
    ):
        ax.plot([0, 1], [0, 1], "--", color="#666666", linewidth=1.1, label="Perfect calibration")
        for key, label, color, marker in specs:
            if key not in methods:
                continue
            m = methods[key][split_key]
            rel = m["reliability"]
            if rel["conf"]:
                ax.plot(
                    rel["conf"],
                    rel["acc"],
                    marker=marker,
                    color=color,
                    label=f"{label} (ECE={m['ece']:.3f}, B={m['brier']:.3f})",
                )
        ax.set_title(title)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.legend(loc="lower right", frameon=True, fontsize=7.8)
    axes[0].set_ylabel("Empirical Accuracy")
    fig.suptitle("Reliability Diagrams After Temperature Scaling", y=1.03)
    fig.tight_layout()
    _save(fig, out_dir, "fig2_calibration")


def make_fig3_pareto(conf_res: dict, out_dir: Path) -> None:
    policies = conf_res["policies"]
    fixed_n = conf_res["fixed_n"]

    specs = [
        ("esc_agreement", "ESC / Agreement", COLORS["esc"], "--"),
        ("surface_crc", "Surface Only", COLORS["surface"], ":"),
        ("raw_probe_crc", "Raw Probe", COLORS["raw"], "-"),
        ("deconf_proj_crc", "Deconf Proj", COLORS["deconf"], "-"),
        ("deconf_fused_crc", "Deconf + Agreement", COLORS["fused"], "-"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    for ax, split_key, pareto_key, title in (
        (axes[0], "id", "pareto_id", "GSM8K (ID)"),
        (axes[1], "ood", "pareto_ood", "MATH-500 (OOD)"),
    ):
        fx = fixed_n[split_key]
        ax.plot(
            [p["avg_tokens"] for p in fx],
            [p["accuracy"] for p in fx],
            "o-",
            color=COLORS["fixed"],
            label="Fixed-N SC",
            zorder=2,
        )
        for p in fx:
            ax.annotate(f"N={p['n']}", (p["avg_tokens"], p["accuracy"]), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)

        for key, label, color, ls in specs:
            if key not in policies:
                continue
            pts = sorted(policies[key][pareto_key], key=lambda d: d["avg_tokens"])
            ax.plot(
                [p["avg_tokens"] for p in pts],
                [p["accuracy"] for p in pts],
                linestyle=ls,
                color=color,
                label=label,
            )

        ax.set_title(title)
        ax.set_xlabel("Average Generated Tokens per Question")
        ax.set_ylabel("Accuracy")
        ax.legend(loc="lower right", frameon=True)

    fig.suptitle("Accuracy vs. Average Token Cost Pareto Frontier", y=1.03)
    fig.tight_layout()
    _save(fig, out_dir, "fig3_pareto_frontier")


def make_fig4_risk(conf_res: dict, out_dir: Path, ablation_res: dict | None = None) -> None:
    alphas = np.asarray(conf_res["alphas"], dtype=np.float64)
    policies = conf_res["policies"]
    recal = conf_res["recalibration_ood"]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), sharey=True)
    max_a = float(np.max(alphas))

    # Left: GSM8K ID (use 20-split mean +/- std when ablation_res is available)
    ax = axes[0]
    ax.plot([0, max_a], [0, max_a], "--", color="#555555", linewidth=1.1, label="Target bound (y = x)")
    ms_pols = ablation_res["multiseed_id_crc"]["policies"] if ablation_res and "multiseed_id_crc" in ablation_res else None
    n_splits = ablation_res["multiseed_id_crc"]["n_splits"] if ms_pols else 0
    for key, label, color, marker in (
        ("raw_probe_crc", "Raw Probe", COLORS["raw"], "o"),
        ("deconf_proj_crc", "Deconf Proj", COLORS["deconf"], "s"),
        ("deconf_fused_crc", "Deconf + Agreement", COLORS["fused"], "D"),
    ):
        if ms_pols and key in ms_pols:
            rows = ms_pols[key]
            ys = np.array([r["excess_error_mean"] for r in rows])
            errs = np.array([r["excess_error_std"] for r in rows])
            ax.errorbar(alphas, ys, yerr=errs, fmt=f"{marker}-", color=color, capsize=3, label=label)
        elif key in policies:
            rows = policies[key]["crc"]
            ys = np.array([r["id"]["excess_error"] for r in rows])
            los = ys - np.array([r["id"]["excess_error_ci95"][0] for r in rows])
            his = np.array([r["id"]["excess_error_ci95"][1] for r in rows]) - ys
            ax.errorbar(alphas, ys, yerr=[los, his], fmt=f"{marker}-", color=color, capsize=3, label=label)
    ax.set_title(f"GSM8K (ID — {n_splits}-split mean ± std)" if ms_pols else "GSM8K (ID — Exchangeable)")
    ax.set_xlabel("Target Risk Bound α")
    ax.set_ylabel("Empirical Excess Error")
    ax.legend(loc="upper left", frameon=True)

    # Right: MATH-500 OOD (shift failure + deconfounding + 50-sample recalibration)
    ax = axes[1]
    ax.plot([0, max_a], [0, max_a], "--", color="#555555", linewidth=1.1, label="Target bound (y = x)")
    for key, label, color, marker in (
        ("raw_probe_crc", "Raw Probe (zero-shot)", COLORS["raw"], "o"),
        ("deconf_proj_crc", "Deconf Proj (zero-shot)", COLORS["deconf"], "s"),
        ("deconf_fused_crc", "Deconf + Agree (zero-shot)", COLORS["fused"], "D"),
    ):
        if key not in policies:
            continue
        rows = policies[key]["crc"]
        ys = np.array([r["ood"]["excess_error"] for r in rows])
        los = ys - np.array([r["ood"]["excess_error_ci95"][0] for r in rows])
        his = np.array([r["ood"]["excess_error_ci95"][1] for r in rows]) - ys
        ax.errorbar(alphas, ys, yerr=[los, his], fmt=f"{marker}-", color=color, capsize=3, label=label)

    if "deconf_proj_crc" in recal:
        r_rows = recal["deconf_proj_crc"]
        r_y = np.array([r["excess_error_mean"] for r in r_rows])
        r_s = np.array([r["excess_error_std"] for r in r_rows])
        recal_n = conf_res.get("recal_n", 50)
        ax.errorbar(
            alphas,
            r_y,
            yerr=r_s,
            fmt="^--",
            color=COLORS["recal"],
            capsize=3,
            label=f"Deconf Proj + {recal_n}-sample Recal",
        )

    ax.set_title("MATH-500 (OOD — Length & Difficulty Shift)")
    ax.set_xlabel("Target Risk Bound α")
    ax.legend(loc="upper left", frameon=True)

    fig.suptitle("Conformal Risk Control: Target α vs. Empirical Excess Error", y=1.03)
    fig.tight_layout()
    _save(fig, out_dir, "fig4_conformal_risk")


def make_fig5_ablations(ablation_res: dict, out_dir: Path) -> None:
    soft = ablation_res["soft_deconfounding"]
    levels = ablation_res["math500_levels"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))

    # Left: Soft deconfounding trade-off (gamma in [0, 1]) on MATH-500 OOD
    ax = axes[0]
    gammas = soft["gammas"]
    for a_name, label, color, marker in (
        ("mean_pool", "mean_pool", COLORS["deconf"], "o"),
        ("answer_end", "answer_end", COLORS["raw"], "s"),
        ("pre_box", "pre_box", COLORS["fused"], "^"),
    ):
        rows = soft["anchors"][a_name]
        ax.plot(gammas, [r["ood"]["auroc"] for r in rows], f"{marker}-", color=color, label=f"{label} (Overall)")
        ax.plot(gammas, [r["ood"]["lm_auroc"] for r in rows], f"{marker}--", color=color, alpha=0.65, label=f"{label} (Len-Matched)")

    ax.set_title(f"Soft Deconfounding Trade-off (MATH-500, L{soft['layer_idx']})")
    ax.set_xlabel("Projection Strength γ")
    ax.set_ylabel("OOD AUROC")
    ax.set_xticks(gammas)
    ax.set_ylim(0.68, 0.90)
    ax.legend(loc="lower left", frameon=True, ncol=2, fontsize=7.2)

    # Right: MATH-500 difficulty level breakdown (Levels 1-5)
    ax = axes[1]
    lvs = np.array([r["level"] for r in levels])
    lens = [r["token_len_mean"] for r in levels]

    ax_tok = ax.twinx()
    ax_tok.bar(lvs, lens, width=0.55, color="#D9D9D9", alpha=0.55, zorder=0, label="Mean token len")
    ax_tok.set_ylabel("Mean Generated Tokens", color="#555555")
    ax_tok.tick_params(axis="y", labelcolor="#555555")
    ax_tok.grid(False)

    ax.set_zorder(ax_tok.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.plot(lvs, [r["probes"]["raw_probe"]["auroc"] for r in levels], "o-", color=COLORS["raw"], label="Raw Probe AUROC")
    ax.plot(lvs, [r["probes"]["deconf_proj"]["auroc"] for r in levels], "s-", color=COLORS["deconf"], label="Deconf Proj AUROC")
    ax.plot(lvs, [r["probes"]["surface_only"]["auroc"] for r in levels], "^:", color=COLORS["surface"], label="Surface Only AUROC")
    ax.set_title("MATH-500 Stratification by Difficulty Level")
    ax.set_xlabel("MATH-500 Difficulty Level")
    ax.set_ylabel("AUROC")
    ax.set_xticks(lvs)
    ax.set_xticklabels([f"L{lv}\n(n={r['n_questions']})" for lv, r in zip(lvs, levels)])
    ax.set_ylim(0.55, 0.95)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_tok.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", frameon=True, fontsize=7.6)

    fig.suptitle("Ablation Analysis: Partial Length Projection & Difficulty Stratification", y=1.03)
    fig.tight_layout()
    _save(fig, out_dir, "fig5_ablations")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate core PDF/PNG figures from result JSONs.")
    p.add_argument("--probe-results", type=Path, default=Path("data/probe_results.json"))
    p.add_argument("--conformal-results", type=Path, default=Path("data/conformal_results.json"))
    p.add_argument("--ablation-results", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("figures"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _apply_style()

    probe_res = json.loads(args.probe_results.read_text(encoding="utf-8"))
    conf_res = json.loads(args.conformal_results.read_text(encoding="utf-8"))
    ablation_res = None
    if args.ablation_results is not None and args.ablation_results.exists():
        ablation_res = json.loads(args.ablation_results.read_text(encoding="utf-8"))

    make_fig1_confounding(probe_res, args.out_dir)
    make_fig2_calibration(probe_res, args.out_dir)
    make_fig3_pareto(conf_res, args.out_dir)
    make_fig4_risk(conf_res, args.out_dir, ablation_res=ablation_res)
    if ablation_res is not None:
        make_fig5_ablations(ablation_res, args.out_dir)
        print(f"Generated 5 figures (PDF + PNG) -> {args.out_dir}")
    else:
        print(f"Generated 4 figures (PDF + PNG) -> {args.out_dir}")


if __name__ == "__main__":
    main()
