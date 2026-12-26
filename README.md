# Response Length in LLM Early Stopping: Shortcut or Useful Signal?

Empirical study and reproducible pipeline examining the role of response length in intermediate-layer linear probes for risk-controlled Self-Consistency early stopping under domain shift (`GSM8K` -> `MATH-500`).

## Overview

- **Model**: `Qwen/Qwen2.5-3B-Instruct`
- **Data**: 1,000 `GSM8K` questions (in-distribution) and 500 `MATH-500` questions (out-of-distribution), `N = 16` independent Chain-of-Thought trajectories per question (mean length `333.8` tokens on GSM8K vs. `648.9` tokens on MATH-500, `1.94x` shift).
- **Split protocol**: Strictly isolated by question ID (`400 train / 300 cal / 300 test` on GSM8K; full `500` MATH-500 as OOD test, plus `50`-question target-domain recalibration experiments).
- **Representations**: Hidden states extracted across layers `[8, 17, 26, 31, 35]` at 3 anchors (`pre_box`, `answer_end`, `mean_pool`). Best 5-fold GroupKFold CV combination: `L26 / mean_pool` (CV AUROC `0.876`).

## Key Findings

1. **Dual role of response length.** Hard orthogonal removal of the length subspace (`deconf_proj`, `gamma = 1`) slightly improves length-matched AUROC (correct/wrong pairs within `<= 10` tokens: `0.855 -> 0.866` ID, `0.792 -> 0.800` OOD; random rank-1 control `+0.000`). However, on the full MATH-500 set, it drops overall AUROC (`0.863 -> 0.772`), worsens calibration error (`ECE 0.033 -> 0.181`), and lowers `alpha = 0.02` early-stopping accuracy (`0.732 -> 0.706`, excess error `0.016 -> 0.060`). Level 1–5 stratification shows why: hard removal improves ECE on Levels 1–3 (`0.083/0.077/0.113 -> 0.055/0.067/0.073`) while inducing severe overconfidence on Levels 4–5 (`ECE 0.223 / 0.417` vs. `0.050 / 0.093`), because length also signals model struggle on hard problems.
2. **Partial damping balances shortcut removal and calibration.** Using a damping factor `gamma in [0.25, 0.50]` preserves overall OOD AUROC (`mean_pool`: `0.863 -> 0.858`; `pre_box`: `0.855 -> 0.849`), reduces `pre_box` OOD ECE by 41% (`0.041 -> 0.024`), and lowers `mean_pool` `alpha = 0.02` zero-shot OOD excess error from `0.060` to `0.020` (`31.4%` token savings).
3. **Conformal Risk Control under shift.** Feature-level deconfounding alone does not guarantee risk validity under domain shift. Recalibrating the stopping threshold on 50 target-domain questions restores excess error below `alpha` across tested risk levels without modifying model or probe weights. In mid-budget MATH-500 regimes, pure vote-agreement early stopping (ESC) remains more robust than source-only probes.

## Summary Results

### Probe Performance (`L26 / mean_pool`)

| Method | ID AUROC | ID Len-Matched | ID ECE | OOD AUROC | OOD Len-Matched | OOD ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `length_only` | 0.706 | 0.530 | 0.055 | 0.779 | 0.509 | 0.201 |
| `surface_only` | 0.859 | 0.806 | 0.025 | 0.865 | 0.726 | 0.020 |
| `raw_probe` (`gamma=0`) | 0.879 | 0.855 | 0.021 | 0.863 | 0.792 | 0.033 |
| `deconf_proj` (`gamma=1`) | 0.845 | 0.866 | 0.034 | 0.772 | 0.800 | 0.181 |
| `deconf_reweight` | 0.865 | 0.857 | 0.139 | 0.829 | 0.800 | 0.086 |
| `random_proj_control` | 0.879 | 0.855 | 0.022 | 0.863 | 0.792 | 0.032 |

### Conformal Early Stopping (Excess Error / Token Savings vs. `N = 16`)

ID columns show mean +/- std over 20 random `300/300` GSM8K splits; OOD columns show zero-shot transfer to MATH-500 (plus 50-question target recalibration over 10 repeats).

| Policy | `alpha=0.01` ID | `alpha=0.01` OOD | `alpha=0.02` ID | `alpha=0.02` OOD | `alpha=0.05` ID | `alpha=0.05` OOD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ESC (Agreement) | .006+/-.006 (71.8%) | .002 (47.9%) | .017+/-.009 (81.1%) | .002 (47.9%) | .023+/-.004 (83.9%) | .046 (74.8%) |
| `raw_probe` (`gamma=0`) | .010+/-.008 (54.3%) | .010 (19.1%) | .018+/-.009 (70.0%) | .016 (27.5%) | .044+/-.014 (88.7%) | .094 (89.1%) |
| Partial damping (`gamma=0.50`) | .010+/-.008 (54.6%) | .014 (23.8%) | .019+/-.009 (70.2%) | .020 (31.4%) | .045+/-.014 (88.8%) | .094 (90.5%) |
| `deconf_proj` (`gamma=1`) | .010+/-.008 (54.3%) | .036 (42.1%) | .017+/-.011 (66.0%) | .060 (62.6%) | .041+/-.013 (86.6%) | .104 (92.7%) |
| `deconf_fused` | .010+/-.007 (69.9%) | .030 (50.0%) | .018+/-.010 (76.6%) | .060 (66.0%) | .052+/-.015 (91.0%) | .112 (93.7%) |
| `raw_probe` + 50 recal | -- | .000+/-.000 (0.0%) | -- | .017+/-.016 (24.8%) | -- | .028+/-.020 (34.0%) |
| Partial damping + 50 recal | -- | .000+/-.000 (0.0%) | -- | .017+/-.015 (25.8%) | -- | .029+/-.021 (35.1%) |
| `deconf_proj` + 50 recal | -- | .000+/-.000 (0.0%) | -- | .011+/-.012 (20.7%) | -- | .020+/-.017 (33.2%) |
| `deconf_fused` + 50 recal | -- | .000+/-.000 (0.0%) | -- | .016+/-.013 (41.1%) | -- | .035+/-.020 (52.4%) |

## Figures

| Length Confounding Diagnostic | Calibration & Reliability |
| :---: | :---: |
| ![Confounding Diagnostic](figures/fig1_confounding_diagnostic.png) | ![Calibration](figures/fig2_calibration.png) |

| Accuracy vs. Token Cost Pareto Frontier | Conformal Risk Control (ID & OOD) |
| :---: | :---: |
| ![Pareto Frontier](figures/fig3_pareto_frontier.png) | ![Conformal Risk](figures/fig4_conformal_risk.png) |

### Ablations (Partial Damping & MATH-500 Difficulty Stratification)

![Ablations](figures/fig5_ablations.png)

## Repository Layout

```text
length-early-stopping/
├── data/                     # Summary JSON results & grading spot-check log
│   ├── probe_results.json
│   ├── conformal_results.json
│   ├── ablation_results.json
│   └── grading_spotcheck.md
├── figures/                  # Experiment figures (PDF & PNG)
├── scripts/                  # Pipeline scripts (generation, probing, CRC, ablations)
│   ├── common/               # Math grader, schema, probes, and conformal helpers
│   ├── 01_generate_trajectories.py
│   ├── 02_check_pilot.py
│   ├── 03_spotcheck_grading.py
│   ├── 04_extract_hidden_states.py
│   ├── 05_train_probes_and_deconfound.py
│   ├── 06_conformal_eval_and_ood.py
│   ├── 07_make_figures.py
│   ├── 08_run_ablations.py
│   └── run_cloud_gpu.sh
├── tests/
│   └── test_pipeline_offline.py
├── requirements-gpu.txt
├── requirements-local.txt
└── LICENSE
```

## Quickstart

### 1. Local CPU Environment & Offline Tests

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-local.txt
.venv/bin/pytest -v tests/test_pipeline_offline.py
```

### 2. GPU Trajectory Sampling & Hidden-State Extraction

Large trajectory and hidden-state caches (`data/*.jsonl`, `data/*.npz`) are gitignored. To regenerate them on a GPU machine:

```bash
pip install -r requirements-gpu.txt
bash scripts/run_cloud_gpu.sh --pilot   # 50-question sanity check
bash scripts/run_cloud_gpu.sh --full    # Full GSM8K + MATH-500 run
```

### 3. Re-run Analysis, CRC Evaluation, Ablations & Figures

```bash
.venv/bin/python scripts/05_train_probes_and_deconfound.py
.venv/bin/python scripts/06_conformal_eval_and_ood.py
.venv/bin/python scripts/07_make_figures.py
.venv/bin/python scripts/08_run_ablations.py
```

## License

Released under the [MIT License](LICENSE).

## Contact

kevinpan998@gmail.com
