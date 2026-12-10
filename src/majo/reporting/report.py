"""Automated English Markdown evaluation report generator.

CLI entrypoint:
    python -m majo.reporting.report --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from majo.config import ExperimentConfig, load_config

logger = logging.getLogger(__name__)

METHOD_ORDER = ["tfidf", "embeddings", "llm_judge"]
METHOD_DISPLAY = {
    "tfidf": "TF-IDF + Logistic Regression",
    "embeddings": "Frozen Embeddings + Logistic Regression",
    "llm_judge": "LLM-as-a-Judge (Fixed Rubric)",
}
METHOD_SHORT = {
    "tfidf": "TF-IDF + LR",
    "embeddings": "Embeddings + LR",
    "llm_judge": "LLM Judge",
}
REGIME_ORDER = ["unseen_conversations", "lofo_tutor_families"]
REGIME_DISPLAY = {
    "unseen_conversations": "Unseen Conversations (5-Fold Group CV)",
    "lofo_tutor_families": "LOFO (Held-Out Tutor Families)",
}
TASK_ORDER = ["revealing_answer", "providing_guidance"]
TASK_DISPLAY = {
    "revealing_answer": "Revealing the Answer (Binary)",
    "providing_guidance": "Providing Guidance (3-Class Ordinal)",
}


def _fmt_float(val: Any, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "—"
    if np.isnan(f):
        return "—"
    return f"{f:.{digits}f}"


def _fmt_pct(val: Any, digits: int = 1) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "—"
    if np.isnan(f):
        return "—"
    return f"{100.0 * f:.{digits}f}%"


def _fmt_ci(point: Any, low: Any, high: Any, digits: int = 3) -> str:
    p = _fmt_float(point, digits)
    lo = _fmt_float(low, digits)
    hi = _fmt_float(high, digits)
    if p == "—":
        return "—"
    if lo == "—" or hi == "—":
        return p
    return f"{p} [{lo}, {hi}]"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_No records available._"
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows]
    return "\n".join([header_line, sep_line, *body])


def _rel_figure_link(report_path: Path, fig_path: Path) -> str:
    rel = os.path.relpath(fig_path.resolve(), start=report_path.resolve().parent)
    return Path(rel).as_posix()


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def generate_report(config: ExperimentConfig) -> Path:
    """Build the English Markdown evaluation report from evaluation and figure artifacts."""
    eval_dir = Path(config.paths.evaluation_dir)
    fig_dir = Path(config.paths.figures_dir)
    pred_dir = Path(config.paths.predictions_dir)
    report_path = Path(config.paths.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_df = pd.read_parquet(config.processed_dataset_path)
    overall_df = pd.read_csv(eval_dir / "overall_metrics.csv")
    per_class_df = pd.read_csv(eval_dir / "per_class_metrics.csv")
    per_family_df = pd.read_csv(eval_dir / "per_family_metrics.csv")
    bootstrap_df = pd.read_csv(eval_dir / "bootstrap_cis.csv")
    paired_df = pd.read_csv(eval_dir / "paired_comparisons.csv")
    examples_df = pd.read_csv(eval_dir / "error_examples.csv")

    with open(eval_dir / "calibration_metrics.json", encoding="utf-8") as f:
        calibration_data = json.load(f)
    with open(eval_dir / "error_analysis_summary.json", encoding="utf-8") as f:
        error_summary = json.load(f)

    judge_stats = _load_optional_json(pred_dir / "llm_judge_run_stats.json")

    boot_f1 = bootstrap_df[bootstrap_df["metric"] == "macro_f1"].set_index(
        ["method", "regime", "task"]
    )
    overall_idx = overall_df.set_index(["method", "regime", "task"])

    n_rows = int(len(dataset_df))
    n_convs = int(dataset_df["conversation_id"].nunique())
    n_tutors = int(dataset_df["tutor_id"].nunique())
    n_families = int(dataset_df["tutor_family"].nunique())
    n_boot = (
        int(bootstrap_df["n_bootstrap"].iloc[0])
        if not bootstrap_df.empty and "n_bootstrap" in bootstrap_df.columns
        else config.n_bootstrap
    )

    sections: list[str] = []

    # Title & Metadata
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sections.append(
        "\n".join(
            [
                "# Automatic Evaluation of AI Tutor Pedagogical Behaviors on MRBench",
                "",
                f"_Generated automatically on {timestamp} from saved evaluation artifacts._",
                "",
                "**Study Objective:** Compare three automatic classification paradigms — "
                "(1) TF-IDF + Logistic Regression, (2) Frozen Semantic Embeddings + Logistic Regression, "
                "and (3) Fixed-Rubric LLM-as-a-Judge — on two independent pedagogical dimensions "
                "(**Revealing the Answer** and **Providing Guidance**), evaluating both agreement with "
                "human annotations and generalization across unseen conversations and held-out AI tutor families.",
            ]
        )
    )

    # 1. Executive Summary
    exec_bullets: list[str] = []
    for task in TASK_ORDER:
        t_lofo = overall_df[
            (overall_df["task"] == task) & (overall_df["regime"] == "lofo_tutor_families")
        ]
        if not t_lofo.empty:
            best_row = t_lofo.sort_values("macro_f1", ascending=False).iloc[0]
            best_m = str(best_row["method"])
            key = (best_m, "lofo_tutor_families", task)
            ci_str = (
                _fmt_ci(
                    best_row["macro_f1"],
                    boot_f1.loc[key, "ci_low"],
                    boot_f1.loc[key, "ci_high"],
                )
                if key in boot_f1.index
                else _fmt_float(best_row["macro_f1"])
            )
            exec_bullets.append(
                f"- **{TASK_DISPLAY[task]} (LOFO):** Best-performing method is "
                f"**{METHOD_DISPLAY.get(best_m, best_m)}** with Macro-F1 = **{ci_str}** "
                f"(Accuracy = {_fmt_float(best_row['accuracy'])}, "
                f"Cohen's $\\kappa$ = {_fmt_float(best_row['cohen_kappa'])}"
                + (
                    f", QWK = {_fmt_float(best_row['qwk'])}"
                    if task == "providing_guidance"
                    else ""
                )
                + ")."
            )

        # Generalization shift for supervised models
        shifts: list[str] = []
        for m in ["tfidf", "embeddings"]:
            k_unseen = (m, "unseen_conversations", task)
            k_lofo = (m, "lofo_tutor_families", task)
            if k_unseen in overall_idx.index and k_lofo in overall_idx.index:
                diff = float(overall_idx.loc[k_lofo, "macro_f1"]) - float(
                    overall_idx.loc[k_unseen, "macro_f1"]
                )
                shifts.append(f"{METHOD_SHORT[m]}: {diff:+.3f}")
        if shifts:
            exec_bullets.append(
                f"- **Cross-Family Generalization Shift ({TASK_DISPLAY[task]}, LOFO minus Unseen Conversations):** "
                + ", ".join(shifts)
                + "."
            )

    sig_pairs = (
        paired_df[paired_df["significant_95"].astype(bool)]
        if not paired_df.empty
        else pd.DataFrame()
    )
    if not sig_pairs.empty:
        sig_notes = [
            f"{row['comparison']} on {row['task']} ({row['regime']}): "
            f"Δ={float(row['delta']):+.3f} (p={float(row['p_value']):.3f})"
            for _, row in sig_pairs.head(4).iterrows()
        ]
        exec_bullets.append(
            "- **Statistically Significant Paired Differences (95% clustered bootstrap):** "
            + "; ".join(sig_notes)
            + "."
        )
    else:
        exec_bullets.append(
            "- **Paired Significance:** Under 95% conversation-clustered bootstrap CIs, "
            "no pairwise Macro-F1 differences reached two-sided significance at $\\alpha = 0.05$."
        )

    cooc_info = error_summary.get("dataset_cooccurrence", {})
    exec_bullets.append(
        f"- **Dual-Behavior Co-Occurrence:** In MRBench, **{cooc_info.get('dual_behavior_count', 0)}** "
        f"of {n_rows} responses ({_fmt_pct(cooc_info.get('dual_behavior_share', 0.0))}) simultaneously "
        "reveal the answer (`Yes`) and provide partial or full guidance (`To some extent` / `Yes`), "
        "confirming why both dimensions must be modeled independently."
    )

    sections.append("## 1. Executive Summary\n\n" + "\n".join(exec_bullets))

    # 2. Dataset & Label Distribution
    tutor_counts = (
        dataset_df.groupby(["tutor_family", "tutor_id"], sort=True)
        .size()
        .reset_index(name="n_responses")
    )
    tutor_rows = [
        [str(r["tutor_family"]), str(r["tutor_id"]), str(int(r["n_responses"]))]
        for _, r in tutor_counts.iterrows()
    ]

    raw_counts = dataset_df["revealing_answer_raw"].value_counts(dropna=False)
    raw_rows = [
        [str(lbl), str(int(cnt)), _fmt_pct(cnt / n_rows)]
        for lbl, cnt in raw_counts.items()
    ]

    rev_counts = dataset_df["revealing_answer"].value_counts(dropna=False)
    rev_rows = [
        [str(lbl), str(int(cnt)), _fmt_pct(cnt / n_rows)]
        for lbl, cnt in rev_counts.items()
    ]

    guid_counts = dataset_df["providing_guidance"].value_counts(dropna=False)
    guid_rows = [
        [str(lbl), str(int(cnt)), _fmt_pct(cnt / n_rows)]
        for lbl, cnt in guid_counts.items()
    ]

    cooc_cells = cooc_info.get("cells", [])
    cooc_rows = [
        [
            str(c["revealing_answer"]),
            str(c["providing_guidance"]),
            str(int(c["count"])),
            _fmt_pct(c["share"]),
            "Yes (Dual Behavior)" if c["is_dual_behavior"] else "No",
        ]
        for c in sorted(
            cooc_cells, key=lambda x: (str(x["revealing_answer"]), str(x["providing_guidance"]))
        )
    ]

    excluded_str = ", ".join(config.excluded_tutors)
    sections.append(
        "\n".join(
            [
                "## 2. Dataset & Label Distribution",
                "",
                f"The processed MRBench dataset contains **{n_rows} usable AI tutor responses** across "
                f"**{n_convs} mathematical tutoring conversations**, spanning **{n_tutors} AI tutors** grouped "
                f"into **{n_families} model families** (grouping `Llama318B` and `Llama31405B` together under "
                f"`meta` to prevent cross-size family leakage). Human tutor baselines ({excluded_str}) are excluded "
                "from all training and evaluation splits.",
                "",
                "### Tutor & Model Family Composition",
                "",
                _md_table(["Tutor Family", "Tutor ID", "Responses"], tutor_rows),
                "",
                "### Target Dimension Distributions",
                "",
                "**Revealing the Answer — Raw Subtypes (Preserved for Error Analysis):**",
                "",
                _md_table(["Raw Annotation", "Count", "Share"], raw_rows),
                "",
                "**Revealing the Answer — Binary Target (`Yes` merges correct and incorrect revelations):**",
                "",
                _md_table(["Label", "Count", "Share"], rev_rows),
                "",
                "**Providing Guidance — 3-Class Ordinal Target:**",
                "",
                _md_table(["Label", "Count", "Share"], guid_rows),
                "",
                "### Co-Occurrence of Revealing the Answer and Providing Guidance",
                "",
                "A tutor response can simultaneously reveal the solution and offer pedagogical scaffolding. "
                "The empirical joint distribution below quantifies these co-occurring behaviors:",
                "",
                _md_table(
                    ["Revealing Answer", "Providing Guidance", "Count", "Share", "Dual Behavior?"],
                    cooc_rows,
                ),
            ]
        )
    )

    # 3. Experimental Protocol
    sections.append(
        "\n".join(
            [
                "## 3. Experimental Protocol & Methodological Guarantees",
                "",
                "Three modeling paradigms are evaluated under identical splits and prediction schemas:",
                "",
                f"1. **TF-IDF + Logistic Regression (`tfidf`):** Lexical bag-of-n-grams baseline with "
                f"`input_mode={config.input_mode}`.",
                f"2. **Frozen Semantic Embeddings + Logistic Regression (`embeddings`):** Pretrained "
                f"representation model `{config.hf_embedding_model}` (backend: `{config.embedding_backend}`), "
                "strictly **without fine-tuning**, paired with L2-normalized features, standardization, and "
                "regularized logistic regression.",
                f"3. **Fixed-Rubric LLM-as-a-Judge (`llm_judge`):** Zero-shot structured rubric evaluation using "
                f"`{config.hf_judge_model}` (provider: `{config.hf_provider}`, temperature `{config.judge_temperature}`), "
                "selected intentionally outside all seven MRBench tutor families to mitigate self-preference bias.",
                "",
                "### Leakage Prevention & Uncertainty Protocol",
                "",
                f"- **Unseen Conversations (`unseen_conversations`):** {config.n_conv_folds}-fold cross-validation "
                "grouped strictly by `conversation_id`, ensuring zero conversation overlap between train and test folds.",
                "- **Leave-One-Family-Out (`lofo_tutor_families`):** 6-fold evaluation holding out one entire "
                "AI tutor family at a time (including both `Llama318B` and `Llama31405B` together for `meta`). "
                "For supervised classifiers, the held-out tutor family is strictly excluded from training, "
                f"TF-IDF vocabulary fitting, feature scaling, and inner {config.n_inner_folds}-fold "
                "conversation-grouped hyperparameter tuning.",
                f"- **Clustered Uncertainty Quantification:** All 95% confidence intervals and paired method "
                f"comparisons use **conversation-clustered bootstrap resampling** ({n_boot} replicates, "
                f"seed={config.seed}), resampling entire `conversation_id` clusters with replacement rather "
                "than individual rows to account for within-conversation correlation across the seven tutors.",
            ]
        )
    )

    # 4. Main Results & Uncertainty
    main_rows: list[list[str]] = []
    for task in TASK_ORDER:
        for regime in REGIME_ORDER:
            for method in METHOD_ORDER:
                key = (method, regime, task)
                if key not in overall_idx.index:
                    continue
                row = overall_idx.loc[key]
                f1_ci = (
                    _fmt_ci(row["macro_f1"], boot_f1.loc[key, "ci_low"], boot_f1.loc[key, "ci_high"])
                    if key in boot_f1.index
                    else _fmt_float(row["macro_f1"])
                )
                main_rows.append(
                    [
                        TASK_DISPLAY.get(task, task),
                        REGIME_DISPLAY.get(regime, regime),
                        METHOD_SHORT.get(method, method),
                        f1_ci,
                        _fmt_float(row["accuracy"]),
                        _fmt_float(row["cohen_kappa"]),
                        _fmt_float(row["qwk"]) if task == "providing_guidance" else "—",
                        _fmt_float(row["brier_score"]),
                        _fmt_float(row["ece"]),
                    ]
                )

    drop_rows: list[list[str]] = []
    for task in TASK_ORDER:
        for method in METHOD_ORDER:
            k_u = (method, "unseen_conversations", task)
            k_l = (method, "lofo_tutor_families", task)
            if k_u in overall_idx.index and k_l in overall_idx.index:
                u_f1 = float(overall_idx.loc[k_u, "macro_f1"])
                l_f1 = float(overall_idx.loc[k_l, "macro_f1"])
                drop_rows.append(
                    [
                        TASK_DISPLAY.get(task, task),
                        METHOD_SHORT.get(method, method),
                        _fmt_float(u_f1),
                        _fmt_float(l_f1),
                        f"{l_f1 - u_f1:+.3f}",
                    ]
                )

    paired_rows: list[list[str]] = []
    if not paired_df.empty:
        for _, r in paired_df.iterrows():
            paired_rows.append(
                [
                    TASK_DISPLAY.get(str(r["task"]), str(r["task"])),
                    REGIME_DISPLAY.get(str(r["regime"]), str(r["regime"])),
                    str(r["comparison"]),
                    _fmt_float(r["score_a"]),
                    _fmt_float(r["score_b"]),
                    f"{float(r['delta']):+.3f}",
                    f"[{_fmt_float(r['ci_low'])}, {_fmt_float(r['ci_high'])}]",
                    _fmt_float(r["p_value"]),
                    "Yes" if bool(r["significant_95"]) else "No",
                ]
            )

    fig_main = fig_dir / "macro_f1_comparison.png"
    main_fig_md = (
        f"![Macro-F1 Comparison with 95% Clustered Bootstrap CIs]({_rel_figure_link(report_path, fig_main)})"
        if fig_main.exists()
        else "_Figure `macro_f1_comparison.png` not generated._"
    )

    sections.append(
        "\n".join(
            [
                "## 4. Main Results & Uncertainty",
                "",
                "### Overall Performance with 95% Conversation-Clustered Bootstrap CIs",
                "",
                _md_table(
                    [
                        "Task",
                        "Regime",
                        "Method",
                        "Macro-F1 [95% CI]",
                        "Accuracy",
                        "Cohen's κ",
                        "QWK",
                        "Brier",
                        "ECE",
                    ],
                    main_rows,
                ),
                "",
                main_fig_md,
                "",
                "### Generalization Shift: Unseen Conversations vs. Held-Out Tutor Families (LOFO)",
                "",
                _md_table(
                    ["Task", "Method", "Unseen Conv Macro-F1", "LOFO Macro-F1", "Δ (LOFO − Unseen)"],
                    drop_rows,
                ),
                "",
                "### Paired Conversation-Clustered Bootstrap Comparisons (Macro-F1)",
                "",
                _md_table(
                    [
                        "Task",
                        "Regime",
                        "Comparison (A vs B)",
                        "Score A",
                        "Score B",
                        "Δ (A − B)",
                        "95% CI",
                        "Two-Sided p",
                        "Sig. (95%)",
                    ],
                    paired_rows,
                ),
            ]
        )
    )

    # 5. Per-Class & Per-Family Generalization Analysis
    per_class_lofo = per_class_df[per_class_df["regime"] == "lofo_tutor_families"]
    if per_class_lofo.empty:
        per_class_lofo = per_class_df

    pc_rows = [
        [
            TASK_DISPLAY.get(str(r["task"]), str(r["task"])),
            METHOD_SHORT.get(str(r["method"]), str(r["method"])),
            str(r["label"]),
            _fmt_float(r["precision"]),
            _fmt_float(r["recall"]),
            _fmt_float(r["f1"]),
            str(int(r["support"])),
            str(int(r["pred_count"])),
        ]
        for _, r in per_class_lofo.sort_values(["task", "method", "label"]).iterrows()
    ]

    pf_lofo = per_family_df[per_family_df["regime"] == "lofo_tutor_families"]
    if pf_lofo.empty:
        pf_lofo = per_family_df

    pf_tables: list[str] = []
    for task in TASK_ORDER:
        sub = pf_lofo[pf_lofo["task"] == task]
        if sub.empty:
            continue
        piv = sub.pivot_table(
            index="tutor_family", columns="method", values="macro_f1", aggfunc="mean"
        )
        cols = [m for m in METHOD_ORDER if m in piv.columns]
        rows_pf = []
        for fam in sorted(piv.index.tolist()):
            row_vals = [str(fam)] + [_fmt_float(piv.loc[fam, c]) for c in cols]
            rows_pf.append(row_vals)
        pf_tables.append(f"**{TASK_DISPLAY.get(task, task)} — LOFO Macro-F1 by Held-Out Family:**\n")
        pf_tables.append(
            _md_table(["Held-Out Family"] + [METHOD_SHORT.get(c, c) for c in cols], rows_pf)
        )
        pf_tables.append("")

    fig_heat = fig_dir / "lofo_family_heatmap.png"
    fig_cm = fig_dir / "confusion_matrices.png"
    heat_md = (
        f"![LOFO Per-Family Macro-F1 Heatmap]({_rel_figure_link(report_path, fig_heat)})"
        if fig_heat.exists()
        else "_Figure `lofo_family_heatmap.png` not generated._"
    )
    cm_md = (
        f"![LOFO Confusion Matrices]({_rel_figure_link(report_path, fig_cm)})"
        if fig_cm.exists()
        else "_Figure `confusion_matrices.png` not generated._"
    )

    sections.append(
        "\n".join(
            [
                "## 5. Per-Class & Per-Family Generalization Analysis",
                "",
                "### Per-Class Performance (LOFO Regime)",
                "",
                _md_table(
                    ["Task", "Method", "Class", "Precision", "Recall", "F1", "Support", "Pred Count"],
                    pc_rows,
                ),
                "",
                "### Held-Out Tutor Family Generalization (LOFO)",
                "",
                *pf_tables,
                heat_md,
                "",
                cm_md,
            ]
        )
    )

    # 6. Calibration & Reliability Conditions
    cal_entries = calibration_data.get("entries", [])
    cal_rows: list[list[str]] = []
    for e in cal_entries:
        tiers = e.get("reliability_tiers", {})
        hi = tiers.get("high_confidence_ge_0_80", {})
        md = tiers.get("medium_confidence_0_60_to_0_80", {})
        lo = tiers.get("low_confidence_lt_0_60", {})
        cal_rows.append(
            [
                TASK_DISPLAY.get(e["task"], e["task"]),
                REGIME_DISPLAY.get(e["regime"], e["regime"]),
                METHOD_SHORT.get(e["method"], e["method"]),
                _fmt_float(e["brier_score"]),
                _fmt_float(e["ece"]),
                f"{_fmt_float(hi.get('accuracy'))} ({_fmt_pct(hi.get('fraction'))})",
                f"{_fmt_float(md.get('accuracy'))} ({_fmt_pct(md.get('fraction'))})",
                f"{_fmt_float(lo.get('accuracy'))} ({_fmt_pct(lo.get('fraction'))})",
            ]
        )

    fig_cal = fig_dir / "calibration_reliability.png"
    cal_fig_md = (
        f"![Probability Calibration Reliability Curves]({_rel_figure_link(report_path, fig_cal)})"
        if fig_cal.exists()
        else "_Figure `calibration_reliability.png` not generated._"
    )

    judge_diag_lines: list[str] = []
    if judge_stats:
        judge_diag_lines = [
            "",
            "### LLM-as-a-Judge Operational Diagnostics",
            "",
            f"- **Model:** `{judge_stats.get('model', config.hf_judge_model)}`",
            f"- **Prompt Hash:** `{judge_stats.get('prompt_hash', 'N/A')}`",
            f"- **Total Rows Evaluated:** {judge_stats.get('total_rows', 'N/A')} "
            f"(Cache hits: {judge_stats.get('cached_hits', judge_stats.get('cache_hits', 'N/A'))}, "
            f"API calls: {judge_stats.get('api_calls_logical', judge_stats.get('api_calls', 'N/A'))})",
            f"- **Parse Failure Rate:** {_fmt_pct(judge_stats.get('parse_failure_rate', 0.0))}",
        ]

    sections.append(
        "\n".join(
            [
                "## 6. Calibration & Reliability Conditions",
                "",
                "For probabilistic supervised classifiers (`tfidf` and `embeddings`), calibration quality "
                "indicates whether predicted confidence probabilities can be trusted to filter reliable "
                "annotations from ambiguous cases needing human review. Lower Brier score and Expected "
                "Calibration Error (ECE) denote better probability calibration.",
                "",
                _md_table(
                    [
                        "Task",
                        "Regime",
                        "Method",
                        "Brier Score",
                        "ECE",
                        "Acc @ Conf ≥ 0.80 (Share)",
                        "Acc @ 0.60–0.80 (Share)",
                        "Acc @ Conf < 0.60 (Share)",
                    ],
                    cal_rows,
                ),
                "",
                cal_fig_md,
                *judge_diag_lines,
            ]
        )
    )

    # 7. Frequent Error Analysis
    conf_pairs = [
        c for c in error_summary.get("confusion_pairs", []) if c["regime"] == "lofo_tutor_families"
    ]
    if not conf_pairs:
        conf_pairs = error_summary.get("confusion_pairs", [])
    conf_pairs_sorted = sorted(conf_pairs, key=lambda x: (-x["count"], x["task"], x["method"]))[:12]
    conf_rows = [
        [
            TASK_DISPLAY.get(c["task"], c["task"]),
            METHOD_SHORT.get(c["method"], c["method"]),
            f"`{c['y_true']}` → `{c['y_pred']}`",
            str(int(c["count"])),
            _fmt_pct(c["share_of_errors"]),
            _fmt_pct(c["share_of_total"]),
        ]
        for c in conf_pairs_sorted
    ]

    subtype_recs = [
        r
        for r in error_summary.get("error_by_revealing_subtype", [])
        if r["regime"] == "lofo_tutor_families" and r["task"] == "revealing_answer"
    ]
    if not subtype_recs:
        subtype_recs = [
            r
            for r in error_summary.get("error_by_revealing_subtype", [])
            if r["task"] == "revealing_answer"
        ]
    subtype_rows = [
        [
            METHOD_SHORT.get(r["method"], r["method"]),
            str(r["revealing_answer_raw"]),
            str(int(r["n_rows"])),
            str(int(r["n_errors"])),
            _fmt_pct(r["error_rate"]),
        ]
        for r in sorted(subtype_recs, key=lambda x: (x["method"], x["revealing_answer_raw"]))
    ]

    dual_recs = [
        r
        for r in error_summary.get("dual_behavior_comparison", [])
        if r["regime"] == "lofo_tutor_families"
    ]
    if not dual_recs:
        dual_recs = error_summary.get("dual_behavior_comparison", [])
    dual_rows = [
        [
            TASK_DISPLAY.get(r["task"], r["task"]),
            METHOD_SHORT.get(r["method"], r["method"]),
            f"{_fmt_pct(r['dual_error_rate'])} (n={r['dual_n_rows']})",
            f"{_fmt_pct(r['non_dual_error_rate'])} (n={r['non_dual_n_rows']})",
            f"{100.0 * float(r['error_rate_gap']):+.1f} pp"
            if r.get("error_rate_gap") is not None and not np.isnan(float(r["error_rate_gap"]))
            else "—",
        ]
        for r in dual_recs
    ]

    fig_cooc = fig_dir / "cooccurrence_errors.png"
    cooc_fig_md = (
        f"![Co-Occurrence Error Rates]({_rel_figure_link(report_path, fig_cooc)})"
        if fig_cooc.exists()
        else "_Figure `cooccurrence_errors.png` not generated._"
    )

    ex_lofo = examples_df[examples_df["regime"] == "lofo_tutor_families"] if not examples_df.empty else examples_df
    if ex_lofo.empty:
        ex_lofo = examples_df
    ex_sample = ex_lofo.head(8)
    ex_rows = [
        [
            str(r["error_type"]),
            str(r["task"]),
            str(r["method"]),
            f"{r['tutor_id']} ({r['tutor_family']})",
            str(r["y_true"]),
            str(r["y_pred"]),
            _fmt_float(r["confidence"], 2),
            str(r["tutor_response_snippet"])[:110],
        ]
        for _, r in ex_sample.iterrows()
    ]

    sections.append(
        "\n".join(
            [
                "## 7. Frequent Error Analysis",
                "",
                "### Most Frequent Confusion Pairs (LOFO)",
                "",
                _md_table(
                    ["Task", "Method", "Confusion (True → Pred)", "Count", "% of Errors", "% of Total"],
                    conf_rows,
                ),
                "",
                "### Error Rates by `revealing_answer` Subtype (Correct vs. Incorrect Revealed Answers)",
                "",
                "Because the binary `revealing_answer` label merges both correct and incorrect revealed "
                "solutions into `Yes`, slicing errors by the raw MRBench subtype diagnoses whether "
                "models disproportionately miss erroneous answer revelations:",
                "",
                _md_table(
                    ["Method", "Raw Subtype", "Rows", "Errors", "Error Rate"],
                    subtype_rows,
                ),
                "",
                "### Co-Occurrence Analysis: Revealing the Answer × Providing Guidance",
                "",
                "Responses that **simultaneously reveal the answer and provide guidance** represent a "
                "critical stress test for independent dimension classification:",
                "",
                _md_table(
                    [
                        "Task",
                        "Method",
                        "Dual-Behavior Error Rate",
                        "Non-Dual Error Rate",
                        "Gap (Dual − Non-Dual)",
                    ],
                    dual_rows,
                ),
                "",
                cooc_fig_md,
                "",
                "### Illustrative High-Confidence Errors & Cross-Method Disagreements",
                "",
                _md_table(
                    ["Type", "Task", "Method", "Tutor (Family)", "True", "Pred", "Conf", "Response Snippet"],
                    ex_rows,
                ),
            ]
        )
    )

    # 8. Explicit Limitations & Scope
    sections.append(
        "\n".join(
            [
                "## 8. Limitations & Scope",
                "",
                "Findings from this benchmark must be interpreted strictly within the methodological "
                "boundaries of the study:",
                "",
                "1. **Simulated Student Contexts:** MRBench conversations include interventions from "
                "simulated students rather than naturalistic classroom interactions. Classifier reliability "
                "on authentic student dialogue — which often includes off-topic turns, informal notation, "
                "or multi-step misconceptions — may differ.",
                "2. **English-Only Scope:** All tutoring dialogues, rubric definitions, embeddings, and "
                "evaluations in this study are in English. Applying any of these methods to **Spanish or "
                "other languages and educational settings requires dedicated domain and linguistic validation** "
                "prior to operational or research deployment.",
                "3. **Non-Normative Pedagogical Stance:** Identifying that an AI tutor reveals an answer is "
                "**not automatically interpreted as a harmful or undesirable pedagogical practice**. In many "
                "instructional contexts (e.g., worked examples, verification after struggle, or misconception "
                "repair), providing the solution alongside clear guidance may be appropriate. This study "
                "evaluates automatic detection of observable tutor behaviors rather than making normative "
                "judgments about pedagogical quality.",
                "4. **No Learning-Gain Claims or Application Deployment:** This work evaluates automatic "
                "classifiers solely as measurement instruments for future educational research on AI tutor "
                "behavior. It does not build a tutoring application and makes no claims regarding student "
                "learning gains or instructional effectiveness.",
                "5. **Corpus Size & Model Dependency:** MRBench comprises a fixed snapshot of seven AI "
                "tutors across six model families (~1,340 usable responses). Supervised LOFO generalization "
                "and zero-shot LLM-as-a-Judge performance can vary with prompt wording, judge model updates, "
                "and future tutor architectures.",
            ]
        )
    )

    report_text = "\n\n".join(sections) + "\n"
    report_path.write_text(report_text, encoding="utf-8")
    return report_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate English Markdown evaluation report from evaluation artifacts."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment.yaml",
        help="Path to experiment YAML configuration.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    args = _parse_args(argv)
    config = load_config(args.config)
    out = generate_report(config)
    logger.info("Evaluation report written to %s", out)


if __name__ == "__main__":
    main()
