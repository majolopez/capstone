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
from majo.methods.base import (
    LOFO_OVERLAP_REGIME,
    LOFO_STRICT_REGIME,
    UNSEEN_REGIME,
    prediction_path,
)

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
REGIME_ORDER = [UNSEEN_REGIME, LOFO_OVERLAP_REGIME, LOFO_STRICT_REGIME]
LOFO_REGIMES = [LOFO_OVERLAP_REGIME, LOFO_STRICT_REGIME]
REGIME_DISPLAY = {
    UNSEEN_REGIME: "Unseen Conversations (Conversation-Grouped CV)",
    LOFO_OVERLAP_REGIME: "LOFO with Conversation Overlap",
    LOFO_STRICT_REGIME: "LOFO Strict (Family × Conversation)",
}
REGIME_SHORT = {
    UNSEEN_REGIME: "Unseen Conv",
    LOFO_OVERLAP_REGIME: "LOFO overlap",
    LOFO_STRICT_REGIME: "LOFO strict",
}
SUPERVISED_METHODS = ["tfidf", "embeddings"]
# Families with fewer positive `revealing_answer` cases give unstable per-family F1.
LOW_SUPPORT_MIN_POSITIVES = 20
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


def _recorded(value: Any) -> str:
    """Render an artifact-derived value, flagging absent metadata instead of guessing a default."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "not recorded in run artifacts"
    return str(value)


def _unique_values(frames: list[pd.DataFrame], column: str) -> list[Any]:
    values: set[Any] = set()
    for frame in frames:
        if column in frame.columns:
            values.update(frame[column].dropna().unique().tolist())
    return sorted(values)


def _mean_train_sizes(summary: dict[str, Any] | None) -> dict[str, float]:
    """Mean outer-split training rows per regime from a method tuning summary."""
    if not summary or not summary.get("folds"):
        return {}
    folds_df = pd.DataFrame(summary["folds"])
    if folds_df.empty or "n_train" not in folds_df.columns:
        return {}
    return {str(k): float(v) for k, v in folds_df.groupby("regime")["n_train"].mean().items()}


def _conversation_overlap_range(
    splits: dict[str, Any] | None, dataset_df: pd.DataFrame, regime: str
) -> tuple[float, float] | None:
    """Min/max share of test conversations that also occur in training across outer splits."""
    if not splits or regime not in splits:
        return None
    conv_of = dict(
        zip(dataset_df["row_id"].astype(str), dataset_df["conversation_id"].astype(str), strict=True)
    )
    shares: list[float] = []
    for fold in splits[regime]:
        train_convs = {conv_of[str(r)] for r in fold["train_row_ids"]}
        test_convs = {conv_of[str(r)] for r in fold["test_row_ids"]}
        if test_convs:
            shares.append(len(train_convs & test_convs) / len(test_convs))
    return (min(shares), max(shares)) if shares else None


def _is_significantly_best(
    paired_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    regime: str,
    task: str,
    best_method: str,
) -> bool:
    """True only if `best_method` beats every other method with a 95%-significant paired delta."""
    others = [str(m) for m in regime_df["method"].unique() if str(m) != best_method]
    if not others:
        return False
    if paired_df.empty:
        return False
    scoped = paired_df[(paired_df["regime"] == regime) & (paired_df["task"] == task)]
    for other in others:
        pair = scoped[
            ((scoped["method_a"] == best_method) & (scoped["method_b"] == other))
            | ((scoped["method_a"] == other) & (scoped["method_b"] == best_method))
        ]
        if pair.empty:
            return False
        row = pair.iloc[0]
        delta_best = float(row["delta"]) if row["method_a"] == best_method else -float(row["delta"])
        if not (bool(row["significant_95"]) and delta_best > 0):
            return False
    return True


def _require_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Report requires saved artifact that is missing: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _validate_report_inputs(
    config: ExperimentConfig,
    pred_dir: Path,
    dataset_df: pd.DataFrame,
    eval_frames: list[pd.DataFrame],
) -> None:
    """Fail loudly if any regime shown in the report lacks a complete prediction file set."""
    regimes = set(config.regimes)
    for frame in eval_frames:
        if "regime" in frame.columns:
            regimes.update(str(r) for r in frame["regime"].dropna().unique())

    expected_rows = set(dataset_df["row_id"].astype(str))
    problems: list[str] = []
    for regime in sorted(regimes):
        for method in config.methods:
            for task in config.tasks:
                path = prediction_path(pred_dir, method, regime, task)
                if not path.exists():
                    problems.append(f"missing prediction file: {path}")
                    continue
                pred = pd.read_parquet(path, columns=["row_id", "regime"])
                if set(pred["regime"].astype(str)) != {regime}:
                    problems.append(f"{path.name}: regime column is not '{regime}'")
                if len(pred) != len(expected_rows) or set(pred["row_id"].astype(str)) != expected_rows:
                    problems.append(
                        f"{path.name}: has {len(pred)} rows, expected each of the "
                        f"{len(expected_rows)} dataset rows exactly once"
                    )
    if problems:
        raise FileNotFoundError(
            "Report inputs are inconsistent with saved prediction artifacts:\n  - "
            + "\n  - ".join(problems)
        )

    overall_regimes = (
        set(eval_frames[0]["regime"].unique()) if eval_frames and not eval_frames[0].empty else set()
    )
    absent = sorted(set(config.regimes) - overall_regimes)
    if absent:
        raise ValueError(
            f"Regimes {absent} have prediction files but no rows in overall_metrics.csv; "
            "re-run the evaluate stage."
        )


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

    judge_stats = _require_json(pred_dir / "llm_judge_run_stats.json")
    tfidf_summary = _require_json(pred_dir / "tfidf_tuning_summary.json")
    emb_summary = _require_json(pred_dir / "embeddings_tuning_summary.json")
    splits_data = _require_json(Path(config.splits_path))

    _validate_report_inputs(
        config,
        pred_dir,
        dataset_df,
        [overall_df, per_class_df, per_family_df, bootstrap_df, paired_df, examples_df],
    )

    # Every run parameter below comes from saved artifacts, never from config defaults.
    n_conv_folds = int(splits_data["metadata"]["n_conv_folds"])
    n_inner_folds = int(tfidf_summary["n_inner_folds"])
    judge_info = judge_stats
    judge_model = _recorded(judge_info.get("model"))
    judge_backend = _recorded(judge_info.get("backend"))
    judge_provider = _recorded(judge_info.get("provider"))
    judge_temperature = _recorded(judge_info.get("temperature"))
    emb_info = (emb_summary or {}).get("embedding_extraction", {})
    emb_backend = _recorded(emb_info.get("backend"))
    emb_model = _recorded(emb_info.get("model_name"))
    emb_input_mode = _recorded((emb_summary or {}).get("input_mode"))
    tfidf_input_mode = _recorded((tfidf_summary or {}).get("input_mode"))

    boot_f1 = bootstrap_df[bootstrap_df["metric"] == "macro_f1"].set_index(
        ["method", "regime", "task"]
    )
    overall_idx = overall_df.set_index(["method", "regime", "task"])

    n_rows = int(len(dataset_df))
    n_convs = int(dataset_df["conversation_id"].nunique())
    n_tutors = int(dataset_df["tutor_id"].nunique())
    n_families = int(dataset_df["tutor_family"].nunique())
    boot_counts = _unique_values([bootstrap_df, paired_df], "n_bootstrap")
    boot_seeds = _unique_values([bootstrap_df, paired_df], "seed")
    n_boot = " / ".join(str(int(v)) for v in boot_counts) if boot_counts else _recorded(None)
    boot_seed = " / ".join(str(int(v)) for v in boot_seeds) if boot_seeds else _recorded(None)
    if len(boot_counts) > 1:
        logger.warning("Inconsistent bootstrap replicate counts across artifacts: %s", boot_counts)

    train_sizes = {
        method: _mean_train_sizes(summary)
        for method, summary in (("tfidf", tfidf_summary), ("embeddings", emb_summary))
    }
    # Both supervised methods share splits, so any recorded method gives the per-regime sizes.
    mean_train = next((s for s in train_sizes.values() if s), {})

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
        for regime in REGIME_ORDER:
            t_reg = overall_df[(overall_df["task"] == task) & (overall_df["regime"] == regime)]
            if t_reg.empty:
                continue
            best_row = t_reg.sort_values("macro_f1", ascending=False).iloc[0]
            best_m = str(best_row["method"])
            key = (best_m, regime, task)
            ci_str = (
                _fmt_ci(
                    best_row["macro_f1"],
                    boot_f1.loc[key, "ci_low"],
                    boot_f1.loc[key, "ci_high"],
                )
                if key in boot_f1.index
                else _fmt_float(best_row["macro_f1"])
            )
            detail = (
                f"Macro-F1 = **{ci_str}** "
                f"(Accuracy = {_fmt_float(best_row['accuracy'])}, "
                f"Cohen's $\\kappa$ = {_fmt_float(best_row['cohen_kappa'])}"
                + (f", QWK = {_fmt_float(best_row['qwk'])}" if task == "providing_guidance" else "")
                + ")"
            )
            method_name = METHOD_DISPLAY.get(best_m, best_m)
            if _is_significantly_best(paired_df, t_reg, regime, task, best_m):
                verdict = f"Best-performing method is **{method_name}** with {detail}."
            else:
                verdict = (
                    "No significant difference between methods at the 95% level "
                    f"(best point estimate: **{method_name}**, {detail})."
                )
            exec_bullets.append(f"- **{TASK_DISPLAY[task]} ({REGIME_SHORT[regime]}):** {verdict}")

        # Generalization shift and leakage effect for supervised models
        shifts: list[str] = []
        leakage: list[str] = []
        for m in SUPERVISED_METHODS:
            k_unseen = (m, UNSEEN_REGIME, task)
            k_strict = (m, LOFO_STRICT_REGIME, task)
            k_overlap = (m, LOFO_OVERLAP_REGIME, task)
            if k_unseen in overall_idx.index and k_strict in overall_idx.index:
                diff = float(overall_idx.loc[k_strict, "macro_f1"]) - float(
                    overall_idx.loc[k_unseen, "macro_f1"]
                )
                shifts.append(f"{METHOD_SHORT[m]}: {diff:+.3f}")
            if k_overlap in overall_idx.index and k_strict in overall_idx.index:
                diff = float(overall_idx.loc[k_overlap, "macro_f1"]) - float(
                    overall_idx.loc[k_strict, "macro_f1"]
                )
                leakage.append(f"{METHOD_SHORT[m]}: {diff:+.3f}")
        if shifts:
            exec_bullets.append(
                f"- **Generalization Shift ({TASK_DISPLAY[task]}, `lofo_strict` − `unseen_conversations`, "
                "Macro-F1):** " + ", ".join(shifts) + "."
            )
        if leakage:
            exec_bullets.append(
                f"- **Leakage Effect ({TASK_DISPLAY[task]}, `lofo_with_conversation_overlap` − "
                "`lofo_strict`, Macro-F1):** " + ", ".join(leakage) + "."
            )

    overlap_range = _conversation_overlap_range(splits_data, dataset_df, LOFO_OVERLAP_REGIME)
    if overlap_range is not None:
        lo_share, hi_share = overlap_range
        exec_bullets.append(
            "- **Conversation Leakage in `lofo_with_conversation_overlap`:** between "
            f"{_fmt_pct(lo_share)} and {_fmt_pct(hi_share)} of the test conversations in each fold also "
            "appear in training (answered by other tutor families), so its scores are not a clean "
            "measure of tutor-family generalization; `lofo_strict` removes this overlap."
        )

    sig_pairs = (
        paired_df[paired_df["significant_95"].astype(bool)]
        if not paired_df.empty
        else pd.DataFrame()
    )
    if not sig_pairs.empty:
        sig_notes = [
            f"{row['comparison']} on {row['task']} ({REGIME_SHORT.get(str(row['regime']), row['regime'])}): "
            f"Δ={float(row['delta']):+.3f} (p={float(row['p_value']):.3f})"
            for _, row in sig_pairs.head(8).iterrows()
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
    split_meta = splits_data["metadata"]
    n_lofo_folds = int(split_meta["n_lofo_folds"])
    n_strict_folds = int(split_meta["n_lofo_strict_folds"])
    sections.append(
        "\n".join(
            [
                "## 3. Experimental Protocol & Methodological Guarantees",
                "",
                "Three modeling paradigms are evaluated under identical splits and prediction schemas:",
                "",
                f"1. **TF-IDF + Logistic Regression (`tfidf`):** Lexical bag-of-n-grams baseline with "
                f"`input_mode={tfidf_input_mode}`.",
                f"2. **Frozen Semantic Embeddings + Logistic Regression (`embeddings`):** Pretrained "
                f"representation model `{emb_model}` (backend: `{emb_backend}`, "
                f"`input_mode={emb_input_mode}`), "
                "strictly **without fine-tuning**, paired with L2-normalized features, standardization, and "
                "regularized logistic regression.",
                f"3. **Fixed-Rubric LLM-as-a-Judge (`llm_judge`):** Zero-shot structured rubric evaluation using "
                f"`{judge_model}` (backend: `{judge_backend}`, provider: `{judge_provider}`, "
                f"temperature `{judge_temperature}`), "
                "selected intentionally outside all seven MRBench tutor families to mitigate self-preference bias. "
                "The judge has no training step, so it produces one prediction per response that is reused "
                "unchanged in every regime (only `fold_id` differs); its scores are therefore identical across "
                "regimes and carry no information about train/test leakage.",
                "",
                "### Leakage Prevention & Uncertainty Protocol",
                "",
                f"- **Unseen Conversations (`unseen_conversations`):** {n_conv_folds}-fold cross-validation "
                "grouped strictly by `conversation_id`, ensuring zero conversation overlap between train and test folds.",
                f"- **LOFO with Conversation Overlap (`lofo_with_conversation_overlap`):** {n_lofo_folds}-fold "
                "evaluation holding out one entire AI tutor family at a time (including both `Llama318B` and "
                "`Llama31405B` together for `meta`). The held-out family is excluded from training, "
                f"TF-IDF vocabulary fitting, feature scaling, and inner {n_inner_folds}-fold "
                "conversation-grouped hyperparameter tuning. **However, every MRBench conversation contains "
                "responses from all tutors, so test conversations still appear in training through the other "
                "families.** With `input_mode=with_context` the model sees the same conversation context at "
                "train and test time, which inflates scores. This regime is kept only to quantify that leakage.",
                f"- **Strict LOFO (`lofo_strict`):** {n_strict_folds} outer splits crossing each held-out family "
                f"with each of the {n_conv_folds} conversation folds of `unseen_conversations` (same seed "
                "and `conversation_id` assignment). For family F and conversation fold k, test = family F rows in "
                "fold-k conversations and train = all other families' rows in the remaining conversations, so "
                "train and test share neither conversations nor tutor families. Predictions are concatenated "
                "across the sub-folds so each response is predicted exactly once. Hyperparameter search, "
                "vocabulary fitting, and scaling use only the training rows of each outer split "
                f"(inner {n_inner_folds}-fold CV grouped by `conversation_id`).",
                f"- **Clustered Uncertainty Quantification:** All 95% confidence intervals and paired method "
                f"comparisons use **conversation-clustered bootstrap resampling** ({n_boot} replicates, "
                f"seed={boot_seed}), resampling entire `conversation_id` clusters with replacement rather "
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
            k_u = (method, UNSEEN_REGIME, task)
            k_o = (method, LOFO_OVERLAP_REGIME, task)
            k_s = (method, LOFO_STRICT_REGIME, task)
            if not all(k in overall_idx.index for k in (k_u, k_o, k_s)):
                continue
            u_f1 = float(overall_idx.loc[k_u, "macro_f1"])
            o_f1 = float(overall_idx.loc[k_o, "macro_f1"])
            s_f1 = float(overall_idx.loc[k_s, "macro_f1"])
            drop_rows.append(
                [
                    TASK_DISPLAY.get(task, task),
                    METHOD_SHORT.get(method, method),
                    _fmt_float(u_f1),
                    _fmt_float(o_f1),
                    _fmt_float(s_f1),
                    f"{s_f1 - u_f1:+.3f}",
                    f"{o_f1 - s_f1:+.3f}",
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
                "### Generalization Shift and Leakage Effect (Macro-F1)",
                "",
                "The generalization shift is `lofo_strict − unseen_conversations`; the leakage effect is "
                "`lofo_with_conversation_overlap − lofo_strict`. The LLM judge is zero-shot and its predictions "
                "are identical in every regime, so both differences are 0 by construction.",
                "",
                _md_table(
                    [
                        "Task",
                        "Method",
                        "Unseen Conv",
                        "LOFO Overlap",
                        "LOFO Strict",
                        "Shift (Strict − Unseen)",
                        "Leakage (Overlap − Strict)",
                    ],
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
    lofo_regimes_present = [r for r in LOFO_REGIMES if r in per_class_df["regime"].unique()]
    per_class_lofo = per_class_df[per_class_df["regime"].isin(lofo_regimes_present)].copy()
    per_class_lofo["regime_order"] = per_class_lofo["regime"].map(
        {r: i for i, r in enumerate(LOFO_REGIMES)}
    )

    pc_rows = [
        [
            TASK_DISPLAY.get(str(r["task"]), str(r["task"])),
            REGIME_SHORT.get(str(r["regime"]), str(r["regime"])),
            METHOD_SHORT.get(str(r["method"]), str(r["method"])),
            str(r["label"]),
            _fmt_float(r["precision"]),
            _fmt_float(r["recall"]),
            _fmt_float(r["f1"]),
            str(int(r["support"])),
            str(int(r["pred_count"])),
        ]
        for _, r in per_class_lofo.sort_values(
            ["task", "regime_order", "method", "label"]
        ).iterrows()
    ]

    # Prevalence of `revealing_answer == Yes` per tutor family (from the dataset, regime-independent).
    family_stats = dataset_df.groupby("tutor_family", sort=True).agg(
        n_responses=("row_id", "size"),
        n_yes=("revealing_answer", lambda s: int((s == "Yes").sum())),
    )
    family_stats["prevalence"] = family_stats["n_yes"] / family_stats["n_responses"]

    pf_tables: list[str] = []
    low_support_families: list[str] = []
    for task in TASK_ORDER:
        for regime in lofo_regimes_present:
            sub = per_family_df[(per_family_df["regime"] == regime) & (per_family_df["task"] == task)]
            if sub.empty:
                continue
            piv = sub.pivot_table(
                index="tutor_family", columns="method", values="macro_f1", aggfunc="mean"
            )
            cols = [m for m in METHOD_ORDER if m in piv.columns]
            # Prevalence and support flags describe `revealing_answer` positives only.
            with_prevalence = task == "revealing_answer"
            rows_pf = []
            for fam in sorted(piv.index.tolist()):
                f1_cells = [_fmt_float(piv.loc[fam, c]) for c in cols]
                if not with_prevalence:
                    rows_pf.append([str(fam)] + f1_cells)
                    continue
                if fam in family_stats.index:
                    stats_row = family_stats.loc[fam]
                    prev_cell = (
                        f"{_fmt_pct(stats_row['prevalence'])} (n={int(stats_row['n_yes'])})"
                    )
                    low = int(stats_row["n_yes"]) < LOW_SUPPORT_MIN_POSITIVES
                    if low and str(fam) not in low_support_families:
                        low_support_families.append(str(fam))
                else:
                    prev_cell, low = "—", False
                flag = f"Low support (<{LOW_SUPPORT_MIN_POSITIVES} positives)" if low else "—"
                rows_pf.append([str(fam), prev_cell, flag] + f1_cells)
            pf_tables.append(
                f"**{TASK_DISPLAY.get(task, task)} — {REGIME_DISPLAY.get(regime, regime)}: "
                "Macro-F1 by Held-Out Family:**\n"
            )
            headers = ["Held-Out Family"]
            if with_prevalence:
                headers += ["Revealing=Yes Prevalence", "Support Flag"]
            pf_tables.append(
                _md_table(headers + [METHOD_SHORT.get(c, c) for c in cols], rows_pf)
            )
            pf_tables.append("")
    if low_support_families or any("Revealing=Yes Prevalence" in t for t in pf_tables):
        pf_tables.append(
            "_Revealing=Yes prevalence is the share of a family's responses labeled `Yes` for "
            f"`revealing_answer` (n = positive cases). Families with fewer than {LOW_SUPPORT_MIN_POSITIVES} "
            "positive cases are flagged as low-support, so their per-family F1 values are unstable."
            "_"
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
                "### Per-Class Performance (LOFO Regimes)",
                "",
                _md_table(
                    [
                        "Task",
                        "Regime",
                        "Method",
                        "Class",
                        "Precision",
                        "Recall",
                        "F1",
                        "Support",
                        "Pred Count",
                    ],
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
            f"- **Model:** `{judge_model}`",
            f"- **Prompt Hash:** `{judge_info.get('prompt_hash', 'N/A')}`",
            f"- **Total Rows Evaluated:** {judge_info.get('total_rows', 'N/A')} "
            f"(Cache hits: {judge_info.get('cached_hits', judge_info.get('cache_hits', 'N/A'))}, "
            f"API calls: {judge_info.get('api_calls_logical', judge_info.get('api_calls', 'N/A'))})",
            f"- **Parse Failure Rate:** {_fmt_pct(judge_info.get('parse_failure_rate', 0.0))}",
            "- **Regimes:** The judge is zero-shot, so the same per-response predictions are projected onto "
            "every regime (no model calls are repeated); this is why its metrics are identical across regimes"
            + (
                f" (strict-regime files rebuilt from `{judge_info['reused_from_regime']}`)."
                if judge_info.get("reused_from_regime")
                else "."
            ),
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
    error_regimes = [
        r
        for r in LOFO_REGIMES
        if any(c["regime"] == r for c in error_summary.get("confusion_pairs", []))
    ] or sorted({c["regime"] for c in error_summary.get("confusion_pairs", [])})

    conf_rows: list[list[str]] = []
    for regime in error_regimes:
        regime_pairs = [c for c in error_summary.get("confusion_pairs", []) if c["regime"] == regime]
        for c in sorted(regime_pairs, key=lambda x: (-x["count"], x["task"], x["method"]))[:8]:
            conf_rows.append(
                [
                    REGIME_SHORT.get(regime, regime),
                    TASK_DISPLAY.get(c["task"], c["task"]),
                    METHOD_SHORT.get(c["method"], c["method"]),
                    f"`{c['y_true']}` → `{c['y_pred']}`",
                    str(int(c["count"])),
                    _fmt_pct(c["share_of_errors"]),
                    _fmt_pct(c["share_of_total"]),
                ]
            )

    subtype_rows: list[list[str]] = []
    for regime in error_regimes:
        subtype_recs = [
            r
            for r in error_summary.get("error_by_revealing_subtype", [])
            if r["regime"] == regime and r["task"] == "revealing_answer"
        ]
        for r in sorted(subtype_recs, key=lambda x: (x["method"], x["revealing_answer_raw"])):
            subtype_rows.append(
                [
                    REGIME_SHORT.get(regime, regime),
                    METHOD_SHORT.get(r["method"], r["method"]),
                    str(r["revealing_answer_raw"]),
                    str(int(r["n_rows"])),
                    str(int(r["n_errors"])),
                    _fmt_pct(r["error_rate"]),
                ]
            )

    dual_rows: list[list[str]] = []
    for regime in error_regimes:
        for r in error_summary.get("dual_behavior_comparison", []):
            if r["regime"] != regime:
                continue
            dual_rows.append(
                [
                    REGIME_SHORT.get(regime, regime),
                    TASK_DISPLAY.get(r["task"], r["task"]),
                    METHOD_SHORT.get(r["method"], r["method"]),
                    f"{_fmt_pct(r['dual_error_rate'])} (n={r['dual_n_rows']})",
                    f"{_fmt_pct(r['non_dual_error_rate'])} (n={r['non_dual_n_rows']})",
                    f"{100.0 * float(r['error_rate_gap']):+.1f} pp"
                    if r.get("error_rate_gap") is not None and not np.isnan(float(r["error_rate_gap"]))
                    else "—",
                ]
            )

    fig_cooc = fig_dir / "cooccurrence_errors.png"
    cooc_fig_md = (
        f"![Co-Occurrence Error Rates]({_rel_figure_link(report_path, fig_cooc)})"
        if fig_cooc.exists()
        else "_Figure `cooccurrence_errors.png` not generated._"
    )

    ex_lofo = (
        examples_df[examples_df["regime"] == LOFO_STRICT_REGIME]
        if not examples_df.empty
        else examples_df
    )
    if ex_lofo.empty:
        ex_lofo = examples_df
    ex_sample = ex_lofo.head(8)
    ex_rows = [
        [
            REGIME_SHORT.get(str(r["regime"]), str(r["regime"])),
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
                "### Most Frequent Confusion Pairs (LOFO Regimes)",
                "",
                _md_table(
                    [
                        "Regime",
                        "Task",
                        "Method",
                        "Confusion (True → Pred)",
                        "Count",
                        "% of Errors",
                        "% of Total",
                    ],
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
                    ["Regime", "Method", "Raw Subtype", "Rows", "Errors", "Error Rate"],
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
                        "Regime",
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
                    [
                        "Regime",
                        "Type",
                        "Task",
                        "Method",
                        "Tutor (Family)",
                        "True",
                        "Pred",
                        "Conf",
                        "Response Snippet",
                    ],
                    ex_rows,
                ),
            ]
        )
    )

    # 8. Explicit Limitations & Scope
    def _fmt_rows(regime: str) -> str:
        return f"{mean_train[regime]:.0f}" if regime in mean_train else "n/a"

    low_support_note = (
        "Families with fewer than "
        f"{LOW_SUPPORT_MIN_POSITIVES} positive `revealing_answer` cases ("
        + ", ".join(f"`{f}`" for f in low_support_families)
        + ") have unstable per-family F1 for that task and should not be ranked against other families."
        if low_support_families
        else "No tutor family falls below the low-support threshold of "
        f"{LOW_SUPPORT_MIN_POSITIVES} positive `revealing_answer` cases."
    )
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
                "6. **Smaller Training Sets Under Strict LOFO:** `lofo_strict` removes both the held-out "
                "family and the held-out conversations from training, so it trains on fewer rows per outer "
                f"split (mean {_fmt_rows(LOFO_STRICT_REGIME)} rows, versus {_fmt_rows(LOFO_OVERLAP_REGIME)} "
                f"for `lofo_with_conversation_overlap` and {_fmt_rows(UNSEEN_REGIME)} for "
                "`unseen_conversations`). Part of any performance drop under `lofo_strict` may therefore "
                "come from less training data rather than from tutor-family shift alone.",
                "7. **Overlap Regime Is Not a Generalization Estimate:** `lofo_with_conversation_overlap` is "
                "retained only to quantify leakage; because test conversations also appear in training, its "
                "scores must not be read as evidence of generalization to new tutors.",
                "8. **Zero-Shot Judge Across Regimes:** The LLM judge is not trained, so its scores are "
                "identical in every regime and cannot reflect train/test leakage or a family-level shift "
                "in the way the supervised methods do.",
                f"9. **Low-Support Families:** {low_support_note}",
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
