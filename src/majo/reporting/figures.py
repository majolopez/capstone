"""Publication-quality PNG figure generation from evaluation artifacts.

CLI entrypoint:
    python -m majo.reporting.figures --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from majo.config import ExperimentConfig, load_config
from majo.methods.base import LOFO_OVERLAP_REGIME, LOFO_STRICT_REGIME, UNSEEN_REGIME

logger = logging.getLogger(__name__)

METHOD_ORDER = ["tfidf", "embeddings", "llm_judge"]
METHOD_LABELS = {
    "tfidf": "TF-IDF + LR",
    "embeddings": "Embeddings + LR",
    "llm_judge": "LLM Judge (Rubric)",
}
METHOD_COLORS = {
    "tfidf": "#0072B2",
    "embeddings": "#E69F00",
    "llm_judge": "#009E73",
}
REGIME_ORDER = [UNSEEN_REGIME, LOFO_OVERLAP_REGIME, LOFO_STRICT_REGIME]
LOFO_REGIMES = [LOFO_OVERLAP_REGIME, LOFO_STRICT_REGIME]
REGIME_LABELS = {
    UNSEEN_REGIME: "Unseen Conversations",
    LOFO_OVERLAP_REGIME: "LOFO (Conversation Overlap)",
    LOFO_STRICT_REGIME: "LOFO (Strict)",
}
TASK_ORDER = ["revealing_answer", "providing_guidance"]
TASK_LABELS_PRETTY = {
    "revealing_answer": "Revealing the Answer",
    "providing_guidance": "Providing Guidance",
}


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 10,
        }
    )


def plot_macro_f1_comparison(
    overall_df: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Grouped bar chart of Macro-F1 with 95% conversation-clustered bootstrap CIs."""
    _apply_style()
    tasks = [t for t in TASK_ORDER if t in overall_df["task"].unique()]
    if not tasks:
        tasks = sorted(overall_df["task"].unique().tolist())

    methods = [m for m in METHOD_ORDER if m in overall_df["method"].unique()]
    regimes = [r for r in REGIME_ORDER if r in overall_df["regime"].unique()]

    boot_f1 = bootstrap_df[bootstrap_df["metric"] == "macro_f1"].set_index(
        ["method", "regime", "task"]
    )
    overall_idx = overall_df.set_index(["method", "regime", "task"])

    fig, axes = plt.subplots(1, len(tasks), figsize=(7.4 * len(tasks), 5.0), sharey=True)
    if len(tasks) == 1:
        axes = [axes]

    x = np.arange(len(regimes), dtype=float)
    n_methods = max(len(methods), 1)
    width = 0.72 / n_methods

    for ax, task in zip(axes, tasks, strict=True):
        for m_idx, method in enumerate(methods):
            offset = (m_idx - (n_methods - 1) / 2.0) * width
            heights = []
            err_low = []
            err_high = []

            for regime in regimes:
                key = (method, regime, task)
                if key in overall_idx.index:
                    val = float(overall_idx.loc[key, "macro_f1"])
                else:
                    val = np.nan

                if key in boot_f1.index and not np.isnan(val):
                    lo = float(boot_f1.loc[key, "ci_low"])
                    hi = float(boot_f1.loc[key, "ci_high"])
                    el = max(0.0, val - lo) if not np.isnan(lo) else 0.0
                    eh = max(0.0, hi - val) if not np.isnan(hi) else 0.0
                else:
                    el, eh = 0.0, 0.0

                heights.append(0.0 if np.isnan(val) else val)
                err_low.append(el)
                err_high.append(eh)

            bars = ax.bar(
                x + offset,
                heights,
                width=width * 0.92,
                yerr=[err_low, err_high],
                capsize=4,
                color=METHOD_COLORS.get(method, "#555555"),
                edgecolor="white",
                linewidth=0.8,
                label=METHOD_LABELS.get(method, method),
                error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
            )
            for bar, h, eh in zip(bars, heights, err_high, strict=True):
                if h > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        min(1.04, h + eh + 0.025),
                        f"{h:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        color="#222222",
                    )

        ax.set_title(TASK_LABELS_PRETTY.get(task, task), pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([REGIME_LABELS.get(r, r).replace(" (", "\n(") for r in regimes])
        ax.set_ylim(0.0, 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("Macro-F1 (with 95% Clustered Bootstrap CI)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=len(methods),
            frameon=False,
        )

    fig.suptitle("Method Comparison Across Evaluation Regimes", y=1.08, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_lofo_family_heatmap(
    per_family_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Heatmaps of Macro-F1 by held-out tutor family x method for each LOFO regime."""
    _apply_style()
    regimes = [r for r in LOFO_REGIMES if r in per_family_df["regime"].unique()]
    lofo_df = per_family_df[per_family_df["regime"].isin(regimes)]
    if lofo_df.empty:
        regimes = sorted(per_family_df["regime"].unique().tolist())
        lofo_df = per_family_df

    tasks = [t for t in TASK_ORDER if t in lofo_df["task"].unique()]
    if not tasks:
        tasks = sorted(lofo_df["task"].unique().tolist())

    methods = [m for m in METHOD_ORDER if m in lofo_df["method"].unique()]

    panels = [(task, regime) for task in tasks for regime in regimes]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 5.2))
    if len(panels) == 1:
        axes = [axes]

    for idx, (ax, (task, regime)) in enumerate(zip(axes, panels, strict=True)):
        sub = lofo_df[(lofo_df["task"] == task) & (lofo_df["regime"] == regime)]
        pivot = sub.pivot_table(
            index="tutor_family",
            columns="method",
            values="macro_f1",
            aggfunc="mean",
        )
        ordered_cols = [m for m in methods if m in pivot.columns]
        pivot = pivot[ordered_cols].sort_index()
        pivot.columns = [METHOD_LABELS.get(c, c) for c in pivot.columns]

        sns.heatmap(
            pivot,
            ax=ax,
            vmin=0.0,
            vmax=1.0,
            annot=True,
            fmt=".2f",
            cmap="YlGnBu",
            linewidths=0.6,
            linecolor="white",
            cbar=(idx == len(panels) - 1),
            cbar_kws={"label": "Macro-F1"} if idx == len(panels) - 1 else None,
        )
        ax.set_title(
            f"{TASK_LABELS_PRETTY.get(task, task)}\n{REGIME_LABELS.get(regime, regime)}",
            pad=10,
        )
        ax.set_xlabel("")
        ax.set_ylabel("Held-Out Tutor Family" if idx == 0 else "")
        ax.tick_params(axis="x", rotation=15)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle(
        "Generalization Across Held-Out Tutor Families (LOFO Macro-F1)",
        y=1.05,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrices(
    confusion_data: dict[str, Any],
    output_path: Path,
) -> Path:
    """Side-by-side normalized confusion matrices across methods for each LOFO regime."""
    _apply_style()
    entries = confusion_data.get("entries", [])
    regimes = [r for r in LOFO_REGIMES if any(e.get("regime") == r for e in entries)]
    lofo_entries = [e for e in entries if e.get("regime") in regimes]
    regime_title = "LOFO Regimes"
    if not lofo_entries:
        lofo_entries = entries
        regimes = sorted({e.get("regime") for e in entries})
        regime_title = "Available Regimes"

    entry_map = {(e["regime"], e["method"], e["task"]): e for e in lofo_entries}
    tasks = [t for t in TASK_ORDER if any(k[2] == t for k in entry_map)]
    methods = [m for m in METHOD_ORDER if any(k[1] == m for k in entry_map)]
    row_keys = [(regime, task) for regime in regimes for task in tasks]

    n_rows = max(len(row_keys), 1)
    n_cols = max(len(methods), 1)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.4 * n_cols, 4.1 * n_rows),
        squeeze=False,
    )

    for r_idx, (regime, task) in enumerate(row_keys):
        for c_idx, method in enumerate(methods):
            ax = axes[r_idx, c_idx]
            entry = entry_map.get((regime, method, task))
            if entry is None:
                ax.axis("off")
                continue

            labels = entry["labels"]
            counts = np.asarray(entry["counts"], dtype=int)
            norm = np.asarray(entry["normalized_by_true"], dtype=float)

            ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
            for i in range(len(labels)):
                for j in range(len(labels)):
                    val = norm[i, j]
                    cnt = counts[i, j]
                    txt_color = "white" if val >= 0.55 else "#1a1a1a"
                    ax.text(
                        j,
                        i,
                        f"{val:.2f}\n(n={cnt})",
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color=txt_color,
                        fontweight="normal",
                    )

            short_labels = ["Partial" if lbl == "To some extent" else lbl for lbl in labels]
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(short_labels)
            ax.set_yticklabels(short_labels)
            ax.set_xlabel("Predicted Label")
            if c_idx == 0:
                ax.set_ylabel(
                    f"{REGIME_LABELS.get(regime, regime)}\n"
                    f"{TASK_LABELS_PRETTY.get(task, task)}\nTrue Label"
                )
            else:
                ax.set_ylabel("")
            if r_idx == 0:
                ax.set_title(METHOD_LABELS.get(method, method), pad=10)
            ax.grid(False)

    fig.suptitle(
        f"Row-Normalized Confusion Matrices — {regime_title}",
        y=1.02,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_calibration_reliability(
    calibration_data: dict[str, Any],
    output_path: Path,
) -> Path:
    """Reliability (confidence-vs-accuracy) curves for probabilistic classifiers."""
    _apply_style()
    entries = calibration_data.get("entries", [])
    tasks = [t for t in TASK_ORDER if any(e["task"] == t for e in entries)] or list(TASK_ORDER)

    fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 5.2), sharey=True)
    if len(tasks) == 1:
        axes = [axes]

    regime_styles = {
        UNSEEN_REGIME: {"linestyle": "-", "marker": "o", "short": "Unseen Conv"},
        LOFO_OVERLAP_REGIME: {"linestyle": "--", "marker": "s", "short": "LOFO overlap"},
        LOFO_STRICT_REGIME: {"linestyle": "-.", "marker": "^", "short": "LOFO strict"},
    }

    for ax, task in zip(axes, tasks, strict=True):
        ax.plot([0, 1], [0, 1], linestyle=":", color="#666666", linewidth=1.2, label="Perfect calibration")
        task_entries = [e for e in entries if e["task"] == task]

        if not task_entries:
            ax.text(
                0.5,
                0.5,
                "No probabilistic predictions available",
                ha="center",
                va="center",
                fontsize=10,
                color="#555555",
            )
        else:
            for entry in task_entries:
                method = entry["method"]
                regime = entry["regime"]
                bins = [b for b in entry["bins"] if b["count"] > 0]
                if not bins:
                    continue
                xs = [b["mean_confidence"] for b in bins]
                ys = [b["accuracy"] for b in bins]
                style = regime_styles.get(regime, {"linestyle": "-", "marker": "o", "short": regime})
                ece = entry.get("ece", float("nan"))
                brier = entry.get("brier_score", float("nan"))
                lbl = (
                    f"{METHOD_LABELS.get(method, method)} ({style['short']})\n"
                    f"ECE={ece:.3f}, Brier={brier:.3f}"
                )
                ax.plot(
                    xs,
                    ys,
                    color=METHOD_COLORS.get(method, "#333333"),
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    linewidth=1.8,
                    markersize=6,
                    label=lbl,
                )

        ax.set_title(TASK_LABELS_PRETTY.get(task, task), pad=10)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=6.8, frameon=True, framealpha=0.9)

    axes[0].set_ylabel("Empirical Accuracy")
    fig.suptitle(
        "Probability Calibration Reliability Curves (TF-IDF & Embeddings)",
        y=1.03,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_cooccurrence_errors(
    error_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Error rates across (revealing_answer x providing_guidance) quadrants."""
    _apply_style()
    records = error_summary.get("error_by_cooccurrence", [])
    cooc_df = pd.DataFrame(records)

    quadrant_order = [
        ("No", "No"),
        ("No", "To some extent"),
        ("No", "Yes"),
        ("Yes", "No"),
        ("Yes", "To some extent"),
        ("Yes", "Yes"),
    ]
    quadrant_labels = {
        ("No", "No"): "Rev: No\nGuid: No",
        ("No", "To some extent"): "Rev: No\nGuid: Partial",
        ("No", "Yes"): "Rev: No\nGuid: Yes",
        ("Yes", "No"): "Rev: Yes\nGuid: No",
        ("Yes", "To some extent"): "Rev: Yes\nGuid: Partial*",
        ("Yes", "Yes"): "Rev: Yes\nGuid: Yes*",
    }

    if cooc_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No co-occurrence error data available", ha="center", va="center")
        ax.axis("off")
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output_path

    regimes = [r for r in LOFO_REGIMES if r in cooc_df["regime"].unique()]
    regime_label = "LOFO Regimes"
    if not regimes:
        regimes = sorted(cooc_df["regime"].unique().tolist())
        regime_label = "Available Regimes"
    lofo = cooc_df[cooc_df["regime"].isin(regimes)]

    tasks = [t for t in TASK_ORDER if t in lofo["task"].unique()] or sorted(lofo["task"].unique())
    methods = [m for m in METHOD_ORDER if m in lofo["method"].unique()]

    fig, axes = plt.subplots(
        len(regimes),
        len(tasks),
        figsize=(7.0 * len(tasks), 5.3 * len(regimes)),
        sharey=True,
        squeeze=False,
    )

    n_methods = max(len(methods), 1)
    width = 0.76 / n_methods

    panels = [(regime, task) for regime in regimes for task in tasks]
    for ax, (regime, task) in zip(axes.ravel(), panels, strict=True):
        sub = lofo[(lofo["task"] == task) & (lofo["regime"] == regime)]
        present_quads = [
            q
            for q in quadrant_order
            if ((sub["true_revealing_answer"] == q[0]) & (sub["true_providing_guidance"] == q[1])).any()
        ]
        x = np.arange(len(present_quads), dtype=float)

        # Shade dual-behavior quadrants (Rev=Yes & Guid in {To some extent, Yes})
        dual_indices = [
            i for i, q in enumerate(present_quads) if q[0] == "Yes" and q[1] in {"To some extent", "Yes"}
        ]
        if dual_indices:
            ax.axvspan(
                min(dual_indices) - 0.45,
                max(dual_indices) + 0.45,
                color="#fff3cd",
                alpha=0.55,
                zorder=0,
                label="Dual behavior (Reveals + Guides)",
            )

        counts_by_quad: dict[tuple[str, str], int] = {}
        for q in present_quads:
            q_rows = sub[
                (sub["true_revealing_answer"] == q[0]) & (sub["true_providing_guidance"] == q[1])
            ]
            counts_by_quad[q] = int(q_rows["n_rows"].max()) if not q_rows.empty else 0

        for m_idx, method in enumerate(methods):
            offset = (m_idx - (n_methods - 1) / 2.0) * width
            rates = []
            for q in present_quads:
                match = sub[
                    (sub["method"] == method)
                    & (sub["true_revealing_answer"] == q[0])
                    & (sub["true_providing_guidance"] == q[1])
                ]
                rates.append(float(match["error_rate"].iloc[0]) if not match.empty else 0.0)

            ax.bar(
                x + offset,
                rates,
                width=width * 0.92,
                color=METHOD_COLORS.get(method, "#555555"),
                edgecolor="white",
                linewidth=0.7,
                label=METHOD_LABELS.get(method, method),
                zorder=2,
            )

        tick_labels = [
            f"{quadrant_labels.get(q, f'{q[0]}/{q[1]}')}\n(n={counts_by_quad[q]})"
            for q in present_quads
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, fontsize=8.5)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(
            f"{TASK_LABELS_PRETTY.get(task, task)} Error Rate — {REGIME_LABELS.get(regime, regime)}",
            pad=10,
        )
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.grid(axis="x", visible=False)

    for row_idx in range(len(regimes)):
        axes[row_idx, 0].set_ylabel("Classification Error Rate (1 - Accuracy)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=len(handles),
            frameon=False,
        )

    fig.suptitle(
        f"Error Rates Across (Revealing Answer × Providing Guidance) Quadrants — {regime_label}",
        y=1.04,
        fontsize=12.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.02,
        "* Dual-behavior cases: tutor simultaneously reveals the answer and provides pedagogical guidance.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_figures(config: ExperimentConfig) -> dict[str, Path]:
    """Generate all publication-quality evaluation figures from saved evaluation artifacts."""
    eval_dir = Path(config.paths.evaluation_dir)
    fig_dir = Path(config.paths.figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    overall_df = pd.read_csv(eval_dir / "overall_metrics.csv")
    per_family_df = pd.read_csv(eval_dir / "per_family_metrics.csv")
    bootstrap_df = pd.read_csv(eval_dir / "bootstrap_cis.csv")
    with open(eval_dir / "confusion_matrices.json", encoding="utf-8") as f:
        confusion_data = json.load(f)
    with open(eval_dir / "calibration_metrics.json", encoding="utf-8") as f:
        calibration_data = json.load(f)
    with open(eval_dir / "error_analysis_summary.json", encoding="utf-8") as f:
        error_summary = json.load(f)

    outputs: dict[str, Path] = {
        "macro_f1_comparison": plot_macro_f1_comparison(
            overall_df, bootstrap_df, fig_dir / "macro_f1_comparison.png"
        ),
        "lofo_family_heatmap": plot_lofo_family_heatmap(
            per_family_df, fig_dir / "lofo_family_heatmap.png"
        ),
        "confusion_matrices": plot_confusion_matrices(
            confusion_data, fig_dir / "confusion_matrices.png"
        ),
        "calibration_reliability": plot_calibration_reliability(
            calibration_data, fig_dir / "calibration_reliability.png"
        ),
        "cooccurrence_errors": plot_cooccurrence_errors(
            error_summary, fig_dir / "cooccurrence_errors.png"
        ),
    }
    return outputs


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate evaluation figures from outputs/evaluation/.")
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
    outputs = generate_figures(config)
    logger.info("Generated %d figures in %s", len(outputs), config.paths.figures_dir)


if __name__ == "__main__":
    main()
