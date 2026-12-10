"""Core evaluation metrics, probability calibration, and evaluation orchestrator.

CLI entrypoint:
    python -m majo.evaluation.metrics --config configs/experiment.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from majo.config import ExperimentConfig, load_config
from majo.evaluation.error_analysis import run_error_analysis
from majo.evaluation.uncertainty import run_uncertainty_analysis
from majo.methods.base import (
    PROB_COLUMNS,
    TASK_LABELS,
    load_predictions,
    prediction_path,
)

logger = logging.getLogger(__name__)


def compute_calibration_metrics(
    df: pd.DataFrame,
    labels: list[str],
    n_bins: int = 10,
) -> dict[str, Any] | None:
    """Compute multiclass Brier score, ECE, and confidence-vs-accuracy bins.

    Returns ``None`` if active probability columns are absent or contain NaNs
    (for example, non-probabilistic LLM-as-a-Judge predictions).
    """
    active_prob_cols = [PROB_COLUMNS[label] for label in labels]
    if not all(col in df.columns for col in active_prob_cols):
        return None

    prob_frame = df[active_prob_cols].apply(pd.to_numeric, errors="coerce")
    if prob_frame.isna().any().any():
        return None

    probs = prob_frame.to_numpy(dtype=np.float64)
    n_rows = len(df)
    if n_rows == 0:
        return None

    label_to_idx = {label: i for i, label in enumerate(labels)}
    y_true_idx = df["y_true"].astype(str).map(label_to_idx).to_numpy(dtype=np.int64)
    y_pred_str = df["y_pred"].astype(str).to_numpy()
    y_true_str = df["y_true"].astype(str).to_numpy()
    correct = (y_true_str == y_pred_str).astype(np.float64)

    # Multiclass Brier score: mean_i sum_k (p_{i,k} - y_{i,k})^2
    y_onehot = np.zeros_like(probs, dtype=np.float64)
    y_onehot[np.arange(n_rows), y_true_idx] = 1.0
    brier_score = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

    # Confidence = max predicted class probability (prefer column if valid)
    if "confidence" in df.columns and df["confidence"].notna().all():
        conf = pd.to_numeric(df["confidence"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        conf = np.max(probs, axis=1)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0

    for b in range(n_bins):
        low = float(bin_edges[b])
        high = float(bin_edges[b + 1])
        if b == 0:
            mask = (conf >= low) & (conf <= high)
        else:
            mask = (conf > low) & (conf <= high)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_conf = float(conf[mask].mean())
            acc = float(correct[mask].mean())
            gap = float(abs(acc - mean_conf))
            frac = float(cnt / n_rows)
            ece += frac * gap
        else:
            mean_conf = None
            acc = None
            gap = None
            frac = 0.0

        bins.append(
            {
                "bin_idx": b,
                "bin_lower": low,
                "bin_upper": high,
                "count": cnt,
                "fraction": frac,
                "mean_confidence": mean_conf,
                "accuracy": acc,
                "gap": gap,
            }
        )

    def _slice_stats(mask: np.ndarray) -> dict[str, Any]:
        c = int(mask.sum())
        return {
            "count": c,
            "fraction": float(c / n_rows),
            "accuracy": float(correct[mask].mean()) if c > 0 else None,
            "mean_confidence": float(conf[mask].mean()) if c > 0 else None,
        }

    reliability_tiers = {
        "high_confidence_ge_0_80": _slice_stats(conf >= 0.80),
        "medium_confidence_0_60_to_0_80": _slice_stats((conf >= 0.60) & (conf < 0.80)),
        "low_confidence_lt_0_60": _slice_stats(conf < 0.60),
    }

    return {
        "n_rows": n_rows,
        "n_bins": n_bins,
        "brier_score": brier_score,
        "ece": float(ece),
        "mean_confidence": float(np.mean(conf)),
        "overall_accuracy": float(np.mean(correct)),
        "reliability_tiers": reliability_tiers,
        "bins": bins,
    }


def _safe_cohen_kappa(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    weights: str | None = None,
) -> float:
    """Compute Cohen's kappa safely, returning NaN when undefined (e.g. single class)."""
    if len(y_true) == 0:
        return float("nan")
    try:
        val = float(cohen_kappa_score(y_true, y_pred, labels=labels, weights=weights))
        return val
    except Exception:
        return float("nan")


def compute_slice_metrics(
    df: pd.DataFrame,
    task: str,
    labels: list[str],
) -> dict[str, Any]:
    """Compute overall, per-class, confusion matrix, and calibration metrics for one slice."""
    y_true = df["y_true"].astype(str).to_numpy()
    y_pred = df["y_pred"].astype(str).to_numpy()

    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    )
    accuracy = float(accuracy_score(y_true, y_pred))
    kappa = _safe_cohen_kappa(y_true, y_pred, labels=labels, weights=None)
    qwk = (
        _safe_cohen_kappa(y_true, y_pred, labels=labels, weights="quadratic")
        if task == "providing_guidance"
        else float("nan")
    )

    prec, rec, f1_cls, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    pred_counts = {label: int(np.sum(y_pred == label)) for label in labels}

    per_class = []
    for i, label in enumerate(labels):
        per_class.append(
            {
                "label": label,
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1_cls[i]),
                "support": int(supp[i]),
                "pred_count": pred_counts[label],
            }
        )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums > 0,
    )

    calibration = compute_calibration_metrics(df, labels=labels)

    return {
        "n_rows": int(len(df)),
        "n_conversations": int(df["conversation_id"].nunique()),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "accuracy": accuracy,
        "cohen_kappa": kappa,
        "qwk": qwk,
        "brier_score": calibration["brier_score"] if calibration is not None else float("nan"),
        "ece": calibration["ece"] if calibration is not None else float("nan"),
        "mean_confidence": (
            calibration["mean_confidence"] if calibration is not None else float("nan")
        ),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(labels),
            "counts": cm.tolist(),
            "normalized_by_true": cm_norm.tolist(),
            "n_rows": int(len(df)),
        },
        "calibration": calibration,
    }


def discover_predictions(
    config: ExperimentConfig,
    validate: bool = True,
) -> dict[tuple[str, str, str], pd.DataFrame]:
    """Load all available ``(method, regime, task)`` prediction parquet files."""
    predictions: dict[tuple[str, str, str], pd.DataFrame] = {}
    pred_dir = Path(config.paths.predictions_dir)

    for method in config.methods:
        for regime in config.regimes:
            for task in config.tasks:
                path = prediction_path(pred_dir, method=method, regime=regime, task=task)
                if not path.exists():
                    logger.warning("Missing prediction file (skipping): %s", path)
                    continue
                predictions[(method, regime, task)] = load_predictions(path, validate=validate)

    return predictions


def run_evaluation(
    config: ExperimentConfig,
    predictions: dict[tuple[str, str, str], pd.DataFrame] | None = None,
    dataset_df: pd.DataFrame | None = None,
    n_bootstrap: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run metrics, calibration, clustered bootstrap uncertainty, and error analysis.

    Writes structured outputs to ``config.paths.evaluation_dir``:
      - ``overall_metrics.csv``
      - ``per_class_metrics.csv``
      - ``per_family_metrics.csv``
      - ``confusion_matrices.json``
      - ``calibration_metrics.json``
      - ``bootstrap_cis.csv``
      - ``paired_comparisons.csv``
      - ``error_analysis_summary.json``
      - ``error_examples.csv``
    """
    eval_dir = Path(config.paths.evaluation_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    if predictions is None:
        predictions = discover_predictions(config, validate=True)
    if not predictions:
        raise FileNotFoundError(
            f"No prediction files found in {config.paths.predictions_dir}. "
            "Run at least one method before evaluation."
        )

    if dataset_df is None:
        dataset_path = Path(config.processed_dataset_path)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Processed dataset not found: {dataset_path}")
        dataset_df = pd.read_parquet(dataset_path)

    n_boot = config.n_bootstrap if n_bootstrap is None else int(n_bootstrap)
    run_seed = config.seed if seed is None else int(seed)

    overall_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    per_family_rows: list[dict[str, Any]] = []
    confusion_entries: list[dict[str, Any]] = []
    calibration_entries: list[dict[str, Any]] = []

    for (method, regime, task), df in sorted(predictions.items()):
        labels = TASK_LABELS[task]
        res = compute_slice_metrics(df, task=task, labels=labels)

        overall_rows.append(
            {
                "method": method,
                "regime": regime,
                "task": task,
                "n_rows": res["n_rows"],
                "n_conversations": res["n_conversations"],
                "macro_f1": res["macro_f1"],
                "weighted_f1": res["weighted_f1"],
                "accuracy": res["accuracy"],
                "cohen_kappa": res["cohen_kappa"],
                "qwk": res["qwk"],
                "brier_score": res["brier_score"],
                "ece": res["ece"],
                "mean_confidence": res["mean_confidence"],
            }
        )

        for cls_row in res["per_class"]:
            per_class_rows.append(
                {
                    "method": method,
                    "regime": regime,
                    "task": task,
                    **cls_row,
                }
            )

        confusion_entries.append(
            {
                "method": method,
                "regime": regime,
                "task": task,
                **res["confusion_matrix"],
            }
        )

        if res["calibration"] is not None:
            calibration_entries.append(
                {
                    "method": method,
                    "regime": regime,
                    "task": task,
                    **res["calibration"],
                }
            )

        # Per tutor_family metrics (captures generalization across held-out families)
        for family, fam_df in df.groupby("tutor_family", sort=True):
            fam_res = compute_slice_metrics(fam_df, task=task, labels=labels)
            per_family_rows.append(
                {
                    "method": method,
                    "regime": regime,
                    "task": task,
                    "tutor_family": str(family),
                    "n_rows": fam_res["n_rows"],
                    "n_conversations": fam_res["n_conversations"],
                    "macro_f1": fam_res["macro_f1"],
                    "accuracy": fam_res["accuracy"],
                    "cohen_kappa": fam_res["cohen_kappa"],
                    "qwk": fam_res["qwk"],
                    "error_rate": float(1.0 - fam_res["accuracy"]),
                }
            )

    overall_df = pd.DataFrame(overall_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    per_family_df = pd.DataFrame(per_family_rows)

    overall_df.to_csv(eval_dir / "overall_metrics.csv", index=False)
    per_class_df.to_csv(eval_dir / "per_class_metrics.csv", index=False)
    per_family_df.to_csv(eval_dir / "per_family_metrics.csv", index=False)

    with open(eval_dir / "confusion_matrices.json", "w", encoding="utf-8") as f:
        json.dump({"entries": confusion_entries}, f, indent=2)

    with open(eval_dir / "calibration_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"entries": calibration_entries}, f, indent=2)

    # Conversation-clustered bootstrap CIs & paired comparisons
    bootstrap_df, paired_df = run_uncertainty_analysis(
        predictions=predictions,
        task_labels=TASK_LABELS,
        output_dir=eval_dir,
        n_bootstrap=n_boot,
        seed=run_seed,
    )

    # Error analysis & disagreement extraction
    error_summary, error_examples_df = run_error_analysis(
        predictions=predictions,
        dataset_df=dataset_df,
        output_dir=eval_dir,
    )

    return {
        "overall_metrics": overall_df,
        "per_class_metrics": per_class_df,
        "per_family_metrics": per_family_df,
        "confusion_matrices": confusion_entries,
        "calibration_metrics": calibration_entries,
        "bootstrap_cis": bootstrap_df,
        "paired_comparisons": paired_df,
        "error_analysis_summary": error_summary,
        "error_examples": error_examples_df,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run evaluation metrics, clustered bootstrap CIs, and error analysis."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment.yaml",
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=None,
        help="Override number of conversation-clustered bootstrap replicates.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed for bootstrap resampling.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    args = _parse_args(argv)
    config = load_config(args.config)
    results = run_evaluation(config, n_bootstrap=args.n_bootstrap, seed=args.seed)
    logger.info(
        "Evaluation complete: %d overall rows -> %s",
        len(results["overall_metrics"]),
        config.paths.evaluation_dir,
    )


if __name__ == "__main__":
    main()
