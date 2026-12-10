"""Conversation-clustered bootstrap uncertainty quantification and paired tests.

Because each conversation in MRBench contains responses from up to 7 AI tutors
sharing the same mathematical problem and student history, observations within
a conversation are correlated. All confidence intervals and paired method
comparisons therefore resample entire ``conversation_id`` clusters with
replacement rather than individual rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

METHOD_PAIRS: list[tuple[str, str]] = [
    ("embeddings", "tfidf"),
    ("llm_judge", "embeddings"),
    ("llm_judge", "tfidf"),
]


def _encode_labels(series: pd.Series, label_to_idx: dict[str, int]) -> np.ndarray:
    """Encode string class labels into contiguous integer indices."""
    encoded = series.astype(str).map(label_to_idx)
    if encoded.isna().any():
        unknown = sorted(set(series.astype(str)[encoded.isna()].tolist()))
        raise ValueError(f"Unexpected labels encountered: {unknown}; expected {list(label_to_idx)}")
    return encoded.to_numpy(dtype=np.int64)


def confusion_matrix_from_indices(
    y_true_idx: np.ndarray,
    y_pred_idx: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Compute an integer confusion matrix of shape ``(n_classes, n_classes)``."""
    if len(y_true_idx) == 0:
        return np.zeros((n_classes, n_classes), dtype=np.int64)
    flat = y_true_idx * n_classes + y_pred_idx
    return np.bincount(flat, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def metrics_from_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    compute_qwk: bool = False,
) -> dict[str, float]:
    """Compute classification metrics directly from a confusion matrix.

    Results match ``sklearn.metrics`` (``f1_score(..., zero_division=0)``,
    ``accuracy_score``, ``cohen_kappa_score``, and quadratic-weighted kappa).
    """
    n_classes = len(labels)
    total = float(cm.sum())
    if total <= 0:
        out: dict[str, float] = {
            "macro_f1": float("nan"),
            "accuracy": float("nan"),
            "cohen_kappa": float("nan"),
        }
        if compute_qwk:
            out["qwk"] = float("nan")
        for label in labels:
            out[f"f1_{label}"] = float("nan")
        return out

    cm_f = cm.astype(np.float64)
    tp = np.diag(cm_f)
    fp = cm_f.sum(axis=0) - tp
    fn = cm_f.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    f1_per_class = np.where(denom > 0.0, (2.0 * tp) / denom, 0.0)

    accuracy = float(tp.sum() / total)
    macro_f1 = float(np.mean(f1_per_class))

    row_sum = cm_f.sum(axis=1)
    col_sum = cm_f.sum(axis=0)
    expected = np.outer(row_sum, col_sum) / total
    p_e = float(np.trace(expected) / total)
    if abs(1.0 - p_e) > 1e-15:
        cohen_kappa = float((accuracy - p_e) / (1.0 - p_e))
    else:
        cohen_kappa = float("nan")

    out = {
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "cohen_kappa": cohen_kappa,
    }

    if compute_qwk:
        if n_classes > 1:
            idx = np.arange(n_classes, dtype=np.float64)
            weights = ((idx[:, None] - idx[None, :]) ** 2) / float((n_classes - 1) ** 2)
            num = float(np.sum(weights * cm_f))
            den = float(np.sum(weights * expected))
            out["qwk"] = float(1.0 - num / den) if den > 1e-15 else float("nan")
        else:
            out["qwk"] = float("nan")

    for i, label in enumerate(labels):
        out[f"f1_{label}"] = float(f1_per_class[i])

    return out


def _build_cluster_confusion_matrices(
    df: pd.DataFrame,
    labels: list[str],
    cluster_col: str = "conversation_id",
) -> tuple[list[Any], np.ndarray]:
    """Precompute per-cluster confusion matrices in deterministic sorted cluster order."""
    label_to_idx = {label: i for i, label in enumerate(labels)}
    n_classes = len(labels)

    y_true_idx = _encode_labels(df["y_true"], label_to_idx)
    y_pred_idx = _encode_labels(df["y_pred"], label_to_idx)
    clusters = df[cluster_col].to_numpy()

    unique_clusters = sorted(pd.unique(clusters).tolist(), key=str)
    cluster_to_pos = {c: i for i, c in enumerate(unique_clusters)}
    cluster_cms = np.zeros((len(unique_clusters), n_classes, n_classes), dtype=np.int64)

    for c_val, yt, yp in zip(clusters, y_true_idx, y_pred_idx, strict=True):
        cluster_cms[cluster_to_pos[c_val], yt, yp] += 1

    return unique_clusters, cluster_cms


def cluster_bootstrap_ci(
    df: pd.DataFrame,
    labels: list[str],
    task: str,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
    cluster_col: str = "conversation_id",
) -> dict[str, dict[str, float | int]]:
    """Compute conversation-clustered percentile bootstrap confidence intervals.

    Resamples whole ``conversation_id`` clusters with replacement ``n_bootstrap``
    times and returns point estimates, bootstrap means/stds, and percentile CIs
    for ``macro_f1``, ``accuracy``, ``cohen_kappa``, optional ``qwk`` (for
    ``providing_guidance``), and per-class ``f1_<label>``.
    """
    required = {cluster_col, "y_true", "y_pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns for bootstrap: {sorted(missing)}")
    if len(df) == 0:
        raise ValueError("Cannot compute bootstrap CI on an empty DataFrame.")
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")

    compute_qwk = task == "providing_guidance" or len(labels) > 2
    unique_clusters, cluster_cms = _build_cluster_confusion_matrices(
        df, labels=labels, cluster_col=cluster_col
    )
    n_clusters = len(unique_clusters)
    n_rows = int(len(df))

    full_cm = cluster_cms.sum(axis=0)
    point_metrics = metrics_from_confusion_matrix(full_cm, labels=labels, compute_qwk=compute_qwk)
    metric_names = list(point_metrics.keys())

    samples: dict[str, np.ndarray] = {
        m: np.empty(n_bootstrap, dtype=np.float64) for m in metric_names
    }

    rng = np.random.default_rng(seed)
    for b in range(n_bootstrap):
        sampled_idx = rng.integers(0, n_clusters, size=n_clusters)
        counts = np.bincount(sampled_idx, minlength=n_clusters)
        cm_b = np.tensordot(counts, cluster_cms, axes=([0], [0]))
        m_b = metrics_from_confusion_matrix(cm_b, labels=labels, compute_qwk=compute_qwk)
        for m in metric_names:
            samples[m][b] = m_b[m]

    alpha = 1.0 - ci
    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)

    results: dict[str, dict[str, float | int]] = {}
    for m in metric_names:
        vals = samples[m]
        valid = vals[~np.isnan(vals)]
        if len(valid) > 0:
            ci_low = float(np.percentile(valid, low_q))
            ci_high = float(np.percentile(valid, high_q))
            b_mean = float(np.mean(valid))
            b_std = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
        else:
            ci_low = float("nan")
            ci_high = float("nan")
            b_mean = float("nan")
            b_std = float("nan")

        results[m] = {
            "point_estimate": float(point_metrics[m]),
            "bootstrap_mean": b_mean,
            "bootstrap_std": b_std,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "n_clusters": n_clusters,
            "n_rows": n_rows,
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
        }

    return results


def paired_cluster_bootstrap(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    labels: list[str],
    task: str,
    metric: str = "macro_f1",
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
    cluster_col: str = "conversation_id",
) -> dict[str, float | int | bool]:
    """Compare two methods on identical conversations via paired clustered bootstrap.

    Returns observed ``delta = score_a - score_b``, 95% percentile CI, and a
    two-sided bootstrap p-value.
    """
    required = {"row_id", cluster_col, "y_true", "y_pred"}
    for name, frame in [("df_a", df_a), ("df_b", df_b)]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} missing required columns: {sorted(missing)}")

    merged = pd.merge(
        df_a[["row_id", cluster_col, "y_true", "y_pred"]],
        df_b[["row_id", cluster_col, "y_true", "y_pred"]],
        on="row_id",
        suffixes=("_a", "_b"),
        how="inner",
    )
    if len(merged) == 0:
        raise ValueError("No overlapping row_id entries between method A and method B.")

    if not (merged[f"{cluster_col}_a"].astype(str) == merged[f"{cluster_col}_b"].astype(str)).all():
        raise ValueError(f"Mismatched {cluster_col} for identical row_id across methods.")
    if not (merged["y_true_a"].astype(str) == merged["y_true_b"].astype(str)).all():
        raise ValueError("Mismatched y_true labels for identical row_id across methods.")

    compute_qwk = task == "providing_guidance" or len(labels) > 2
    label_to_idx = {label: i for i, label in enumerate(labels)}
    n_classes = len(labels)

    y_true_idx = _encode_labels(merged["y_true_a"], label_to_idx)
    y_pred_a_idx = _encode_labels(merged["y_pred_a"], label_to_idx)
    y_pred_b_idx = _encode_labels(merged["y_pred_b"], label_to_idx)
    clusters = merged[f"{cluster_col}_a"].to_numpy()

    unique_clusters = sorted(pd.unique(clusters).tolist(), key=str)
    cluster_to_pos = {c: i for i, c in enumerate(unique_clusters)}
    n_clusters = len(unique_clusters)
    n_rows = int(len(merged))

    cms_a = np.zeros((n_clusters, n_classes, n_classes), dtype=np.int64)
    cms_b = np.zeros((n_clusters, n_classes, n_classes), dtype=np.int64)
    for c_val, yt, ypa, ypb in zip(clusters, y_true_idx, y_pred_a_idx, y_pred_b_idx, strict=True):
        pos = cluster_to_pos[c_val]
        cms_a[pos, yt, ypa] += 1
        cms_b[pos, yt, ypb] += 1

    full_a = metrics_from_confusion_matrix(cms_a.sum(axis=0), labels=labels, compute_qwk=compute_qwk)
    full_b = metrics_from_confusion_matrix(cms_b.sum(axis=0), labels=labels, compute_qwk=compute_qwk)
    if metric not in full_a:
        raise ValueError(f"Unknown metric '{metric}'. Available: {list(full_a.keys())}")

    score_a = float(full_a[metric])
    score_b = float(full_b[metric])
    observed_delta = score_a - score_b

    deltas = np.empty(n_bootstrap, dtype=np.float64)
    rng = np.random.default_rng(seed)
    for b in range(n_bootstrap):
        sampled_idx = rng.integers(0, n_clusters, size=n_clusters)
        counts = np.bincount(sampled_idx, minlength=n_clusters)
        cm_a_b = np.tensordot(counts, cms_a, axes=([0], [0]))
        cm_b_b = np.tensordot(counts, cms_b, axes=([0], [0]))
        s_a = metrics_from_confusion_matrix(cm_a_b, labels=labels, compute_qwk=compute_qwk)[metric]
        s_b = metrics_from_confusion_matrix(cm_b_b, labels=labels, compute_qwk=compute_qwk)[metric]
        deltas[b] = s_a - s_b

    valid = deltas[~np.isnan(deltas)]
    alpha = 1.0 - ci
    if len(valid) > 0:
        ci_low = float(np.percentile(valid, 100.0 * (alpha / 2.0)))
        ci_high = float(np.percentile(valid, 100.0 * (1.0 - alpha / 2.0)))
        n_valid = len(valid)
        p_le_zero = (float(np.sum(valid <= 0.0)) + 1.0) / (n_valid + 1.0)
        p_ge_zero = (float(np.sum(valid >= 0.0)) + 1.0) / (n_valid + 1.0)
        p_value = float(min(1.0, 2.0 * min(p_le_zero, p_ge_zero)))
        significant = bool(ci_low > 0.0 or ci_high < 0.0)
    else:
        ci_low = float("nan")
        ci_high = float("nan")
        p_value = float("nan")
        significant = False

    return {
        "score_a": score_a,
        "score_b": score_b,
        "delta": float(observed_delta),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "significant_95": significant,
        "n_clusters": n_clusters,
        "n_rows": n_rows,
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
    }


def run_uncertainty_analysis(
    predictions: dict[tuple[str, str, str], pd.DataFrame],
    task_labels: dict[str, list[str]],
    output_dir: Path,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute clustered bootstrap CIs and paired comparisons across all predictions.

    Writes:
      - ``<output_dir>/bootstrap_cis.csv``
      - ``<output_dir>/paired_comparisons.csv``
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ci_rows: list[dict[str, Any]] = []
    for (method, regime, task), df in sorted(predictions.items()):
        labels = task_labels[task]
        ci_dict = cluster_bootstrap_ci(
            df=df,
            labels=labels,
            task=task,
            n_bootstrap=n_bootstrap,
            ci=0.95,
            seed=seed,
        )
        for metric_name, stats in ci_dict.items():
            ci_rows.append(
                {
                    "method": method,
                    "regime": regime,
                    "task": task,
                    "metric": metric_name,
                    **stats,
                }
            )

    bootstrap_df = pd.DataFrame(ci_rows)
    bootstrap_df.to_csv(output_dir / "bootstrap_cis.csv", index=False)

    regimes = sorted({r for _, r, _ in predictions})
    tasks = sorted({t for _, _, t in predictions})

    paired_rows: list[dict[str, Any]] = []
    for regime in regimes:
        for task in tasks:
            labels = task_labels[task]
            for method_a, method_b in METHOD_PAIRS:
                key_a = (method_a, regime, task)
                key_b = (method_b, regime, task)
                if key_a not in predictions or key_b not in predictions:
                    continue
                res = paired_cluster_bootstrap(
                    df_a=predictions[key_a],
                    df_b=predictions[key_b],
                    labels=labels,
                    task=task,
                    metric="macro_f1",
                    n_bootstrap=n_bootstrap,
                    ci=0.95,
                    seed=seed,
                )
                paired_rows.append(
                    {
                        "regime": regime,
                        "task": task,
                        "comparison": f"{method_a} vs {method_b}",
                        "method_a": method_a,
                        "method_b": method_b,
                        "metric": "macro_f1",
                        **res,
                    }
                )

    paired_columns = [
        "regime",
        "task",
        "comparison",
        "method_a",
        "method_b",
        "metric",
        "score_a",
        "score_b",
        "delta",
        "ci_low",
        "ci_high",
        "p_value",
        "significant_95",
        "n_clusters",
        "n_rows",
        "n_bootstrap",
        "seed",
    ]
    paired_df = pd.DataFrame(paired_rows, columns=paired_columns)
    paired_df.to_csv(output_dir / "paired_comparisons.csv", index=False)

    return bootstrap_df, paired_df
