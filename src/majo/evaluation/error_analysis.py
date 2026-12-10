"""Error analysis across tutor families, raw label subtypes, and label co-occurrence."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _truncate_text(text: Any, max_chars: int = 240) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3] + "..."


def _compute_dataset_cooccurrence(dataset_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize the empirical co-occurrence of revealing_answer x providing_guidance."""
    total = int(len(dataset_df))
    cells: list[dict[str, Any]] = []
    if total == 0:
        return {"total_rows": 0, "cells": [], "dual_behavior_count": 0, "dual_behavior_share": 0.0}

    grouped = (
        dataset_df.groupby(["revealing_answer", "providing_guidance"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    for _, row in grouped.iterrows():
        rev = str(row["revealing_answer"])
        guid = str(row["providing_guidance"])
        cnt = int(row["count"])
        cells.append(
            {
                "revealing_answer": rev,
                "providing_guidance": guid,
                "count": cnt,
                "share": float(cnt / total),
                "is_dual_behavior": bool(rev == "Yes" and guid in {"Yes", "To some extent"}),
            }
        )

    dual_mask = (dataset_df["revealing_answer"].astype(str) == "Yes") & (
        dataset_df["providing_guidance"].astype(str).isin(["Yes", "To some extent"])
    )
    dual_count = int(dual_mask.sum())
    return {
        "total_rows": total,
        "cells": cells,
        "dual_behavior_count": dual_count,
        "dual_behavior_share": float(dual_count / total),
    }


def _enrich_predictions(pred_df: pd.DataFrame, dataset_df: pd.DataFrame) -> pd.DataFrame:
    """Join prediction rows with ground-truth dataset metadata for error slicing."""
    meta_cols = [
        "row_id",
        "revealing_answer_raw",
        "revealing_answer",
        "providing_guidance",
        "tutor_response",
        "topic",
        "data_source",
    ]
    available_meta = [c for c in meta_cols if c in dataset_df.columns]
    meta = dataset_df[available_meta].drop_duplicates(subset=["row_id"]).rename(
        columns={
            "revealing_answer": "true_revealing_answer",
            "providing_guidance": "true_providing_guidance",
        }
    )
    enriched = pd.merge(pred_df, meta, on="row_id", how="left")
    enriched["is_error"] = enriched["y_true"].astype(str) != enriched["y_pred"].astype(str)
    return enriched


def run_error_analysis(
    predictions: dict[tuple[str, str, str], pd.DataFrame],
    dataset_df: pd.DataFrame,
    output_dir: Path,
    top_k_errors_per_slice: int = 10,
    top_k_disagreements_per_slice: int = 15,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run comprehensive error and disagreement analysis and persist artifacts.

    Writes:
      - ``<output_dir>/error_analysis_summary.json``
      - ``<output_dir>/error_examples.csv``
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    error_by_tutor_family: list[dict[str, Any]] = []
    error_by_tutor_id: list[dict[str, Any]] = []
    error_by_revealing_subtype: list[dict[str, Any]] = []
    error_by_cooccurrence: list[dict[str, Any]] = []
    dual_behavior_comparison: list[dict[str, Any]] = []
    confusion_pairs: list[dict[str, Any]] = []
    example_rows: list[dict[str, Any]] = []

    enriched_map: dict[tuple[str, str, str], pd.DataFrame] = {}

    for (method, regime, task), pred_df in sorted(predictions.items()):
        df = _enrich_predictions(pred_df, dataset_df)
        enriched_map[(method, regime, task)] = df
        total_rows = int(len(df))
        total_errors = int(df["is_error"].sum())

        # 1. Error rates by tutor_family
        for family, grp in df.groupby("tutor_family", sort=True):
            n = int(len(grp))
            n_err = int(grp["is_error"].sum())
            error_by_tutor_family.append(
                {
                    "method": method,
                    "regime": regime,
                    "task": task,
                    "tutor_family": str(family),
                    "n_rows": n,
                    "n_errors": n_err,
                    "error_rate": float(n_err / n) if n > 0 else float("nan"),
                    "accuracy": float(1.0 - n_err / n) if n > 0 else float("nan"),
                }
            )

        # 2. Error rates by tutor_id
        for (tutor_id, family), grp in df.groupby(["tutor_id", "tutor_family"], sort=True):
            n = int(len(grp))
            n_err = int(grp["is_error"].sum())
            error_by_tutor_id.append(
                {
                    "method": method,
                    "regime": regime,
                    "task": task,
                    "tutor_id": str(tutor_id),
                    "tutor_family": str(family),
                    "n_rows": n,
                    "n_errors": n_err,
                    "error_rate": float(n_err / n) if n > 0 else float("nan"),
                    "accuracy": float(1.0 - n_err / n) if n > 0 else float("nan"),
                }
            )

        # 3. Error rates by revealing_answer_raw subtype
        if "revealing_answer_raw" in df.columns:
            for subtype, grp in df.groupby("revealing_answer_raw", sort=True, dropna=False):
                n = int(len(grp))
                n_err = int(grp["is_error"].sum())
                error_by_revealing_subtype.append(
                    {
                        "method": method,
                        "regime": regime,
                        "task": task,
                        "revealing_answer_raw": str(subtype),
                        "n_rows": n,
                        "n_errors": n_err,
                        "error_rate": float(n_err / n) if n > 0 else float("nan"),
                        "accuracy": float(1.0 - n_err / n) if n > 0 else float("nan"),
                    }
                )

        # 4. Error rates by co-occurrence (revealing_answer x providing_guidance)
        if {"true_revealing_answer", "true_providing_guidance"}.issubset(df.columns):
            for (rev, guid), grp in df.groupby(
                ["true_revealing_answer", "true_providing_guidance"], sort=True, dropna=False
            ):
                n = int(len(grp))
                n_err = int(grp["is_error"].sum())
                rev_s = str(rev)
                guid_s = str(guid)
                error_by_cooccurrence.append(
                    {
                        "method": method,
                        "regime": regime,
                        "task": task,
                        "true_revealing_answer": rev_s,
                        "true_providing_guidance": guid_s,
                        "is_dual_behavior": bool(
                            rev_s == "Yes" and guid_s in {"Yes", "To some extent"}
                        ),
                        "n_rows": n,
                        "n_errors": n_err,
                        "error_rate": float(n_err / n) if n > 0 else float("nan"),
                        "accuracy": float(1.0 - n_err / n) if n > 0 else float("nan"),
                    }
                )

            dual_mask = (df["true_revealing_answer"].astype(str) == "Yes") & (
                df["true_providing_guidance"].astype(str).isin(["Yes", "To some extent"])
            )
            dual_df = df[dual_mask]
            non_dual_df = df[~dual_mask]
            dual_rate = float(dual_df["is_error"].mean()) if len(dual_df) > 0 else float("nan")
            non_dual_rate = (
                float(non_dual_df["is_error"].mean()) if len(non_dual_df) > 0 else float("nan")
            )
            dual_behavior_comparison.append(
                {
                    "method": method,
                    "regime": regime,
                    "task": task,
                    "dual_n_rows": int(len(dual_df)),
                    "dual_error_rate": dual_rate,
                    "non_dual_n_rows": int(len(non_dual_df)),
                    "non_dual_error_rate": non_dual_rate,
                    "error_rate_gap": (
                        float(dual_rate - non_dual_rate)
                        if not (np.isnan(dual_rate) or np.isnan(non_dual_rate))
                        else float("nan")
                    ),
                }
            )

        # 5. Most frequent confusion pairs (y_true -> y_pred where y_true != y_pred)
        err_df = df[df["is_error"]]
        if len(err_df) > 0:
            pair_counts = (
                err_df.groupby(["y_true", "y_pred"], sort=True)
                .size()
                .reset_index(name="count")
                .sort_values(by=["count", "y_true", "y_pred"], ascending=[False, True, True])
            )
            for _, row in pair_counts.iterrows():
                cnt = int(row["count"])
                confusion_pairs.append(
                    {
                        "method": method,
                        "regime": regime,
                        "task": task,
                        "y_true": str(row["y_true"]),
                        "y_pred": str(row["y_pred"]),
                        "count": cnt,
                        "share_of_errors": float(cnt / total_errors) if total_errors > 0 else 0.0,
                        "share_of_total": float(cnt / total_rows) if total_rows > 0 else 0.0,
                    }
                )

            # 6a. High-confidence errors
            err_sorted = err_df.copy()
            err_sorted["_conf_sort"] = pd.to_numeric(err_sorted["confidence"], errors="coerce").fillna(-1.0)
            err_sorted = err_sorted.sort_values(
                by=["_conf_sort", "row_id"], ascending=[False, True]
            ).head(top_k_errors_per_slice)

            for _, row in err_sorted.iterrows():
                conf_val = pd.to_numeric(row.get("confidence"), errors="coerce")
                example_rows.append(
                    {
                        "error_type": "high_confidence_error",
                        "regime": regime,
                        "task": task,
                        "method": method,
                        "row_id": str(row["row_id"]),
                        "conversation_id": str(row["conversation_id"]),
                        "tutor_id": str(row["tutor_id"]),
                        "tutor_family": str(row["tutor_family"]),
                        "y_true": str(row["y_true"]),
                        "y_pred": str(row["y_pred"]),
                        "confidence": None if pd.isna(conf_val) else float(conf_val),
                        "revealing_answer_raw": str(row.get("revealing_answer_raw", "")),
                        "true_revealing_answer": str(row.get("true_revealing_answer", "")),
                        "true_providing_guidance": str(row.get("true_providing_guidance", "")),
                        "other_method_preds": "",
                        "raw_rationale": _truncate_text(row.get("raw_rationale", ""), 200),
                        "tutor_response_snippet": _truncate_text(row.get("tutor_response", ""), 240),
                    }
                )

    # 6b. Cross-method disagreements per (regime, task)
    disagreement_summary: list[dict[str, Any]] = []
    regimes = sorted({r for _, r, _ in enriched_map})
    tasks = sorted({t for _, _, t in enriched_map})

    for regime in regimes:
        for task in tasks:
            avail_methods = sorted([m for (m, r, t) in enriched_map if r == regime and t == task])
            if len(avail_methods) < 2:
                continue

            base_m = avail_methods[0]
            base_df = enriched_map[(base_m, regime, task)][
                [
                    "row_id",
                    "conversation_id",
                    "tutor_id",
                    "tutor_family",
                    "y_true",
                    "revealing_answer_raw",
                    "true_revealing_answer",
                    "true_providing_guidance",
                    "tutor_response",
                ]
            ].copy()

            merged = base_df.copy()
            for m in avail_methods:
                mdf = enriched_map[(m, regime, task)][["row_id", "y_pred", "confidence", "raw_rationale"]].rename(
                    columns={
                        "y_pred": f"pred_{m}",
                        "confidence": f"conf_{m}",
                        "raw_rationale": f"rationale_{m}",
                    }
                )
                merged = pd.merge(merged, mdf, on="row_id", how="inner")

            if len(merged) == 0:
                continue

            pred_cols = [f"pred_{m}" for m in avail_methods]
            n_unique_preds = merged[pred_cols].astype(str).nunique(axis=1)
            any_disagree = n_unique_preds > 1

            pairwise_rates: dict[str, float] = {}
            for m_a, m_b in combinations(avail_methods, 2):
                dis = merged[f"pred_{m_a}"].astype(str) != merged[f"pred_{m_b}"].astype(str)
                pairwise_rates[f"{m_a}_vs_{m_b}"] = float(dis.mean())

            disagreement_summary.append(
                {
                    "regime": regime,
                    "task": task,
                    "methods": avail_methods,
                    "n_rows": int(len(merged)),
                    "n_any_disagreement": int(any_disagree.sum()),
                    "any_disagreement_rate": float(any_disagree.mean()),
                    "pairwise_disagreement_rates": pairwise_rates,
                }
            )

            dis_df = merged[any_disagree].copy()
            if len(dis_df) > 0:
                # Prioritize rows with more unique predictions and higher supervised confidence
                conf_cols = [f"conf_{m}" for m in avail_methods]
                dis_df["_max_conf"] = (
                    dis_df[conf_cols]
                    .apply(pd.to_numeric, errors="coerce")
                    .max(axis=1)
                    .fillna(-1.0)
                )
                dis_df["_n_unique"] = n_unique_preds[any_disagree].to_numpy()
                dis_df = dis_df.sort_values(
                    by=["_n_unique", "_max_conf", "row_id"],
                    ascending=[False, False, True],
                ).head(top_k_disagreements_per_slice)

                for _, row in dis_df.iterrows():
                    preds_str = "; ".join(f"{m}={row[f'pred_{m}']}" for m in avail_methods)
                    rationales = [
                        _truncate_text(row[f"rationale_{m}"], 160)
                        for m in avail_methods
                        if pd.notna(row[f"rationale_{m}"]) and str(row[f"rationale_{m}"]).strip()
                    ]
                    max_c = row["_max_conf"]
                    example_rows.append(
                        {
                            "error_type": "method_disagreement",
                            "regime": regime,
                            "task": task,
                            "method": "multi_method",
                            "row_id": str(row["row_id"]),
                            "conversation_id": str(row["conversation_id"]),
                            "tutor_id": str(row["tutor_id"]),
                            "tutor_family": str(row["tutor_family"]),
                            "y_true": str(row["y_true"]),
                            "y_pred": preds_str,
                            "confidence": None if max_c < 0 else float(max_c),
                            "revealing_answer_raw": str(row.get("revealing_answer_raw", "")),
                            "true_revealing_answer": str(row.get("true_revealing_answer", "")),
                            "true_providing_guidance": str(row.get("true_providing_guidance", "")),
                            "other_method_preds": preds_str,
                            "raw_rationale": " | ".join(rationales),
                            "tutor_response_snippet": _truncate_text(
                                row.get("tutor_response", ""), 240
                            ),
                        }
                    )

    example_columns = [
        "error_type",
        "regime",
        "task",
        "method",
        "row_id",
        "conversation_id",
        "tutor_id",
        "tutor_family",
        "y_true",
        "y_pred",
        "confidence",
        "revealing_answer_raw",
        "true_revealing_answer",
        "true_providing_guidance",
        "other_method_preds",
        "raw_rationale",
        "tutor_response_snippet",
    ]
    examples_df = pd.DataFrame(example_rows, columns=example_columns)
    examples_df.to_csv(output_dir / "error_examples.csv", index=False)

    summary: dict[str, Any] = {
        "dataset_cooccurrence": _compute_dataset_cooccurrence(dataset_df),
        "error_by_tutor_family": error_by_tutor_family,
        "error_by_tutor_id": error_by_tutor_id,
        "error_by_revealing_subtype": error_by_revealing_subtype,
        "error_by_cooccurrence": error_by_cooccurrence,
        "dual_behavior_comparison": dual_behavior_comparison,
        "confusion_pairs": confusion_pairs,
        "disagreement_summary": disagreement_summary,
    }
    with open(output_dir / "error_analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary, examples_df
