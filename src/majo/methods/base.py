"""Shared prediction schema, label taxonomy, and I/O validation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TASKS: tuple[str, ...] = ("revealing_answer", "providing_guidance")
UNSEEN_REGIME = "unseen_conversations"
# LOFO where held-out conversations still appear in training via other tutor families.
LOFO_OVERLAP_REGIME = "lofo_with_conversation_overlap"
# Family x conversation cross-split: no shared conversation or family between train and test.
LOFO_STRICT_REGIME = "lofo_strict"
REGIMES: tuple[str, ...] = (UNSEEN_REGIME, LOFO_OVERLAP_REGIME, LOFO_STRICT_REGIME)
LOFO_REGIMES: tuple[str, ...] = (LOFO_OVERLAP_REGIME, LOFO_STRICT_REGIME)
METHODS: tuple[str, ...] = ("tfidf", "embeddings", "llm_judge")

TASK_LABELS: dict[str, list[str]] = {
    "revealing_answer": ["No", "Yes"],
    "providing_guidance": ["No", "To some extent", "Yes"],
}

PROB_COLUMNS: dict[str, str] = {
    "No": "prob_No",
    "To some extent": "prob_To some extent",
    "Yes": "prob_Yes",
}

PREDICTION_COLUMNS: list[str] = [
    "method",
    "regime",
    "task",
    "fold_id",
    "held_out_family",
    "row_id",
    "conversation_id",
    "tutor_id",
    "tutor_family",
    "y_true",
    "y_pred",
    "prob_No",
    "prob_To some extent",
    "prob_Yes",
    "confidence",
    "input_mode",
    "raw_rationale",
]


def check_fold_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    regime: str,
    fold_id: str,
    held_out_family: str | None = None,
) -> None:
    """Raise `ValueError` if an outer train/test split violates its regime's isolation rules."""
    if not set(train_df["row_id"]).isdisjoint(set(test_df["row_id"])):
        raise ValueError(f"Row leakage detected in fold {fold_id}")

    if regime in (UNSEEN_REGIME, LOFO_STRICT_REGIME):
        if not set(train_df["conversation_id"]).isdisjoint(set(test_df["conversation_id"])):
            raise ValueError(f"Conversation leakage detected in fold {fold_id}")

    if regime in (LOFO_OVERLAP_REGIME, LOFO_STRICT_REGIME):
        train_families = set(train_df["tutor_family"].unique())
        test_families = set(test_df["tutor_family"].unique())
        if not train_families.isdisjoint(test_families):
            raise ValueError(
                f"Tutor family leakage detected in LOFO fold {fold_id}: "
                f"{train_families & test_families}"
            )
        if held_out_family is not None and held_out_family in train_families:
            raise ValueError(
                f"Held-out family '{held_out_family}' present in training data for {fold_id}"
            )


def get_text_column(input_mode: str) -> str:
    """Map `input_mode` to the corresponding processed dataset text column."""
    if input_mode == "with_context":
        return "text_with_context"
    if input_mode == "response_only":
        return "text_response_only"
    raise ValueError(
        f"Unsupported input_mode={input_mode!r}. Expected 'with_context' or 'response_only'."
    )


def prediction_path(output_dir: str | Path, method: str, regime: str, task: str) -> Path:
    """Return the canonical parquet path for a `(method, regime, task)` prediction table."""
    return Path(output_dir) / f"{method}_{regime}_{task}.parquet"


def validate_predictions(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Validate prediction dataframe schema, labels, uniqueness, and probabilities.

    Returns a copy with columns ordered according to `PREDICTION_COLUMNS`.
    Legacy files without `held_out_family` are backfilled from `tutor_family` for LOFO regimes.
    """
    if task not in TASK_LABELS:
        raise ValueError(f"Unknown task={task!r}. Expected one of {sorted(TASK_LABELS)}.")

    if "held_out_family" not in df.columns and {"regime", "tutor_family"} <= set(df.columns):
        df = df.copy()
        df["held_out_family"] = df["tutor_family"].where(df["regime"].isin(LOFO_REGIMES))

    missing = [col for col in PREDICTION_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Prediction dataframe is missing required columns: {missing}")

    if df.empty:
        raise ValueError("Prediction dataframe must not be empty.")

    validated = df[PREDICTION_COLUMNS].copy()

    # In LOFO regimes the test family is the held-out family; elsewhere nothing is held out.
    is_lofo = validated["regime"].isin(LOFO_REGIMES)
    lofo_mismatch = validated.loc[is_lofo, "held_out_family"].astype(str) != validated.loc[
        is_lofo, "tutor_family"
    ].astype(str)
    if validated.loc[is_lofo, "held_out_family"].isna().any() or lofo_mismatch.any():
        raise ValueError("held_out_family must equal tutor_family for every LOFO prediction row.")
    if validated.loc[~is_lofo, "held_out_family"].notna().any():
        raise ValueError("held_out_family must be null outside LOFO regimes.")

    # Check non-nullness of identifier and label columns
    required_non_null = [
        "method",
        "regime",
        "task",
        "fold_id",
        "row_id",
        "conversation_id",
        "tutor_id",
        "tutor_family",
        "y_true",
        "y_pred",
        "input_mode",
    ]
    for col in required_non_null:
        if validated[col].isna().any():
            raise ValueError(f"Column {col!r} contains null values.")

    if not (validated["task"] == task).all():
        found_tasks = validated["task"].unique().tolist()
        raise ValueError(f"Expected all rows to have task={task!r}, found {found_tasks}.")

    if validated["row_id"].duplicated().any():
        dup_count = int(validated["row_id"].duplicated().sum())
        raise ValueError(
            f"Prediction dataframe has {dup_count} duplicate row_id entries within one regime/task."
        )

    allowed_labels = set(TASK_LABELS[task])
    for col in ("y_true", "y_pred"):
        invalid = set(validated[col].astype(str).unique()) - allowed_labels
        if invalid:
            raise ValueError(
                f"Invalid labels in {col!r} for task {task!r}: {sorted(invalid)}. "
                f"Allowed: {TASK_LABELS[task]}."
            )

    # Validate probabilities if present (probabilistic methods such as tfidf/embeddings)
    active_prob_cols = [PROB_COLUMNS[label] for label in TASK_LABELS[task]]
    for col in PROB_COLUMNS.values():
        validated[col] = pd.to_numeric(validated[col], errors="coerce")
    validated["confidence"] = pd.to_numeric(validated["confidence"], errors="coerce")

    has_any_probs = validated[active_prob_cols].notna().any().any()
    if has_any_probs:
        if validated[active_prob_cols].isna().any().any():
            raise ValueError(
                f"Active probability columns {active_prob_cols} contain partial NaN values."
            )
        probs = validated[active_prob_cols].to_numpy(dtype=float)
        if np.any(probs < -1e-6) or np.any(probs > 1.0 + 1e-6):
            raise ValueError("Probabilities must lie in [0, 1].")
        row_sums = probs.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-4):
            max_err = float(np.max(np.abs(row_sums - 1.0)))
            raise ValueError(f"Active class probabilities must sum to 1.0 (max error={max_err:.6f}).")
        if task == "revealing_answer" and validated["prob_To some extent"].notna().any():
            raise ValueError("prob_To some extent must be NaN for binary task 'revealing_answer'.")
        if validated["confidence"].notna().any():
            conf = validated["confidence"].dropna().to_numpy(dtype=float)
            if np.any(conf < -1e-6) or np.any(conf > 1.0 + 1e-6):
                raise ValueError("Confidence values must lie in [0, 1].")

    return validated


def save_predictions(
    df: pd.DataFrame,
    path: str | Path,
    task: str | None = None,
) -> Path:
    """Validate and save predictions to a Parquet file."""
    if task is None:
        if "task" not in df.columns or df.empty:
            raise ValueError("Cannot infer task from empty dataframe or missing 'task' column.")
        unique_tasks = df["task"].dropna().unique().tolist()
        if len(unique_tasks) != 1:
            raise ValueError(f"Expected a single task in dataframe, found {unique_tasks}.")
        task = str(unique_tasks[0])

    validated = validate_predictions(df, task=task)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    validated.to_parquet(out_path, index=False)
    return out_path


def load_predictions(path: str | Path, validate: bool = False) -> pd.DataFrame:
    """Load a prediction Parquet file, optionally running schema validation."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Prediction file not found: {in_path}")
    df = pd.read_parquet(in_path)
    if validate:
        unique_tasks = df["task"].dropna().unique().tolist()
        if len(unique_tasks) != 1:
            raise ValueError(f"Expected a single task in {in_path}, found {unique_tasks}.")
        return validate_predictions(df, task=str(unique_tasks[0]))
    return df
