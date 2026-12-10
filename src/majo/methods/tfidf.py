"""Method 1: TF-IDF + Logistic Regression with leakage-free inner CV."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from majo.config import ExperimentConfig, load_config
from majo.data.splits import iter_inner_cv_indices, load_splits
from majo.methods.base import (
    PREDICTION_COLUMNS,
    REGIMES,
    TASK_LABELS,
    TASKS,
    get_text_column,
    prediction_path,
    save_predictions,
    validate_predictions,
)

logger = logging.getLogger(__name__)

METHOD_NAME = "tfidf"

DEFAULT_TFIDF_PARAM_GRID: dict[str, list[Any]] = {
    "ngram_range": [(1, 1), (1, 2)],
    "min_df": [1, 2],
    "C": [0.1, 1.0, 5.0],
    "class_weight": [None, "balanced"],
}


def _build_vectorizer(ngram_range: tuple[int, int], min_df: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=tuple(ngram_range),
        min_df=min_df,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
        max_features=20000,
    )


def _score_inner_task(
    X_train: list[str],
    y_train: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    ngram_range: tuple[int, int],
    min_df: int,
    c_options: list[float],
    cw_options: list[str | None],
    labels: list[str],
    seed: int,
) -> dict[tuple[float, str | None], float] | None:
    """Score every (C, class_weight) for one inner split and vectorizer setting.

    Returns None when the vectorizer cannot be fit (e.g. empty vocabulary on tiny data).
    """
    vec = _build_vectorizer(ngram_range, min_df)
    try:
        X_tr_mat = vec.fit_transform([X_train[i] for i in tr_idx])
    except ValueError:
        return None
    X_va_mat = vec.transform([X_train[i] for i in va_idx])
    y_inner_tr = y_train[tr_idx]
    y_inner_va = y_train[va_idx]

    scores: dict[tuple[float, str | None], float] = {}
    for c_val in c_options:
        for cw in cw_options:
            clf = _build_classifier(c_val, cw, seed)
            clf.fit(X_tr_mat, y_inner_tr)
            y_hat = clf.predict(X_va_mat)
            scores[(c_val, cw)] = float(
                f1_score(y_inner_va, y_hat, labels=labels, average="macro", zero_division=0)
            )
    return scores


_LOGREG_SUPPORTS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _build_classifier(C: float, class_weight: str | None, seed: int) -> LogisticRegression:
    kwargs: dict[str, Any] = {
        "class_weight": class_weight,
        "max_iter": 1000,
        "random_state": seed,
        "solver": "lbfgs",
    }
    if _LOGREG_SUPPORTS_ALPHA:
        kwargs["alpha"] = 1.0 / float(C)
    else:
        kwargs["C"] = float(C)
    return LogisticRegression(**kwargs)


def _format_probability_columns(
    proba: np.ndarray,
    classes: np.ndarray,
    task: str,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Map model probabilities onto canonical TASK_LABELS columns."""
    labels = TASK_LABELS[task]
    n_rows = proba.shape[0]
    class_to_idx = {str(cls): i for i, cls in enumerate(classes)}

    label_probs = np.zeros((n_rows, len(labels)), dtype=np.float64)
    for col_idx, label in enumerate(labels):
        if label in class_to_idx:
            label_probs[:, col_idx] = proba[:, class_to_idx[label]]

    row_sums = label_probs.sum(axis=1, keepdims=True)
    nonzero = row_sums[:, 0] > 0
    label_probs[nonzero] = label_probs[nonzero] / row_sums[nonzero]
    if not np.all(nonzero):
        label_probs[~nonzero] = 1.0 / len(labels)

    pred_indices = np.argmax(label_probs, axis=1)
    y_pred = np.asarray([labels[i] for i in pred_indices], dtype=object)
    confidence = np.max(label_probs, axis=1)

    prob_cols: dict[str, np.ndarray] = {
        "prob_No": np.full(n_rows, np.nan, dtype=np.float64),
        "prob_To some extent": np.full(n_rows, np.nan, dtype=np.float64),
        "prob_Yes": np.full(n_rows, np.nan, dtype=np.float64),
    }
    for col_idx, label in enumerate(labels):
        prob_cols[f"prob_{label}"] = label_probs[:, col_idx]

    return y_pred, prob_cols, confidence


def fit_predict_tfidf_fold(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    regime: str,
    task: str,
    fold_id: str,
    input_mode: str,
    n_inner_folds: int = 5,
    seed: int = 42,
    held_out_family: str | None = None,
    param_grid: dict[str, list[Any]] | None = None,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, dict[str, Any], Pipeline]:
    """Tune and fit TF-IDF + LogisticRegression strictly on train_df, then predict test_df."""
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Strict leakage guards
    train_rows = set(train_df["row_id"])
    test_rows = set(test_df["row_id"])
    if not train_rows.isdisjoint(test_rows):
        raise ValueError(f"Row leakage detected in fold {fold_id}")

    if regime == "unseen_conversations":
        if not set(train_df["conversation_id"]).isdisjoint(set(test_df["conversation_id"])):
            raise ValueError(f"Conversation leakage detected in fold {fold_id}")
    elif regime == "lofo_tutor_families":
        test_families = set(test_df["tutor_family"].unique())
        train_families = set(train_df["tutor_family"].unique())
        if not train_families.isdisjoint(test_families):
            raise ValueError(
                f"Tutor family leakage detected in LOFO fold {fold_id}: "
                f"{train_families & test_families}"
            )
        if held_out_family is not None and held_out_family in train_families:
            raise ValueError(
                f"Held-out family '{held_out_family}' present in training data for {fold_id}"
            )

    text_col = get_text_column(input_mode)
    X_train = train_df[text_col].fillna("").astype(str).tolist()
    y_train = train_df[task].astype(str).to_numpy()
    X_test = test_df[text_col].fillna("").astype(str).tolist()
    y_test = test_df[task].astype(str).to_numpy()

    labels = TASK_LABELS[task]
    grid = param_grid or DEFAULT_TFIDF_PARAM_GRID
    ngram_options = [tuple(ng) for ng in grid["ngram_range"]]
    min_df_options = list(grid["min_df"])
    c_options = list(grid["C"])
    cw_options = list(grid["class_weight"])

    n_unique_convs = int(train_df["conversation_id"].nunique())
    effective_inner_folds = max(2, min(n_inner_folds, n_unique_convs))
    inner_splits = list(
        iter_inner_cv_indices(
            train_df,
            target_col=task,
            n_splits=effective_inner_folds,
            seed=seed,
        )
    )
    if not inner_splits:
        raise ValueError(f"Inner CV produced no splits for fold {fold_id}")

    # Verify zero conversation overlap inside every inner CV split
    conv_ids = train_df["conversation_id"].to_numpy()
    for inner_idx, (tr_idx, va_idx) in enumerate(inner_splits):
        if not set(conv_ids[tr_idx]).isdisjoint(set(conv_ids[va_idx])):
            raise ValueError(
                f"Inner CV conversation leakage in fold {fold_id}, inner split {inner_idx}"
            )

    # Accumulate scores per hyperparameter tuple; fit vectorizer strictly per inner train fold
    score_accumulator: dict[tuple[tuple[int, int], int, float, str | None], list[float]] = {
        (ng, min_df, c_val, cw): []
        for ng in ngram_options
        for min_df in min_df_options
        for c_val in c_options
        for cw in cw_options
    }

    # One task per (inner split, ngram, min_df); each fits its own vectorizer on the inner train fold.
    inner_tasks: list[tuple[int, tuple[int, int], int]] = []
    for split_idx, (tr_idx, _va_idx) in enumerate(inner_splits):
        if len(np.unique(y_train[tr_idx])) < 2:
            for key in score_accumulator:
                score_accumulator[key].append(0.0)
            continue
        inner_tasks.extend(
            (split_idx, ng, min_df) for ng in ngram_options for min_df in min_df_options
        )

    results = Parallel(n_jobs=n_jobs)(
        delayed(_score_inner_task)(
            X_train=X_train,
            y_train=y_train,
            tr_idx=inner_splits[split_idx][0],
            va_idx=inner_splits[split_idx][1],
            ngram_range=ng,
            min_df=min_df,
            c_options=c_options,
            cw_options=cw_options,
            labels=labels,
            seed=seed,
        )
        for split_idx, ng, min_df in inner_tasks
    )
    for (_split_idx, ng, min_df), scores in zip(inner_tasks, results, strict=True):
        if scores is None:
            continue
        for (c_val, cw), score in scores.items():
            score_accumulator[(ng, min_df, c_val, cw)].append(score)

    best_key: tuple[tuple[int, int], int, float, str | None] | None = None
    best_score = -1.0
    for key, scores in score_accumulator.items():
        if len(scores) != len(inner_splits):
            continue
        mean_score = float(np.mean(scores))
        if mean_score > best_score:
            best_score = mean_score
            best_key = key

    if best_key is None:
        # Fallback if every min_df > 1 failed on tiny synthetic data
        best_key = ((1, 1), 1, 1.0, None)
        best_score = 0.0

    best_ng, best_min_df, best_c, best_cw = best_key
    best_pipe = Pipeline(
        [
            ("tfidf", _build_vectorizer(best_ng, best_min_df)),
            ("clf", _build_classifier(best_c, best_cw, seed)),
        ]
    )
    best_pipe.fit(X_train, y_train)

    proba = best_pipe.predict_proba(X_test)
    clf_classes = best_pipe.named_steps["clf"].classes_
    y_pred, prob_cols, confidence = _format_probability_columns(proba, clf_classes, task)

    pred_df = pd.DataFrame(
        {
            "method": METHOD_NAME,
            "regime": regime,
            "task": task,
            "fold_id": fold_id,
            "row_id": test_df["row_id"].to_numpy(),
            "conversation_id": test_df["conversation_id"].to_numpy(),
            "tutor_id": test_df["tutor_id"].to_numpy(),
            "tutor_family": test_df["tutor_family"].to_numpy(),
            "y_true": y_test,
            "y_pred": y_pred,
            "prob_No": prob_cols["prob_No"],
            "prob_To some extent": prob_cols["prob_To some extent"],
            "prob_Yes": prob_cols["prob_Yes"],
            "confidence": confidence,
            "input_mode": input_mode,
            "raw_rationale": None,
        },
        columns=PREDICTION_COLUMNS,
    )

    summary = {
        "regime": regime,
        "task": task,
        "fold_id": fold_id,
        "held_out_family": held_out_family,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_inner_folds": int(len(inner_splits)),
        "best_params": {
            "ngram_range": list(best_ng),
            "min_df": int(best_min_df),
            "C": float(best_c),
            "class_weight": best_cw,
        },
        "best_inner_macro_f1": round(float(best_score), 6),
        "vocab_size": int(len(best_pipe.named_steps["tfidf"].vocabulary_)),
    }

    return pred_df, summary, best_pipe


def run_tfidf(
    config: ExperimentConfig,
    df: pd.DataFrame | None = None,
    splits: dict[str, Any] | None = None,
    input_mode: str | None = None,
    regimes: list[str] | tuple[str, ...] | None = None,
    tasks: list[str] | tuple[str, ...] | None = None,
    param_grid: dict[str, list[Any]] | None = None,
) -> dict[tuple[str, str], pd.DataFrame]:
    """Run TF-IDF + LogisticRegression across all configured regimes, tasks, and folds."""
    predictions_dir = Path(config.paths.predictions_dir)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    resolved_input_mode = input_mode or config.input_mode
    seed = int(config.seed)
    n_inner_folds = int(config.n_inner_folds)

    if df is None:
        df = pd.read_parquet(config.processed_dataset_path)

    if splits is None:
        splits = load_splits(config.splits_path)

    active_regimes = tuple(regimes) if regimes is not None else tuple(config.regimes)
    active_tasks = tuple(tasks) if tasks is not None else tuple(config.tasks)

    results: dict[tuple[str, str], pd.DataFrame] = {}
    fold_summaries: list[dict[str, Any]] = []

    for regime in active_regimes:
        if regime not in splits:
            raise KeyError(f"Regime '{regime}' not found in splits (available: {list(splits)})")
        folds = splits[regime]

        for task in active_tasks:
            if task not in TASK_LABELS:
                raise KeyError(f"Unknown task '{task}' (available: {list(TASK_LABELS)})")

            fold_preds: list[pd.DataFrame] = []
            for fold in folds:
                fold_id = str(fold["fold_id"])
                train_ids = set(fold["train_row_ids"])
                test_ids = set(fold["test_row_ids"])
                held_out_family = fold.get("held_out_family")

                train_df = df[df["row_id"].isin(train_ids)].copy()
                test_df = df[df["row_id"].isin(test_ids)].copy()

                if train_df.empty or test_df.empty:
                    logger.warning("Skipping empty fold %s (%s/%s)", fold_id, regime, task)
                    continue

                fold_pred_df, summary, _ = fit_predict_tfidf_fold(
                    train_df,
                    test_df,
                    regime=regime,
                    task=task,
                    fold_id=fold_id,
                    input_mode=resolved_input_mode,
                    n_inner_folds=n_inner_folds,
                    seed=seed,
                    held_out_family=held_out_family,
                    param_grid=param_grid,
                )
                fold_preds.append(fold_pred_df)
                fold_summaries.append(summary)

            combined = pd.concat(fold_preds, ignore_index=True)
            validate_predictions(combined, task)
            out_path = prediction_path(predictions_dir, METHOD_NAME, regime, task)
            save_predictions(combined, out_path)
            logger.info("Saved %s predictions (%d rows) to %s", METHOD_NAME, len(combined), out_path)
            results[(regime, task)] = combined

    summary_payload = {
        "method": METHOD_NAME,
        "input_mode": resolved_input_mode,
        "seed": seed,
        "n_inner_folds": n_inner_folds,
        "folds": fold_summaries,
    }
    summary_path = predictions_dir / "tfidf_tuning_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    logger.info("Saved TF-IDF tuning summary to %s", summary_path)

    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Method 1 (TF-IDF + Logistic Regression) with inner CV."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiment.yaml"),
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--input-mode",
        type=str,
        choices=["with_context", "response_only"],
        default=None,
        help="Override text input mode from config.",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=list(REGIMES),
        default=None,
        help="Subset of evaluation regimes to run.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=list(TASKS),
        default=None,
        help="Subset of classification tasks to run.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    config = load_config(args.config)
    run_tfidf(
        config,
        input_mode=args.input_mode,
        regimes=args.regimes,
        tasks=args.tasks,
    )


if __name__ == "__main__":
    main()
