"""Method 2: Frozen Semantic Embeddings (HF Inference / Local) + Logistic Regression."""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

METHOD_NAME = "embeddings"

DEFAULT_EMBEDDING_PARAM_GRID: dict[str, list[Any]] = {
    "C": [0.01, 0.1, 1.0, 5.0, 10.0],
    "class_weight": [None, "balanced"],
}

NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404, 422}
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


def _score_inner_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    c_options: list[float],
    cw_options: list[str | None],
    labels: list[str],
    seed: int,
) -> dict[tuple[float, str | None], float]:
    """Score every (C, class_weight) on one inner split; the scaler is fit on the inner train fold only."""
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train[tr_idx])
    X_va_scaled = scaler.transform(X_train[va_idx])
    y_inner_tr = y_train[tr_idx]
    y_inner_va = y_train[va_idx]

    scores: dict[tuple[float, str | None], float] = {}
    for c_val in c_options:
        for cw in cw_options:
            clf = _build_classifier(c_val, cw, seed)
            clf.fit(X_tr_scaled, y_inner_tr)
            y_hat = clf.predict(X_va_scaled)
            scores[(c_val, cw)] = float(
                f1_score(y_inner_va, y_hat, labels=labels, average="macro", zero_division=0)
            )
    return scores


def _release_gpu_model(model: Any) -> None:
    """Free GPU memory held by a local model so later stages (e.g. vLLM) can use the GPU."""
    try:
        model.to("cpu")
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def slugify_model_name(model_name: str) -> str:
    """Convert a Hugging Face model identifier into a filesystem-safe slug."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("_")


def text_cache_key(model_name: str, text: str) -> str:
    """Deterministic SHA256 cache key bound to both model name and text content."""
    payload = f"{model_name}\0{text}".encode()
    return hashlib.sha256(payload).hexdigest()


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization (independent per sample, zero cross-sample leakage)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (arr / norms).astype(np.float32)


def _coerce_batch_embeddings(raw: Any, expected_batch_size: int) -> np.ndarray:
    """Coerce HF feature_extraction output into a 2D float32 (batch_size, dim) array."""
    arr = np.asarray(raw, dtype=np.float32)

    if expected_batch_size == 1:
        if arr.ndim == 1:
            return arr.reshape(1, -1)
        if arr.ndim == 2:
            if arr.shape[0] == 1:
                return arr
            # Token-level embeddings (seq_len, dim) for a single text -> mean pool
            return arr.mean(axis=0, keepdims=True)
        if arr.ndim == 3:
            # (1, seq_len, dim) -> mean pool over tokens
            return arr.mean(axis=1)

    if arr.ndim == 2 and arr.shape[0] == expected_batch_size:
        return arr
    if arr.ndim == 3 and arr.shape[0] == expected_batch_size:
        # (batch_size, seq_len, dim) -> mean pool over sequence dimension
        return arr.mean(axis=1)

    # Handle ragged list of token-level embeddings returned per item
    if isinstance(raw, (list, tuple)) and len(raw) == expected_batch_size:
        pooled = []
        for item in raw:
            item_arr = np.asarray(item, dtype=np.float32)
            if item_arr.ndim == 1:
                pooled.append(item_arr)
            elif item_arr.ndim == 2:
                pooled.append(item_arr.mean(axis=0))
            elif item_arr.ndim == 3:
                pooled.append(item_arr.mean(axis=(0, 1)))
            else:
                raise ValueError(f"Unexpected item embedding shape: {item_arr.shape}")
        return np.vstack(pooled).astype(np.float32)

    raise ValueError(
        f"Unexpected feature_extraction output shape {arr.shape} "
        f"for batch size {expected_batch_size}"
    )


def _is_non_retryable_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code in NON_RETRYABLE_STATUS_CODES:
        return True
    return isinstance(exc, (ValueError, TypeError))


def _create_hf_client(
    provider: str | None = "auto",
    timeout: float | None = None,
) -> Any:
    """Instantiate Hugging Face InferenceClient using HF_TOKEN from environment."""
    load_dotenv(override=False)
    from huggingface_hub import InferenceClient

    token = os.getenv("HF_TOKEN")
    kwargs: dict[str, Any] = {}
    if token:
        kwargs["token"] = token

    sig = inspect.signature(InferenceClient.__init__)
    if provider and "provider" in sig.parameters:
        kwargs["provider"] = provider
    if timeout is not None and "timeout" in sig.parameters:
        kwargs["timeout"] = timeout

    return InferenceClient(**kwargs)


def _load_embedding_cache(cache_path: Path) -> dict[str, np.ndarray]:
    if not cache_path.exists():
        return {}
    with np.load(cache_path, allow_pickle=False) as data:
        keys = data["keys"]
        embeddings = data["embeddings"]
    return {str(k): embeddings[i].astype(np.float32) for i, k in enumerate(keys)}


def _save_embedding_cache(cache_path: Path, cache: dict[str, np.ndarray], model_name: str) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_keys = sorted(cache.keys())
    if not sorted_keys:
        return
    matrix = np.vstack([cache[k] for k in sorted_keys]).astype(np.float32)
    keys_arr = np.asarray(sorted_keys, dtype=str)

    fd, tmp_name = tempfile.mkstemp(prefix=".emb_cache_", suffix=".npz", dir=str(cache_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(
                f,
                keys=keys_arr,
                embeddings=matrix,
                model_name=np.asarray(model_name, dtype=str),
            )
        os.replace(tmp_path, cache_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _fetch_hf_batch_with_retry(
    client: Any,
    batch_texts: list[str],
    *,
    model_name: str,
    max_retries: int = 5,
    retry_base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> np.ndarray:
    """Call client.feature_extraction on a batch with exponential backoff retries."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            raw = client.feature_extraction(batch_texts, model=model_name)
            return _coerce_batch_embeddings(raw, expected_batch_size=len(batch_texts))
        except Exception as exc:
            last_exc = exc
            if _is_non_retryable_error(exc) or attempt >= max_retries:
                raise
            delay = retry_base_delay * (2**attempt)
            logger.warning(
                "HF feature_extraction failed (attempt %d/%d): %s; retrying in %.2fs",
                attempt + 1,
                max_retries + 1,
                exc,
                delay,
            )
            if delay > 0:
                sleep_fn(delay)

    assert last_exc is not None
    raise last_exc


def extract_embeddings(
    texts: Sequence[str],
    *,
    model_name: str,
    input_mode: str,
    cache_dir: Path,
    backend: str = "hf_inference",
    provider: str | None = "auto",
    client: Any | None = None,
    batch_size: int = 32,
    max_retries: int = 5,
    retry_base_delay: float = 1.0,
    timeout: float | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract L2-normalized frozen embeddings with deterministic SHA256 disk caching."""
    if not texts:
        raise ValueError("Cannot extract embeddings for empty text sequence")
    if backend not in {"hf_inference", "local"}:
        raise ValueError(f"Unsupported embedding backend '{backend}' (use 'hf_inference' or 'local')")

    model_slug = slugify_model_name(model_name)
    cache_path = Path(cache_dir) / "embeddings" / f"{model_slug}_{input_mode}.npz"
    cache = _load_embedding_cache(cache_path)

    text_list = ["" if t is None else str(t) for t in texts]
    all_keys = [text_cache_key(model_name, t) for t in text_list]

    # Deduplicate missing texts while preserving deterministic order
    missing_pairs: list[tuple[str, str]] = []
    seen_missing: set[str] = set()
    for key, text in zip(all_keys, text_list, strict=True):
        if key not in cache and key not in seen_missing:
            missing_pairs.append((key, text))
            seen_missing.add(key)

    n_unique = len(set(all_keys))
    n_cache_hits = n_unique - len(missing_pairs)
    n_api_batches = 0

    if missing_pairs:
        if backend == "hf_inference":
            active_client = (
                client
                if client is not None
                else _create_hf_client(provider=provider, timeout=timeout)
            )
            for start in range(0, len(missing_pairs), batch_size):
                chunk = missing_pairs[start : start + batch_size]
                chunk_keys = [k for k, _ in chunk]
                chunk_texts = [t for _, t in chunk]
                raw_vecs = _fetch_hf_batch_with_retry(
                    active_client,
                    chunk_texts,
                    model_name=model_name,
                    max_retries=max_retries,
                    retry_base_delay=retry_base_delay,
                    sleep_fn=sleep_fn,
                )
                norm_vecs = l2_normalize(raw_vecs)
                for key, vec in zip(chunk_keys, norm_vecs, strict=True):
                    cache[key] = vec
                n_api_batches += 1
        else:
            # Optional local backend: lazy import sentence_transformers only when explicitly requested
            from sentence_transformers import SentenceTransformer

            st_model = SentenceTransformer(model_name)
            device = str(getattr(st_model, "device", "unknown"))
            gpu_name = ""
            if device.startswith("cuda"):
                try:
                    import torch

                    gpu_name = f" ({torch.cuda.get_device_name(st_model.device)})"
                except Exception:  # logging only; never fail the stage over it
                    pass
            logger.info(
                "Encoding %d texts with %s on device=%s%s",
                len(missing_pairs),
                model_name,
                device,
                gpu_name,
            )
            missing_texts = [t for _, t in missing_pairs]
            encoded = st_model.encode(
                missing_texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=False,
            )
            norm_vecs = l2_normalize(np.asarray(encoded, dtype=np.float32))
            for (key, _), vec in zip(missing_pairs, norm_vecs, strict=True):
                cache[key] = vec
            n_api_batches = int(np.ceil(len(missing_pairs) / max(1, batch_size)))
            _release_gpu_model(st_model)
            del st_model

        _save_embedding_cache(cache_path, cache, model_name=model_name)

    embeddings = np.vstack([cache[k] for k in all_keys]).astype(np.float32)
    # Ensure exact unit L2 norm even if loaded from cache
    embeddings = l2_normalize(embeddings)

    stats = {
        "backend": backend,
        "model_name": model_name,
        "cache_path": str(cache_path),
        "n_texts": int(len(text_list)),
        "n_unique_texts": int(n_unique),
        "n_cache_hits": int(n_cache_hits),
        "n_computed": int(len(missing_pairs)),
        "n_batches": int(n_api_batches),
        "embedding_dim": int(embeddings.shape[1]),
    }
    return embeddings, stats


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


def fit_predict_embeddings_fold(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train: np.ndarray,
    X_test: np.ndarray,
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
    """Tune and fit StandardScaler + LogisticRegression strictly on train_df, then predict test_df."""
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    X_train = np.asarray(X_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)

    if len(train_df) != X_train.shape[0] or len(test_df) != X_test.shape[0]:
        raise ValueError("Embedding matrix row count must match train_df / test_df lengths")

    # Strict leakage guards
    if not set(train_df["row_id"]).isdisjoint(set(test_df["row_id"])):
        raise ValueError(f"Row leakage detected in fold {fold_id}")

    if regime == "unseen_conversations":
        if not set(train_df["conversation_id"]).isdisjoint(set(test_df["conversation_id"])):
            raise ValueError(f"Conversation leakage detected in fold {fold_id}")
    elif regime == "lofo_tutor_families":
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

    y_train = train_df[task].astype(str).to_numpy()
    y_test = test_df[task].astype(str).to_numpy()
    labels = TASK_LABELS[task]

    grid = param_grid or DEFAULT_EMBEDDING_PARAM_GRID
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

    conv_ids = train_df["conversation_id"].to_numpy()
    for inner_idx, (tr_idx, va_idx) in enumerate(inner_splits):
        if not set(conv_ids[tr_idx]).isdisjoint(set(conv_ids[va_idx])):
            raise ValueError(
                f"Inner CV conversation leakage in fold {fold_id}, inner split {inner_idx}"
            )

    score_accumulator: dict[tuple[float, str | None], list[float]] = {
        (c_val, cw): [] for c_val in c_options for cw in cw_options
    }

    valid_splits: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in inner_splits:
        if len(np.unique(y_train[tr_idx])) < 2:
            for key in score_accumulator:
                score_accumulator[key].append(0.0)
            continue
        valid_splits.append((tr_idx, va_idx))

    results = Parallel(n_jobs=n_jobs)(
        delayed(_score_inner_split)(
            X_train=X_train,
            y_train=y_train,
            tr_idx=tr_idx,
            va_idx=va_idx,
            c_options=c_options,
            cw_options=cw_options,
            labels=labels,
            seed=seed,
        )
        for tr_idx, va_idx in valid_splits
    )
    for scores in results:
        for key, score in scores.items():
            score_accumulator[key].append(score)

    best_key: tuple[float, str | None] = (1.0, None)
    best_score = -1.0
    for key, scores in score_accumulator.items():
        if not scores:
            continue
        mean_score = float(np.mean(scores))
        if mean_score > best_score:
            best_score = mean_score
            best_key = key

    best_c, best_cw = best_key
    best_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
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
            "C": float(best_c),
            "class_weight": best_cw,
        },
        "best_inner_macro_f1": round(float(best_score), 6),
    }

    return pred_df, summary, best_pipe


def run_embeddings(
    config: ExperimentConfig,
    df: pd.DataFrame | None = None,
    splits: dict[str, Any] | None = None,
    input_mode: str | None = None,
    backend: str | None = None,
    client: Any | None = None,
    limit: int | None = None,
    regimes: list[str] | tuple[str, ...] | None = None,
    tasks: list[str] | tuple[str, ...] | None = None,
    batch_size: int | None = None,
    max_retries: int | None = None,
    retry_base_delay: float | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    param_grid: dict[str, list[Any]] | None = None,
) -> dict[tuple[str, str], pd.DataFrame]:
    """Extract frozen embeddings and train StandardScaler + LogisticRegression per fold."""
    cache_dir = Path(config.paths.cache_dir)
    predictions_dir = Path(config.paths.predictions_dir)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    resolved_input_mode = input_mode or config.input_mode
    resolved_backend = backend or config.embedding_backend
    model_name = config.hf_embedding_model
    provider = config.hf_provider
    seed = int(config.seed)
    n_inner_folds = int(config.n_inner_folds)
    resolved_batch_size = int(
        batch_size if batch_size is not None else config.hf.embedding_batch_size
    )
    resolved_max_retries = int(
        max_retries if max_retries is not None else config.hf.max_retries
    )
    resolved_retry_delay = float(
        retry_base_delay if retry_base_delay is not None else config.hf.retry_base_delay
    )
    timeout = float(config.hf.timeout_seconds)

    if df is None:
        df = pd.read_parquet(config.processed_dataset_path)

    if splits is None:
        splits = load_splits(config.splits_path)

    if limit is not None and limit > 0 and limit < len(df):
        df = df.iloc[:limit].copy().reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    text_col = get_text_column(resolved_input_mode)
    all_texts = df[text_col].fillna("").astype(str).tolist()
    embeddings, emb_stats = extract_embeddings(
        all_texts,
        model_name=model_name,
        input_mode=resolved_input_mode,
        cache_dir=cache_dir,
        backend=resolved_backend,
        provider=provider,
        client=client,
        batch_size=resolved_batch_size,
        max_retries=resolved_max_retries,
        retry_base_delay=resolved_retry_delay,
        timeout=timeout,
        sleep_fn=sleep_fn,
    )
    row_id_to_idx = {str(rid): idx for idx, rid in enumerate(df["row_id"].astype(str))}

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
                train_ids = [str(r) for r in fold["train_row_ids"] if str(r) in row_id_to_idx]
                test_ids = [str(r) for r in fold["test_row_ids"] if str(r) in row_id_to_idx]
                held_out_family = fold.get("held_out_family")

                if not train_ids or not test_ids:
                    logger.warning("Skipping empty fold %s (%s/%s)", fold_id, regime, task)
                    continue

                train_indices = [row_id_to_idx[r] for r in train_ids]
                test_indices = [row_id_to_idx[r] for r in test_ids]

                train_df = df.iloc[train_indices].copy().reset_index(drop=True)
                test_df = df.iloc[test_indices].copy().reset_index(drop=True)

                if train_df[task].nunique() < 2 or train_df["conversation_id"].nunique() < 2:
                    logger.warning(
                        "Skipping fold %s (%s/%s): insufficient classes or conversations after limit",
                        fold_id,
                        regime,
                        task,
                    )
                    continue

                fold_pred_df, summary, _ = fit_predict_embeddings_fold(
                    train_df,
                    test_df,
                    embeddings[train_indices],
                    embeddings[test_indices],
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

            if not fold_preds:
                logger.warning("No folds produced predictions for (%s, %s)", regime, task)
                continue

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
        "embedding_extraction": emb_stats,
        "folds": fold_summaries,
    }
    summary_path = predictions_dir / "embeddings_tuning_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    logger.info("Saved embeddings tuning summary to %s", summary_path)

    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Method 2 (Frozen Semantic Embeddings + Logistic Regression)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiment.yaml"),
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["hf_inference", "local"],
        default=None,
        help="Embedding backend override (default from config: hf_inference).",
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
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit for quick partial embedding runs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size override for embedding extraction requests.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    config = load_config(args.config)
    run_embeddings(
        config,
        input_mode=args.input_mode,
        backend=args.backend,
        limit=args.limit,
        regimes=args.regimes,
        tasks=args.tasks,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
