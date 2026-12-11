"""Unit tests for Method 1 (TF-IDF) and Method 2 (Frozen Semantic Embeddings)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from majo.config import ExperimentConfig
from majo.data.splits import iter_inner_cv_indices
from majo.methods import embeddings as emb_mod
from majo.methods import tfidf as tfidf_mod
from majo.methods.base import REGIMES, TASK_LABELS, prediction_path, validate_predictions
from majo.methods.embeddings import (
    extract_embeddings,
    fit_predict_embeddings_fold,
    run_embeddings,
    slugify_model_name,
)
from majo.methods.tfidf import fit_predict_tfidf_fold, run_tfidf


class MockHFEmbeddingClient:
    """Offline mock of huggingface_hub.InferenceClient.feature_extraction."""

    def __init__(
        self,
        dim: int = 16,
        fail_first_n: int = 0,
        return_3d_tokens: bool = False,
        non_retryable_status: int | None = None,
    ) -> None:
        self.dim = dim
        self.fail_first_n = fail_first_n
        self.return_3d_tokens = return_3d_tokens
        self.non_retryable_status = non_retryable_status
        self.calls: list[tuple[list[str], str | None]] = []
        self.failed_attempts: int = 0
        self.successful_batches: int = 0

    @property
    def total_calls(self) -> int:
        return len(self.calls)

    def _embed_single(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:4], "little")
        rng = np.random.default_rng(seed)
        vec = rng.normal(0.0, 0.5, size=self.dim).astype(np.float32)
        lower = text.lower()
        # Inject modest semantic cues so linear classifiers learn real signal
        if "final answer is" in lower:
            vec[0] += 2.0
        if "break down" in lower or "step 1" in lower:
            vec[1] += 2.0
        if "partially" in lower:
            vec[2] += 2.0
        if "off track" in lower:
            vec[3] += 2.0
        return vec

    def feature_extraction(self, texts: list[str] | str, model: str | None = None) -> np.ndarray:
        batch = [texts] if isinstance(texts, str) else list(texts)
        self.calls.append((batch, model))

        if self.non_retryable_status is not None:
            exc = RuntimeError(f"HTTP {self.non_retryable_status} error")
            exc.response = type("Resp", (), {"status_code": self.non_retryable_status})()  # type: ignore[attr-defined]
            raise exc

        if self.failed_attempts < self.fail_first_n:
            self.failed_attempts += 1
            raise RuntimeError("Transient 429 rate limit from mock HF endpoint")

        self.successful_batches += 1
        vecs = np.vstack([self._embed_single(t) for t in batch]).astype(np.float32)
        if self.return_3d_tokens:
            # Return (batch, seq_len=3, dim) where mean across tokens equals vecs
            token_0 = vecs + 0.25
            token_1 = vecs
            token_2 = vecs - 0.25
            return np.stack([token_0, token_1, token_2], axis=1)
        return vecs


# ---------------------------------------------------------------------------
# Method 1: TF-IDF + Logistic Regression tests
# ---------------------------------------------------------------------------


def test_tfidf_end_to_end_both_regimes_and_tasks(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    results = run_tfidf(
        tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        param_grid={
            "ngram_range": [(1, 1), (1, 2)],
            "min_df": [1, 2],
            "C": [0.1, 1.0],
            "class_weight": [None, "balanced"],
        },
    )

    assert len(results) == 6
    for regime in REGIMES:
        for task in ("revealing_answer", "providing_guidance"):
            out_path = prediction_path(tmp_config.paths.predictions_dir, "tfidf", regime, task)
            assert out_path.exists()

            pred_df = pd.read_parquet(out_path)
            validated = validate_predictions(pred_df, task)
            assert len(validated) == len(prepared_df)
            assert set(validated["row_id"]) == set(prepared_df["row_id"])
            assert (validated["method"] == "tfidf").all()
            assert (validated["regime"] == regime).all()
            assert (validated["input_mode"] == "with_context").all()

            active_cols = [f"prob_{label}" for label in TASK_LABELS[task]]
            probs = validated[active_cols].to_numpy(dtype=float)
            assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
            assert np.allclose(validated["confidence"].to_numpy(dtype=float), probs.max(axis=1))
            if task == "revealing_answer":
                assert validated["prob_To some extent"].isna().all()
            else:
                assert validated["prob_To some extent"].notna().all()

    summary_path = tmp_config.paths.predictions_dir / "tfidf_tuning_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["method"] == "tfidf"
    # (5 unseen + 6 overlap + 30 strict outer splits) * 2 tasks = 82 fold summaries
    assert len(summary["folds"]) == (5 + 6 + 6 * 5) * 2

    strict_folds = [f for f in summary["folds"] if f["regime"] == "lofo_strict"]
    assert len(strict_folds) == 6 * 5 * 2
    for fold_summary in strict_folds:
        assert fold_summary["fold_id"].startswith("lofo_strict_")
        assert fold_summary["held_out_family"] in fold_summary["fold_id"]
        assert fold_summary["n_train"] > 0 and fold_summary["n_test"] > 0
        assert fold_summary["n_train"] + fold_summary["n_test"] < len(prepared_df)
        assert fold_summary["n_train_conversations"] + fold_summary["n_test_conversations"] <= (
            prepared_df["conversation_id"].nunique()
        )
    strict_test_total = sum(
        f["n_test"] for f in strict_folds if f["task"] == "revealing_answer"
    )
    assert strict_test_total == len(prepared_df)

    strict_pred = pd.read_parquet(
        prediction_path(
            tmp_config.paths.predictions_dir, "tfidf", "lofo_strict", "revealing_answer"
        )
    )
    assert strict_pred["row_id"].is_unique
    assert strict_pred["fold_id"].str.startswith("lofo_strict_").all()
    assert (strict_pred["held_out_family"] == strict_pred["tutor_family"]).all()
    unseen_pred = pd.read_parquet(
        prediction_path(
            tmp_config.paths.predictions_dir, "tfidf", "unseen_conversations", "revealing_answer"
        )
    )
    assert unseen_pred["held_out_family"].isna().all()


def test_tfidf_response_only_input_mode(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    results = run_tfidf(
        tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        input_mode="response_only",
        regimes=["unseen_conversations"],
        tasks=["revealing_answer"],
        param_grid={"ngram_range": [(1, 1)], "min_df": [1], "C": [1.0], "class_weight": [None]},
    )
    pred_df = results[("unseen_conversations", "revealing_answer")]
    assert (pred_df["input_mode"] == "response_only").all()


def test_tfidf_lofo_zero_vocabulary_and_inner_cv_leakage(
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Target held-out family 'meta' (contains both Llama318B and Llama31405B)
    lofo_meta = next(
        f for f in prepared_splits["lofo_with_conversation_overlap"] if f["held_out_family"] == "meta"
    )
    sentinel_token = "xyzzyheldoutmetasentinel999"

    df_mod = prepared_df.copy()
    meta_mask = df_mod["tutor_family"] == "meta"
    df_mod.loc[meta_mask, "text_with_context"] = (
        df_mod.loc[meta_mask, "text_with_context"] + f" {sentinel_token}"
    )

    train_base = prepared_df[prepared_df["row_id"].isin(lofo_meta["train_row_ids"])].copy()
    test_base = prepared_df[prepared_df["row_id"].isin(lofo_meta["test_row_ids"])].copy()
    train_mod = df_mod[df_mod["row_id"].isin(lofo_meta["train_row_ids"])].copy()
    test_mod = df_mod[df_mod["row_id"].isin(lofo_meta["test_row_ids"])].copy()

    # Spy on iter_inner_cv_indices to assert held-out family never enters inner CV
    seen_inner_families: set[str] = set()

    def spy_inner_cv(train_df: pd.DataFrame, target_col: str, n_splits: int = 5, seed: int = 42):
        seen_inner_families.update(train_df["tutor_family"].unique().tolist())
        splits_out = iter_inner_cv_indices(train_df, target_col=target_col, n_splits=n_splits, seed=seed)
        convs = train_df["conversation_id"].to_numpy()
        for tr_idx, va_idx in splits_out:
            assert set(convs[tr_idx]).isdisjoint(set(convs[va_idx]))
        return splits_out

    monkeypatch.setattr(tfidf_mod, "iter_inner_cv_indices", spy_inner_cv)

    grid = {"ngram_range": [(1, 1)], "min_df": [1], "C": [0.1, 1.0], "class_weight": [None]}
    _, _, pipe_base = fit_predict_tfidf_fold(
        train_base,
        test_base,
        regime="lofo_with_conversation_overlap",
        task="revealing_answer",
        fold_id="lofo_meta",
        input_mode="with_context",
        n_inner_folds=3,
        seed=42,
        held_out_family="meta",
        param_grid=grid,
    )
    _, _, pipe_mod = fit_predict_tfidf_fold(
        train_mod,
        test_mod,
        regime="lofo_with_conversation_overlap",
        task="revealing_answer",
        fold_id="lofo_meta",
        input_mode="with_context",
        n_inner_folds=3,
        seed=42,
        held_out_family="meta",
        param_grid=grid,
    )

    assert "meta" not in seen_inner_families
    assert sentinel_token not in pipe_mod.named_steps["tfidf"].vocabulary_
    assert pipe_base.named_steps["tfidf"].vocabulary_ == pipe_mod.named_steps["tfidf"].vocabulary_
    assert np.allclose(pipe_base.named_steps["clf"].coef_, pipe_mod.named_steps["clf"].coef_)


def test_tfidf_rejects_leaked_lofo_fold(
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    lofo_meta = next(
        f for f in prepared_splits["lofo_with_conversation_overlap"] if f["held_out_family"] == "meta"
    )
    train_df = prepared_df[prepared_df["row_id"].isin(lofo_meta["train_row_ids"])].copy()
    test_df = prepared_df[prepared_df["row_id"].isin(lofo_meta["test_row_ids"])].copy()

    # Deliberately leak one held-out family row into train_df (with distinct row_id)
    leaked_row = test_df.iloc[[0]].copy()
    leaked_row["row_id"] = "leaked__row"
    corrupted_train = pd.concat([train_df, leaked_row], ignore_index=True)

    with pytest.raises(ValueError, match="leakage|Held-out family"):
        fit_predict_tfidf_fold(
            corrupted_train,
            test_df,
            regime="lofo_with_conversation_overlap",
            task="revealing_answer",
            fold_id="lofo_meta",
            input_mode="with_context",
            n_inner_folds=3,
            held_out_family="meta",
        )


def test_tfidf_lofo_strict_inner_cv_sees_only_outer_train_rows(
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fold = prepared_splits["lofo_strict"][0]
    train_df = prepared_df[prepared_df["row_id"].isin(fold["train_row_ids"])].copy()
    test_df = prepared_df[prepared_df["row_id"].isin(fold["test_row_ids"])].copy()

    seen_rows: set[str] = set()
    seen_families: set[str] = set()
    seen_convs: set[str] = set()

    def spy_inner_cv(inner_df: pd.DataFrame, target_col: str, n_splits: int = 5, seed: int = 42):
        seen_rows.update(inner_df["row_id"])
        seen_families.update(inner_df["tutor_family"])
        seen_convs.update(inner_df["conversation_id"])
        return iter_inner_cv_indices(inner_df, target_col=target_col, n_splits=n_splits, seed=seed)

    monkeypatch.setattr(tfidf_mod, "iter_inner_cv_indices", spy_inner_cv)
    fit_predict_tfidf_fold(
        train_df,
        test_df,
        regime="lofo_strict",
        task="revealing_answer",
        fold_id=fold["fold_id"],
        input_mode="with_context",
        n_inner_folds=3,
        held_out_family=fold["held_out_family"],
        param_grid={"ngram_range": [(1, 1)], "min_df": [1], "C": [1.0], "class_weight": [None]},
    )

    assert seen_rows <= set(fold["train_row_ids"])
    assert fold["held_out_family"] not in seen_families
    assert seen_convs.isdisjoint(fold["test_conversations"])


def test_tfidf_rejects_conversation_leak_in_lofo_strict(
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    fold = prepared_splits["lofo_strict"][0]
    train_df = prepared_df[prepared_df["row_id"].isin(fold["train_row_ids"])].copy()
    test_df = prepared_df[prepared_df["row_id"].isin(fold["test_row_ids"])].copy()

    # Add a train row from another family that shares a test conversation
    shared_conv = test_df["conversation_id"].iloc[0]
    other_family = prepared_df[
        (prepared_df["conversation_id"] == shared_conv)
        & (prepared_df["tutor_family"] != fold["held_out_family"])
    ].iloc[[0]]
    corrupted_train = pd.concat([train_df, other_family], ignore_index=True)

    with pytest.raises(ValueError, match="Conversation leakage"):
        fit_predict_tfidf_fold(
            corrupted_train,
            test_df,
            regime="lofo_strict",
            task="revealing_answer",
            fold_id=fold["fold_id"],
            input_mode="with_context",
            n_inner_folds=3,
            held_out_family=fold["held_out_family"],
        )


# ---------------------------------------------------------------------------
# Method 2: Frozen Semantic Embeddings + Logistic Regression tests
# ---------------------------------------------------------------------------


def test_embeddings_batching_retries_and_disk_cache(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    batch_size = 25
    mock_client = MockHFEmbeddingClient(dim=16, fail_first_n=2)
    sleep_calls: list[float] = []

    results_first = run_embeddings(
        tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=mock_client,
        batch_size=batch_size,
        max_retries=3,
        retry_base_delay=0.05,
        sleep_fn=lambda d: sleep_calls.append(d),
        param_grid={"C": [0.1, 1.0], "class_weight": [None, "balanced"]},
    )

    n_unique_texts = prepared_df["text_with_context"].nunique()
    expected_batches = math.ceil(n_unique_texts / batch_size)

    assert mock_client.failed_attempts == 2
    assert mock_client.successful_batches == expected_batches
    assert mock_client.total_calls == expected_batches + 2
    assert sleep_calls == [0.05, 0.1]
    assert all(len(batch) <= batch_size for batch, _ in mock_client.calls)

    # Check disk cache file exists at deterministic model_slug + input_mode path
    model_slug = slugify_model_name(tmp_config.hf_embedding_model)
    cache_path = tmp_config.paths.cache_dir / "embeddings" / f"{model_slug}_with_context.npz"
    assert cache_path.exists()

    # Validate all 6 output prediction files and probabilities
    assert len(results_first) == 6
    for regime in REGIMES:
        for task in ("revealing_answer", "providing_guidance"):
            out_path = prediction_path(tmp_config.paths.predictions_dir, "embeddings", regime, task)
            assert out_path.exists()
            pred_df = pd.read_parquet(out_path)
            validated = validate_predictions(pred_df, task)
            assert len(validated) == len(prepared_df)
            assert (validated["method"] == "embeddings").all()

            active_cols = [f"prob_{label}" for label in TASK_LABELS[task]]
            probs = validated[active_cols].to_numpy(dtype=float)
            assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
            assert np.allclose(validated["confidence"].to_numpy(dtype=float), probs.max(axis=1))
            if task == "revealing_answer":
                assert validated["prob_To some extent"].isna().all()

    summary_path = tmp_config.paths.predictions_dir / "embeddings_tuning_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["embedding_extraction"]["n_computed"] == n_unique_texts
    assert summary["embedding_extraction"]["n_cache_hits"] == 0
    assert len(summary["folds"]) == (5 + 6 + 6 * 5) * 2

    # Second run MUST hit disk cache with 0 API calls and produce identical predictions
    second_client = MockHFEmbeddingClient(dim=16)
    results_second = run_embeddings(
        tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=second_client,
        batch_size=batch_size,
        param_grid={"C": [0.1, 1.0], "class_weight": [None, "balanced"]},
    )
    assert second_client.total_calls == 0

    summary_second = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_second["embedding_extraction"]["n_computed"] == 0
    assert summary_second["embedding_extraction"]["n_cache_hits"] == n_unique_texts

    for key in results_first:
        pd.testing.assert_frame_equal(results_first[key], results_second[key])


def test_embeddings_3d_token_pooling_and_l2_normalization(tmp_path: Path) -> None:
    texts = [
        "First math tutoring response with final answer is 10.",
        "Second tutoring hint asking student to break down step 1.",
        "First math tutoring response with final answer is 10.",  # duplicate tests dedup
    ]
    mock_client = MockHFEmbeddingClient(dim=12, return_3d_tokens=True)
    vecs, stats = extract_embeddings(
        texts,
        model_name="BAAI/bge-large-en-v1.5",
        input_mode="with_context",
        cache_dir=tmp_path / "cache",
        backend="hf_inference",
        client=mock_client,
        batch_size=10,
    )

    assert vecs.shape == (3, 12)
    assert vecs.dtype == np.float32
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    # Identical texts produce identical embeddings and only 2 unique texts were sent to HF
    assert np.allclose(vecs[0], vecs[2])
    assert stats["n_unique_texts"] == 2
    assert stats["n_computed"] == 2


def test_embeddings_non_retryable_auth_error_fails_fast(tmp_path: Path) -> None:
    mock_client = MockHFEmbeddingClient(dim=8, non_retryable_status=401)
    with pytest.raises(RuntimeError, match="401"):
        extract_embeddings(
            ["hello tutor"],
            model_name="BAAI/bge-large-en-v1.5",
            input_mode="with_context",
            cache_dir=tmp_path / "cache",
            backend="hf_inference",
            client=mock_client,
            max_retries=4,
            retry_base_delay=0.0,
        )
    # Must NOT retry on 401
    assert mock_client.total_calls == 1


def test_embeddings_lofo_isolation_scaler_and_inner_cv(
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_client = MockHFEmbeddingClient(dim=16)
    all_vecs, _ = extract_embeddings(
        prepared_df["text_with_context"].tolist(),
        model_name="BAAI/bge-large-en-v1.5",
        input_mode="with_context",
        cache_dir=tmp_path / "cache",
        backend="hf_inference",
        client=mock_client,
    )

    lofo_meta = next(
        f for f in prepared_splits["lofo_with_conversation_overlap"] if f["held_out_family"] == "meta"
    )
    row_to_idx = {rid: idx for idx, rid in enumerate(prepared_df["row_id"])}
    train_idx = [row_to_idx[r] for r in lofo_meta["train_row_ids"]]
    test_idx = [row_to_idx[r] for r in lofo_meta["test_row_ids"]]

    train_df = prepared_df.iloc[train_idx].copy().reset_index(drop=True)
    test_df = prepared_df.iloc[test_idx].copy().reset_index(drop=True)
    X_train = all_vecs[train_idx]
    X_test_clean = all_vecs[test_idx]
    # Extreme perturbation on held-out family embeddings
    X_test_extreme = np.full_like(X_test_clean, 1e6)

    seen_inner_families: set[str] = set()

    def spy_inner_cv(df_in: pd.DataFrame, target_col: str, n_splits: int = 5, seed: int = 42):
        seen_inner_families.update(df_in["tutor_family"].unique().tolist())
        return iter_inner_cv_indices(df_in, target_col=target_col, n_splits=n_splits, seed=seed)

    monkeypatch.setattr(emb_mod, "iter_inner_cv_indices", spy_inner_cv)

    grid = {"C": [0.1, 1.0], "class_weight": [None, "balanced"]}
    _, _, pipe_clean = fit_predict_embeddings_fold(
        train_df,
        test_df,
        X_train,
        X_test_clean,
        regime="lofo_with_conversation_overlap",
        task="providing_guidance",
        fold_id="lofo_meta",
        input_mode="with_context",
        n_inner_folds=3,
        seed=42,
        held_out_family="meta",
        param_grid=grid,
    )
    _, _, pipe_extreme = fit_predict_embeddings_fold(
        train_df,
        test_df,
        X_train,
        X_test_extreme,
        regime="lofo_with_conversation_overlap",
        task="providing_guidance",
        fold_id="lofo_meta",
        input_mode="with_context",
        n_inner_folds=3,
        seed=42,
        held_out_family="meta",
        param_grid=grid,
    )

    assert "meta" not in seen_inner_families
    assert np.allclose(
        pipe_clean.named_steps["scaler"].mean_,
        pipe_extreme.named_steps["scaler"].mean_,
    )
    assert np.allclose(
        pipe_clean.named_steps["scaler"].scale_,
        pipe_extreme.named_steps["scaler"].scale_,
    )
    assert np.allclose(
        pipe_clean.named_steps["clf"].coef_,
        pipe_extreme.named_steps["clf"].coef_,
    )


def test_embeddings_limit_option(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    mock_client = MockHFEmbeddingClient(dim=8)
    results = run_embeddings(
        tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=mock_client,
        limit=49,  # 7 conversations x 7 tutors
        regimes=["lofo_with_conversation_overlap"],
        tasks=["revealing_answer"],
        param_grid={"C": [1.0], "class_weight": [None]},
    )
    assert ("lofo_with_conversation_overlap", "revealing_answer") in results
    pred_df = results[("lofo_with_conversation_overlap", "revealing_answer")]
    assert len(pred_df) <= 49
    assert sum(len(batch) for batch, _ in mock_client.calls) <= 49


def test_embeddings_local_backend_lazy_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    calls: list[list[str]] = []

    class FakeSentenceTransformer:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def encode(self, texts: list[str], **_kwargs: Any) -> np.ndarray:
            calls.append(list(texts))
            return np.ones((len(texts), 6), dtype=np.float32) * 3.0

    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)

    vecs, stats = extract_embeddings(
        ["alpha", "beta"],
        model_name="BAAI/bge-large-en-v1.5",
        input_mode="response_only",
        cache_dir=tmp_path / "cache",
        backend="local",
    )
    assert vecs.shape == (2, 6)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert stats["backend"] == "local"
    assert len(calls) == 1


def test_supervised_cli_parsers() -> None:
    tfidf_args = tfidf_mod.parse_args(
        [
            "--config",
            "configs/experiment.yaml",
            "--input-mode",
            "response_only",
            "--regimes",
            "lofo_with_conversation_overlap",
            "--tasks",
            "revealing_answer",
        ]
    )
    assert tfidf_args.input_mode == "response_only"
    assert tfidf_args.regimes == ["lofo_with_conversation_overlap"]
    assert tfidf_args.tasks == ["revealing_answer"]

    emb_args = emb_mod.parse_args(
        [
            "--config",
            "configs/experiment.yaml",
            "--backend",
            "hf_inference",
            "--input-mode",
            "with_context",
            "--limit",
            "20",
        ]
    )
    assert emb_args.backend == "hf_inference"
    assert emb_args.input_mode == "with_context"
    assert emb_args.limit == 20
