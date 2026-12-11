"""Unit tests for config, MRBench data preparation, leakage-free splits, and prediction schema."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from majo.config import ExperimentConfig, load_config
from majo.data.download import download_dataset
from majo.data.prepare import PROCESSED_COLUMNS, load_prepared_dataset, prepare_dataset
from majo.data.splits import (
    create_splits,
    iter_inner_cv_indices,
    load_splits,
)
from majo.methods.base import (
    PREDICTION_COLUMNS,
    TASK_LABELS,
    get_text_column,
    load_predictions,
    prediction_path,
    save_predictions,
    validate_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_default_experiment_config() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "experiment.yaml")
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.seed == 42
    assert cfg.n_conv_folds == 5
    assert cfg.n_inner_folds == 5
    assert cfg.n_bootstrap == 1000
    assert cfg.input_mode == "with_context"
    assert cfg.hf_embedding_model == "BAAI/bge-large-en-v1.5"
    assert cfg.embedding_backend == "hf_inference"
    assert cfg.hf_judge_model == "Qwen/Qwen3-235B-A22B-Instruct-2507"
    assert cfg.judge_backend == "hf_inference"
    assert cfg.local_judge_model == "Qwen/Qwen3-8B"
    assert cfg.hf_provider == "auto"
    assert cfg.judge_temperature == 0.0
    assert cfg.judge_max_tokens == 512
    assert cfg.judge_concurrency == 4
    assert len(cfg.tutor_family_map) == 7
    assert set(cfg.tutor_family_map.values()) == {
        "openai",
        "anthropic",
        "google",
        "mistral",
        "microsoft",
        "meta",
    }
    assert set(cfg.excluded_tutors) == {"Expert", "Novice"}


def test_prepare_dataset_schema_filtering_and_labels(tmp_config: ExperimentConfig) -> None:
    df = prepare_dataset(tmp_config)

    assert tmp_config.processed_dataset_path.exists()
    assert list(df.columns) == PROCESSED_COLUMNS
    # 18 synthetic conversations * 7 AI tutors = 126 rows (Expert and Novice excluded)
    assert len(df) == 18 * 7
    assert df["conversation_id"].nunique() == 18
    assert df["tutor_id"].nunique() == 7
    assert df["tutor_family"].nunique() == 6
    assert "Expert" not in set(df["tutor_id"])
    assert "Novice" not in set(df["tutor_id"])
    assert df["row_id"].is_unique

    # Verify exact row_id format
    expected_ids = df["conversation_id"] + "__" + df["tutor_id"]
    assert (df["row_id"] == expected_ids).all()

    # Verify Llama family merges both Llama318B and Llama31405B under meta
    meta_tutors = set(df.loc[df["tutor_family"] == "meta", "tutor_id"])
    assert meta_tutors == {"Llama318B", "Llama31405B"}

    # Verify binary collapse of revealing_answer covers both Yes-correct and Yes-incorrect
    raw_values = set(df["revealing_answer_raw"].unique())
    assert "No" in raw_values
    assert "Yes (and the answer is correct)" in raw_values
    assert "Yes (but the answer is incorrect)" in raw_values

    yes_mask = df["revealing_answer_raw"].str.startswith("Yes")
    assert (df.loc[yes_mask, "revealing_answer"] == "Yes").all()
    assert (df.loc[~yes_mask, "revealing_answer"] == "No").all()
    assert set(df["revealing_answer"].unique()) == set(TASK_LABELS["revealing_answer"])
    assert set(df["providing_guidance"].unique()) == set(TASK_LABELS["providing_guidance"])

    # Verify co-occurrence of revealing answer AND providing guidance exists
    both_mask = (df["revealing_answer"] == "Yes") & (df["providing_guidance"] == "Yes")
    assert both_mask.any()

    # Verify text representations and reload helper
    assert (df["text_response_only"] == df["tutor_response"]).all()
    assert df["text_with_context"].str.contains("Conversation History:").all()
    assert df["text_with_context"].str.contains("Tutor Response:").all()

    reloaded = load_prepared_dataset(tmp_config.processed_dataset_path)
    pd.testing.assert_frame_equal(df, reloaded)


def test_unseen_conversations_zero_leakage(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
) -> None:
    splits = create_splits(tmp_config, df=prepared_df)
    reloaded = load_splits(tmp_config.splits_path)
    assert reloaded == splits

    conv_folds = splits["unseen_conversations"]
    assert len(conv_folds) == tmp_config.n_conv_folds

    row_to_conv = dict(zip(prepared_df["row_id"], prepared_df["conversation_id"], strict=True))
    all_test_rows: list[str] = []
    all_test_convs: list[str] = []

    for idx, fold in enumerate(conv_folds):
        assert fold["fold_id"] == f"conv_fold_{idx}"
        train_rows = set(fold["train_row_ids"])
        test_rows = set(fold["test_row_ids"])
        train_convs = set(fold["train_conversations"])
        test_convs = set(fold["test_conversations"])

        # Strict zero overlap at both row and conversation levels
        assert train_rows.isdisjoint(test_rows)
        assert train_convs.isdisjoint(test_convs)

        # Every train row belongs to train_convs and every test row belongs to test_convs
        inferred_train_convs = {row_to_conv[rid] for rid in train_rows}
        inferred_test_convs = {row_to_conv[rid] for rid in test_rows}
        assert inferred_train_convs == train_convs
        assert inferred_test_convs == test_convs
        assert inferred_train_convs.isdisjoint(inferred_test_convs)

        # All 7 tutors for each test conversation appear in test_rows
        assert len(test_rows) == 7 * len(test_convs)

        all_test_rows.extend(fold["test_row_ids"])
        all_test_convs.extend(fold["test_conversations"])

    # Exact disjoint partition of all rows and conversations
    assert len(all_test_rows) == len(prepared_df)
    assert set(all_test_rows) == set(prepared_df["row_id"])
    assert len(all_test_convs) == prepared_df["conversation_id"].nunique()
    assert set(all_test_convs) == set(prepared_df["conversation_id"])


def test_lofo_tutor_family_strict_exclusion(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict,
) -> None:
    lofo_folds = prepared_splits["lofo_with_conversation_overlap"]
    expected_families = sorted(tmp_config.tutor_family_map.values())
    expected_unique_families = sorted(set(expected_families))
    assert len(lofo_folds) == len(expected_unique_families) == 6

    row_to_family = dict(zip(prepared_df["row_id"], prepared_df["tutor_family"], strict=True))
    row_to_tutor = dict(zip(prepared_df["row_id"], prepared_df["tutor_id"], strict=True))
    all_test_rows: list[str] = []

    for fold in lofo_folds:
        family = fold["held_out_family"]
        assert fold["fold_id"] == f"lofo_{family}"
        assert family not in fold["train_families"]
        assert set(fold["train_families"]) | {family} == set(expected_unique_families)

        train_rows = set(fold["train_row_ids"])
        test_rows = set(fold["test_row_ids"])
        assert train_rows.isdisjoint(test_rows)

        # Verify strict family exclusion
        train_families_actual = {row_to_family[rid] for rid in train_rows}
        test_families_actual = {row_to_family[rid] for rid in test_rows}
        assert family not in train_families_actual
        assert test_families_actual == {family}

        test_tutors_actual = sorted({row_to_tutor[rid] for rid in test_rows})
        assert fold["test_tutors"] == test_tutors_actual
        if family == "meta":
            assert test_tutors_actual == ["Llama31405B", "Llama318B"]
        else:
            assert len(test_tutors_actual) == 1

        all_test_rows.extend(fold["test_row_ids"])

    assert len(all_test_rows) == len(prepared_df)
    assert set(all_test_rows) == set(prepared_df["row_id"])


def test_lofo_strict_has_no_conversation_or_family_overlap_and_covers_rows_once(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict,
) -> None:
    unseen_folds = prepared_splits["unseen_conversations"]
    strict_folds = prepared_splits["lofo_strict"]
    families = sorted(prepared_df["tutor_family"].unique())
    assert len(strict_folds) == len(families) * len(unseen_folds)

    indexed = prepared_df.set_index("row_id", drop=False)
    all_test_rows: list[str] = []
    expected_ids = [
        f"lofo_strict_{family}_conv{k}" for family in families for k in range(len(unseen_folds))
    ]
    assert [f["fold_id"] for f in strict_folds] == expected_ids

    for fold in strict_folds:
        train = indexed.loc[fold["train_row_ids"]]
        test = indexed.loc[fold["test_row_ids"]]

        assert set(train.conversation_id) & set(test.conversation_id) == set()
        assert set(train.tutor_family) & set(test.tutor_family) == set()
        assert set(test.tutor_family) == {fold["held_out_family"]}

        # Conversation assignment is inherited from the matching unseen_conversations fold
        conv_fold_idx = int(fold["fold_id"].rsplit("_conv", 1)[1])
        unseen = unseen_folds[conv_fold_idx]
        assert fold["conv_fold_id"] == unseen["fold_id"]
        assert set(test.conversation_id) == set(unseen["test_conversations"])
        assert set(train.conversation_id) <= set(unseen["train_conversations"])

        all_test_rows.extend(fold["test_row_ids"])

    assert len(all_test_rows) == len(prepared_df)
    assert len(set(all_test_rows)) == len(all_test_rows)
    assert set(all_test_rows) == set(prepared_df["row_id"])

    # lofo_strict trains on strictly fewer rows than the overlap regime for every family
    overlap_train = {
        f["held_out_family"]: len(f["train_row_ids"])
        for f in prepared_splits["lofo_with_conversation_overlap"]
    }
    for fold in strict_folds:
        assert len(fold["train_row_ids"]) < overlap_train[fold["held_out_family"]]


def test_inner_cv_indices_grouped_and_isolated(
    prepared_df: pd.DataFrame,
    prepared_splits: dict,
) -> None:
    # Check inner CV inside a LOFO training fold: zero held-out family & zero conv leakage
    lofo_meta = next(
        f for f in prepared_splits["lofo_with_conversation_overlap"] if f["held_out_family"] == "meta"
    )
    train_df = prepared_df[prepared_df["row_id"].isin(lofo_meta["train_row_ids"])].reset_index(
        drop=True
    )

    for task in ("revealing_answer", "providing_guidance"):
        inner_folds = iter_inner_cv_indices(train_df, target_col=task, n_splits=4, seed=42)
        assert len(inner_folds) == 4

        seen_val_indices: set[int] = set()
        for tr_idx, va_idx in inner_folds:
            assert set(tr_idx).isdisjoint(va_idx)
            tr_slice = train_df.iloc[tr_idx]
            va_slice = train_df.iloc[va_idx]

            # Strict conversation grouping
            tr_convs = set(tr_slice["conversation_id"])
            va_convs = set(va_slice["conversation_id"])
            assert tr_convs.isdisjoint(va_convs)

            # Strict LOFO isolation: meta never enters inner CV
            assert "meta" not in set(tr_slice["tutor_family"])
            assert "meta" not in set(va_slice["tutor_family"])
            seen_val_indices.update(va_idx.tolist())

        assert seen_val_indices == set(range(len(train_df)))

    # Determinism check
    first = iter_inner_cv_indices(train_df, target_col="providing_guidance", n_splits=4, seed=42)
    second = iter_inner_cv_indices(train_df, target_col="providing_guidance", n_splits=4, seed=42)
    for (tr1, va1), (tr2, va2) in zip(first, second, strict=True):
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(va1, va2)


def test_prediction_schema_helpers_and_validation(
    tmp_path: Path,
    prepared_df: pd.DataFrame,
) -> None:
    assert get_text_column("with_context") == "text_with_context"
    assert get_text_column("response_only") == "text_response_only"
    with pytest.raises(ValueError, match="Unsupported input_mode"):
        get_text_column("invalid_mode")

    out_path = prediction_path(tmp_path, "tfidf", "lofo_with_conversation_overlap", "revealing_answer")
    assert out_path == tmp_path / "tfidf_lofo_with_conversation_overlap_revealing_answer.parquet"

    sample = prepared_df.head(10).copy()
    pred_df = pd.DataFrame(
        {
            "method": "tfidf",
            "regime": "lofo_with_conversation_overlap",
            "task": "revealing_answer",
            "fold_id": "lofo_openai",
            "row_id": sample["row_id"],
            "conversation_id": sample["conversation_id"],
            "tutor_id": sample["tutor_id"],
            "tutor_family": sample["tutor_family"],
            "y_true": sample["revealing_answer"],
            "y_pred": sample["revealing_answer"],
            "prob_No": np.where(sample["revealing_answer"] == "No", 0.8, 0.2),
            "prob_To some extent": np.nan,
            "prob_Yes": np.where(sample["revealing_answer"] == "Yes", 0.8, 0.2),
            "confidence": 0.8,
            "input_mode": "with_context",
            "raw_rationale": None,
        }
    )

    saved_path = save_predictions(pred_df, out_path)
    loaded = load_predictions(saved_path, validate=True)
    assert list(loaded.columns) == PREDICTION_COLUMNS
    assert len(loaded) == 10

    # Non-probabilistic LLM judge predictions (all probs NaN) must also pass validation
    judge_df = pred_df.copy()
    judge_df["method"] = "llm_judge"
    judge_df["prob_No"] = np.nan
    judge_df["prob_Yes"] = np.nan
    judge_df["confidence"] = np.nan
    judge_df["raw_rationale"] = "Direct answer provided."
    validated_judge = validate_predictions(judge_df, task="revealing_answer")
    assert len(validated_judge) == 10

    # Invalid probabilities summing != 1 must fail
    bad_probs = pred_df.copy()
    bad_probs["prob_Yes"] = 0.5
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_predictions(bad_probs, task="revealing_answer")

    # Invalid label must fail
    bad_label = pred_df.copy()
    bad_label.loc[bad_label.index[0], "y_pred"] = "Maybe"
    with pytest.raises(ValueError, match="Invalid labels"):
        validate_predictions(bad_label, task="revealing_answer")

    # Duplicate row_id must fail
    dup_df = pd.concat([pred_df, pred_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate row_id"):
        validate_predictions(dup_df, task="revealing_answer")


def test_download_dataset_skip_and_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class FakeResponse:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int = 65536):
            yield self._payload

    def fake_get(url: str, stream: bool = True, timeout: int = 60) -> FakeResponse:
        calls.append(url)
        return FakeResponse(b"fake-content:" + url.encode("utf-8"))

    monkeypatch.setattr("majo.data.download.requests.get", fake_get)

    cfg = ExperimentConfig()
    cfg.paths.data_raw = tmp_path / "raw"

    out1 = download_dataset(cfg, force=False, include_rubric=True)
    assert len(calls) == 2
    assert out1["mrbench_json"].exists()
    assert out1["rubric_pdf"].exists()

    # Second call without force skips both downloads
    download_dataset(cfg, force=False, include_rubric=True)
    assert len(calls) == 2

    # With force=True re-downloads both
    download_dataset(cfg, force=True, include_rubric=True)
    assert len(calls) == 4

