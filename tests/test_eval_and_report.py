"""Tests for evaluation metrics, clustered bootstrap uncertainty, error analysis, figures, and report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from majo.config import ExperimentConfig
from majo.evaluation.error_analysis import run_error_analysis
from majo.evaluation.metrics import (
    compute_calibration_metrics,
    compute_slice_metrics,
    run_evaluation,
)
from majo.evaluation.metrics import main as metrics_main
from majo.evaluation.uncertainty import (
    cluster_bootstrap_ci,
    metrics_from_confusion_matrix,
    paired_cluster_bootstrap,
)
from majo.methods.base import (
    METHODS,
    PREDICTION_COLUMNS,
    REGIMES,
    TASK_LABELS,
    TASKS,
    prediction_path,
    save_predictions,
)
from majo.reporting.figures import generate_figures
from majo.reporting.figures import main as figures_main
from majo.reporting.report import _is_significantly_best, generate_report
from majo.reporting.report import main as report_main


def _make_synthetic_predictions(
    df: pd.DataFrame,
    *,
    method: str,
    regime: str,
    task: str,
    error_rate: float,
    seed: int,
    probabilistic: bool,
) -> pd.DataFrame:
    """Create schema-valid synthetic predictions with controlled error rate."""
    rng = np.random.default_rng(seed)
    labels = TASK_LABELS[task]
    n = len(df)
    y_true = df[task].astype(str).to_numpy()
    y_pred = y_true.copy()

    flip_mask = rng.random(n) < error_rate
    for i in np.where(flip_mask)[0]:
        alts = [lbl for lbl in labels if lbl != y_true[i]]
        y_pred[i] = alts[int(rng.integers(0, len(alts)))]

    prob_no = np.full(n, np.nan, dtype=float)
    prob_part = np.full(n, np.nan, dtype=float)
    prob_yes = np.full(n, np.nan, dtype=float)
    confidence = np.full(n, np.nan, dtype=float)

    if probabilistic:
        k = len(labels)
        probs = np.zeros((n, k), dtype=float)
        label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
        for i in range(n):
            p_idx = label_to_idx[y_pred[i]]
            # Give higher confidence on correct predictions, variable confidence on errors
            top_p = float(rng.uniform(0.75, 0.96)) if y_pred[i] == y_true[i] else float(rng.uniform(0.55, 0.92))
            rem = (1.0 - top_p) / max(k - 1, 1)
            probs[i, :] = rem
            probs[i, p_idx] = top_p
        confidence = np.max(probs, axis=1)
        for idx, lbl in enumerate(labels):
            if lbl == "No":
                prob_no = probs[:, idx]
            elif lbl == "To some extent":
                prob_part = probs[:, idx]
            elif lbl == "Yes":
                prob_yes = probs[:, idx]

    fold_ids = (
        [f"lofo_{fam}" for fam in df["tutor_family"].astype(str)]
        if regime == "lofo_with_conversation_overlap"
        else [f"lofo_strict_{fam}_conv{i % 5}" for i, fam in enumerate(df["tutor_family"].astype(str))]
        if regime == "lofo_strict"
        else [f"conv_fold_{i % 5}" for i in range(n)]
    )

    out = pd.DataFrame(
        {
            "method": method,
            "regime": regime,
            "task": task,
            "fold_id": fold_ids,
            "held_out_family": (
                df["tutor_family"].astype(str).to_numpy()
                if regime in ("lofo_with_conversation_overlap", "lofo_strict")
                else None
            ),
            "row_id": df["row_id"].astype(str).to_numpy(),
            "conversation_id": df["conversation_id"].astype(str).to_numpy(),
            "tutor_id": df["tutor_id"].astype(str).to_numpy(),
            "tutor_family": df["tutor_family"].astype(str).to_numpy(),
            "y_true": y_true,
            "y_pred": y_pred,
            "prob_No": prob_no,
            "prob_To some extent": prob_part,
            "prob_Yes": prob_yes,
            "confidence": confidence,
            "input_mode": "with_context",
            "raw_rationale": (
                None if probabilistic else ["Rubric rationale for test row."] * n
            ),
        },
        columns=PREDICTION_COLUMNS,
    )
    return out


def _populate_all_predictions(config: ExperimentConfig, df: pd.DataFrame) -> None:
    """Save 18 realistic synthetic prediction parquets (3 methods x 3 regimes x 2 tasks)."""
    err_rates = {
        ("tfidf", "unseen_conversations"): 0.25,
        ("tfidf", "lofo_with_conversation_overlap"): 0.34,
        ("tfidf", "lofo_strict"): 0.38,
        ("embeddings", "unseen_conversations"): 0.16,
        ("embeddings", "lofo_with_conversation_overlap"): 0.22,
        ("embeddings", "lofo_strict"): 0.27,
        ("llm_judge", "unseen_conversations"): 0.12,
        ("llm_judge", "lofo_with_conversation_overlap"): 0.12,
        ("llm_judge", "lofo_strict"): 0.12,
    }
    seed = 100
    for method in METHODS:
        for regime in REGIMES:
            for task in TASKS:
                seed += 1
                pred_df = _make_synthetic_predictions(
                    df,
                    method=method,
                    regime=regime,
                    task=task,
                    error_rate=err_rates[(method, regime)],
                    seed=seed,
                    probabilistic=(method != "llm_judge"),
                )
                out_path = prediction_path(config.paths.predictions_dir, method, regime, task)
                save_predictions(pred_df, out_path, task=task)


def test_slice_metrics_match_sklearn_and_calibration(prepared_df: pd.DataFrame) -> None:
    pred_guid = _make_synthetic_predictions(
        prepared_df,
        method="embeddings",
        regime="lofo_with_conversation_overlap",
        task="providing_guidance",
        error_rate=0.2,
        seed=7,
        probabilistic=True,
    )
    labels = TASK_LABELS["providing_guidance"]
    res = compute_slice_metrics(pred_guid, task="providing_guidance", labels=labels)

    y_true = pred_guid["y_true"].to_numpy()
    y_pred = pred_guid["y_pred"].to_numpy()

    assert res["macro_f1"] == pytest.approx(
        f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), abs=1e-12
    )
    assert res["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred), abs=1e-12)
    assert res["cohen_kappa"] == pytest.approx(
        cohen_kappa_score(y_true, y_pred, labels=labels), abs=1e-12
    )
    assert res["qwk"] == pytest.approx(
        cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic"), abs=1e-12
    )
    assert len(res["per_class"]) == 3
    assert sum(c["support"] for c in res["per_class"]) == len(pred_guid)

    cal = res["calibration"]
    assert cal is not None
    assert 0.0 <= cal["brier_score"] <= 2.0
    assert 0.0 <= cal["ece"] <= 1.0
    assert sum(b["count"] for b in cal["bins"]) == len(pred_guid)

    # Binary revealing_answer should have NaN QWK, and non-probabilistic judge has calibration=None
    pred_judge = _make_synthetic_predictions(
        prepared_df,
        method="llm_judge",
        regime="lofo_with_conversation_overlap",
        task="revealing_answer",
        error_rate=0.15,
        seed=8,
        probabilistic=False,
    )
    res_j = compute_slice_metrics(
        pred_judge, task="revealing_answer", labels=TASK_LABELS["revealing_answer"]
    )
    assert np.isnan(res_j["qwk"])
    assert res_j["calibration"] is None
    assert compute_calibration_metrics(pred_judge, TASK_LABELS["revealing_answer"]) is None


def test_cluster_bootstrap_matches_naive_conversation_resampling_and_is_deterministic(
    prepared_df: pd.DataFrame,
) -> None:
    pred_df = _make_synthetic_predictions(
        prepared_df,
        method="tfidf",
        regime="lofo_with_conversation_overlap",
        task="providing_guidance",
        error_rate=0.28,
        seed=11,
        probabilistic=True,
    )
    labels = TASK_LABELS["providing_guidance"]
    n_boot = 60
    seed = 123

    res1 = cluster_bootstrap_ci(
        pred_df, labels=labels, task="providing_guidance", n_bootstrap=n_boot, seed=seed
    )
    # Shuffle rows: result must be 100% invariant and deterministic for the same seed
    shuffled = pred_df.sample(frac=1.0, random_state=999).reset_index(drop=True)
    res2 = cluster_bootstrap_ci(
        shuffled, labels=labels, task="providing_guidance", n_bootstrap=n_boot, seed=seed
    )

    for metric_name in ("macro_f1", "accuracy", "cohen_kappa", "qwk", "f1_No", "f1_To some extent", "f1_Yes"):
        assert res1[metric_name]["point_estimate"] == pytest.approx(
            res2[metric_name]["point_estimate"], abs=1e-12
        )
        assert res1[metric_name]["ci_low"] == pytest.approx(res2[metric_name]["ci_low"], abs=1e-12)
        assert res1[metric_name]["ci_high"] == pytest.approx(res2[metric_name]["ci_high"], abs=1e-12)

    # Exact equivalence to naive conversation-level row concatenation bootstrap
    unique_convs = sorted(pred_df["conversation_id"].unique().tolist(), key=str)
    conv_frames = [pred_df[pred_df["conversation_id"] == c] for c in unique_convs]
    rng = np.random.default_rng(seed)
    naive_f1 = []
    for _ in range(n_boot):
        chosen = rng.integers(0, len(unique_convs), size=len(unique_convs))
        boot_df = pd.concat([conv_frames[i] for i in chosen], ignore_index=True)
        naive_f1.append(
            f1_score(boot_df["y_true"], boot_df["y_pred"], labels=labels, average="macro", zero_division=0)
        )

    assert res1["macro_f1"]["ci_low"] == pytest.approx(np.percentile(naive_f1, 2.5), abs=1e-12)
    assert res1["macro_f1"]["ci_high"] == pytest.approx(np.percentile(naive_f1, 97.5), abs=1e-12)
    assert res1["macro_f1"]["n_clusters"] == len(unique_convs)


def test_cluster_bootstrap_reflects_conversation_level_variance() -> None:
    """Verify resampling happens at conversation level, not individual row level."""
    # 20 conversations x 7 tutors = 140 rows.
    # First 10 conversations: all 7 tutors predicted perfectly.
    # Last 10 conversations: all 7 tutors predicted wrong.
    rows = []
    for c in range(20):
        perfect = c < 10
        for t in range(7):
            y_true = "Yes" if t % 2 == 0 else "No"
            y_pred = y_true if perfect else ("No" if y_true == "Yes" else "Yes")
            rows.append(
                {
                    "row_id": f"c{c}_t{t}",
                    "conversation_id": f"conv_{c:02d}",
                    "y_true": y_true,
                    "y_pred": y_pred,
                }
            )
    df = pd.DataFrame(rows)
    labels = ["No", "Yes"]

    clustered = cluster_bootstrap_ci(
        df, labels=labels, task="revealing_answer", n_bootstrap=400, seed=42
    )
    # Row-level bootstrap (treating each row_id as its own cluster) would drastically underestimate width
    row_level = cluster_bootstrap_ci(
        df,
        labels=labels,
        task="revealing_answer",
        n_bootstrap=400,
        seed=42,
        cluster_col="row_id",
    )

    clustered_width = clustered["accuracy"]["ci_high"] - clustered["accuracy"]["ci_low"]
    row_width = row_level["accuracy"]["ci_high"] - row_level["accuracy"]["ci_low"]
    assert clustered_width > 2.0 * row_width


def test_paired_cluster_bootstrap_significance_and_identity(prepared_df: pd.DataFrame) -> None:
    labels = TASK_LABELS["revealing_answer"]
    # Method A: near-perfect; Method B: ~40% errors
    df_good = _make_synthetic_predictions(
        prepared_df,
        method="llm_judge",
        regime="lofo_with_conversation_overlap",
        task="revealing_answer",
        error_rate=0.02,
        seed=21,
        probabilistic=False,
    )
    df_weak = _make_synthetic_predictions(
        prepared_df,
        method="tfidf",
        regime="lofo_with_conversation_overlap",
        task="revealing_answer",
        error_rate=0.45,
        seed=22,
        probabilistic=True,
    )

    res = paired_cluster_bootstrap(
        df_good, df_weak, labels=labels, task="revealing_answer", n_bootstrap=200, seed=42
    )
    assert res["delta"] > 0.2
    assert res["ci_low"] > 0.0
    assert res["significant_95"] is True
    assert res["p_value"] < 0.05
    assert res["n_clusters"] == prepared_df["conversation_id"].nunique()

    # Identical methods -> delta == 0, non-significant, p == 1.0
    same = paired_cluster_bootstrap(
        df_good, df_good, labels=labels, task="revealing_answer", n_bootstrap=100, seed=42
    )
    assert same["delta"] == pytest.approx(0.0, abs=1e-12)
    assert same["ci_low"] == pytest.approx(0.0, abs=1e-12)
    assert same["ci_high"] == pytest.approx(0.0, abs=1e-12)
    assert same["significant_95"] is False
    assert same["p_value"] == pytest.approx(1.0, abs=1e-12)


def test_best_method_claim_requires_significance_against_every_other_method() -> None:
    regime_df = pd.DataFrame({"method": ["tfidf", "embeddings", "llm_judge"]})

    def pair(a: str, b: str, delta: float, sig: bool) -> dict[str, Any]:
        return {
            "regime": "lofo_strict",
            "task": "revealing_answer",
            "method_a": a,
            "method_b": b,
            "delta": delta,
            "significant_95": sig,
        }

    all_sig = pd.DataFrame(
        [pair("llm_judge", "tfidf", 0.1, True), pair("embeddings", "llm_judge", -0.1, True)]
    )
    assert _is_significantly_best(all_sig, regime_df, "lofo_strict", "revealing_answer", "llm_judge")

    one_not_sig = pd.DataFrame(
        [pair("llm_judge", "tfidf", 0.1, True), pair("llm_judge", "embeddings", 0.05, False)]
    )
    assert not _is_significantly_best(
        one_not_sig, regime_df, "lofo_strict", "revealing_answer", "llm_judge"
    )
    # Missing pairwise comparison or empty table never supports a "best" claim
    assert not _is_significantly_best(
        all_sig.iloc[:1], regime_df, "lofo_strict", "revealing_answer", "llm_judge"
    )
    assert not _is_significantly_best(
        pd.DataFrame(), regime_df, "lofo_strict", "revealing_answer", "llm_judge"
    )


def test_metrics_from_confusion_matrix_handles_empty_matrix() -> None:
    cm = np.zeros((2, 2), dtype=np.int64)
    out = metrics_from_confusion_matrix(cm, labels=["No", "Yes"], compute_qwk=False)
    assert np.isnan(out["macro_f1"])
    assert np.isnan(out["accuracy"])


def test_error_analysis_cooccurrence_subtypes_and_examples(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
) -> None:
    preds = {
        ("tfidf", "lofo_with_conversation_overlap", "revealing_answer"): _make_synthetic_predictions(
            prepared_df,
            method="tfidf",
            regime="lofo_with_conversation_overlap",
            task="revealing_answer",
            error_rate=0.3,
            seed=31,
            probabilistic=True,
        ),
        ("llm_judge", "lofo_with_conversation_overlap", "revealing_answer"): _make_synthetic_predictions(
            prepared_df,
            method="llm_judge",
            regime="lofo_with_conversation_overlap",
            task="revealing_answer",
            error_rate=0.15,
            seed=32,
            probabilistic=False,
        ),
    }

    summary, examples_df = run_error_analysis(
        predictions=preds,
        dataset_df=prepared_df,
        output_dir=tmp_config.paths.evaluation_dir,
    )

    assert (tmp_config.paths.evaluation_dir / "error_analysis_summary.json").exists()
    assert (tmp_config.paths.evaluation_dir / "error_examples.csv").exists()

    # Check raw subtypes include both correct and incorrect revealed answers
    subtypes = {r["revealing_answer_raw"] for r in summary["error_by_revealing_subtype"]}
    assert "Yes (and the answer is correct)" in subtypes
    assert "Yes (but the answer is incorrect)" in subtypes
    assert "No" in subtypes

    # Check dual-behavior co-occurrence analysis
    assert summary["dataset_cooccurrence"]["dual_behavior_count"] > 0
    assert any(r["is_dual_behavior"] for r in summary["error_by_cooccurrence"])
    assert len(summary["dual_behavior_comparison"]) == 2
    assert len(summary["confusion_pairs"]) > 0
    assert len(summary["disagreement_summary"]) == 1

    # Check both error example types exported
    assert "high_confidence_error" in set(examples_df["error_type"])
    assert "method_disagreement" in set(examples_df["error_type"])


def test_full_evaluation_figures_report_and_cli(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    _populate_all_predictions(tmp_config, prepared_df)

    # Run metadata that the report must read instead of config defaults
    pred_dir = tmp_config.paths.predictions_dir
    (pred_dir / "tfidf_tuning_summary.json").write_text(
        json.dumps({"input_mode": "with_context", "n_inner_folds": 3, "folds": []}),
        encoding="utf-8",
    )
    (pred_dir / "llm_judge_run_stats.json").write_text(
        json.dumps(
            {
                "model": "test-org/actual-judge-model",
                "backend": "local_vllm",
                "provider": "local_vllm",
                "temperature": 0.0,
                "prompt_hash": "abc123",
                "total_rows": len(prepared_df),
            }
        ),
        encoding="utf-8",
    )
    (pred_dir / "embeddings_tuning_summary.json").write_text(
        json.dumps(
            {
                "input_mode": "with_context",
                "embedding_extraction": {"backend": "local", "model_name": "test-org/actual-embedder"},
            }
        ),
        encoding="utf-8",
    )

    # Write a standalone YAML config pointing to tmp_path so we can test the CLI entrypoints too
    cfg_yaml = tmp_config.paths.data_processed.parent / "test_experiment.yaml"
    cfg_dict: dict[str, Any] = json.loads(tmp_config.model_dump_json())
    cfg_yaml.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    # 1. Run via library API
    eval_res = run_evaluation(tmp_config, dataset_df=prepared_df)
    assert len(eval_res["overall_metrics"]) == 18
    assert len(eval_res["paired_comparisons"]) == 18
    assert eval_res["per_family_metrics"]["tutor_family"].nunique() == 6

    # 2. Generate figures
    figs = generate_figures(tmp_config)
    assert len(figs) == 5
    for fig_path in figs.values():
        assert fig_path.exists()
        assert fig_path.stat().st_size > 1000
        assert fig_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # 3. Generate English report
    rep_path = generate_report(tmp_config)
    assert rep_path.exists()
    text = rep_path.read_text(encoding="utf-8")
    for heading in (
        "## 1. Executive Summary",
        "## 2. Dataset & Label Distribution",
        "## 3. Experimental Protocol & Methodological Guarantees",
        "## 4. Main Results & Uncertainty",
        "## 5. Per-Class & Per-Family Generalization Analysis",
        "## 6. Calibration & Reliability Conditions",
        "## 7. Frequent Error Analysis",
        "## 8. Limitations & Scope",
    ):
        assert heading in text
    for fig_name in (
        "macro_f1_comparison.png",
        "lofo_family_heatmap.png",
        "confusion_matrices.png",
        "calibration_reliability.png",
        "cooccurrence_errors.png",
    ):
        assert fig_name in text

    # Strict regime appears in tables, and config values come from run artifacts
    assert "LOFO Strict (Family × Conversation)" in text
    assert "Leakage (Overlap − Strict)" in text
    assert "Revealing=Yes Prevalence" in text
    assert "`test-org/actual-judge-model`" in text
    assert "Qwen" not in text
    assert "backend: `local`" in text
    assert "`test-org/actual-embedder`" in text
    assert "(50 replicates" in text

    # Prevalence/support columns belong only to the revealing_answer per-family tables
    for block in text.split("**"):
        if block.startswith("Providing Guidance (3-Class Ordinal) —"):
            table = text.split(block, 1)[1].split("\n\n", 2)[1]
            assert "Revealing=Yes Prevalence" not in table
        if block.startswith("Revealing the Answer (Binary) —") and "LOFO" in block:
            table = text.split(block, 1)[1].split("\n\n", 2)[1]
            assert "Revealing=Yes Prevalence" in table

    # A regime shown in the report without its prediction file must fail loudly
    prediction_path(pred_dir, "tfidf", "lofo_strict", "revealing_answer").unlink()
    with pytest.raises(FileNotFoundError, match="lofo_strict_revealing_answer"):
        generate_report(tmp_config)
    _populate_all_predictions(tmp_config, prepared_df)

    # 4. Verify CLI entrypoints (`metrics`, `figures`, `report`)
    metrics_main(["--config", str(cfg_yaml), "--n-bootstrap", "30"])
    figures_main(["--config", str(cfg_yaml)])
    report_main(["--config", str(cfg_yaml)])
    assert Path(tmp_config.paths.report_path).exists()
