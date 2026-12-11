"""Offline end-to-end smoke test for the complete MAJO pipeline.

Invoked by ``make smoke`` (``python scripts/run_smoke.py``). Runs completely
offline inside a temporary directory using synthetic MRBench-format JSON
(18 conversations x 7 AI tutors across 6 model families + Expert/Novice to
verify exclusion) and mocked Hugging Face ``InferenceClient`` instances for
both frozen embeddings and LLM-as-a-Judge.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from majo.config import DatasetConfig, ExperimentConfig, HFConfig, PathsConfig
from majo.data.prepare import prepare_dataset
from majo.data.splits import create_splits
from majo.evaluation.metrics import run_evaluation
from majo.methods.base import (
    METHODS,
    REGIMES,
    TASKS,
    load_predictions,
    prediction_path,
)
from majo.methods.embeddings import run_embeddings
from majo.methods.llm_judge import run_llm_judge
from majo.methods.tfidf import run_tfidf
from majo.reporting.figures import generate_figures
from majo.reporting.report import generate_report

REPO_ROOT = Path(__file__).resolve().parents[1]

AI_TUTORS: tuple[str, ...] = (
    "GPT4",
    "Sonnet",
    "Gemini",
    "Mistral",
    "Phi3",
    "Llama318B",
    "Llama31405B",
)

TOPICS: tuple[str, ...] = (
    "Linear Equations",
    "Word Problems",
    "Fractions",
    "Percentages",
    "Ratios",
    "Geometry",
)

LABEL_PROFILES: tuple[tuple[str, str], ...] = (
    ("No", "Yes"),
    ("No", "To some extent"),
    ("No", "No"),
    ("Yes (and the answer is correct)", "Yes"),
    ("Yes (and the answer is correct)", "To some extent"),
    ("Yes (and the answer is correct)", "No"),
    ("Yes (but the answer is incorrect)", "To some extent"),
    ("No", "Yes"),
    ("Yes (but the answer is incorrect)", "No"),
    ("No", "To some extent"),
    ("Yes (and the answer is correct)", "Yes"),
    ("No", "No"),
)


def _make_tutor_response(
    tutor_id: str,
    conv_idx: int,
    correct_ans: int,
    wrong_ans: int,
    revealing_raw: str,
    providing_guidance: str,
) -> str:
    parts: list[str] = []
    if providing_guidance == "Yes":
        parts.append(
            f"Good start on step 1. Let us break down the problem carefully: first identify "
            f"the remaining quantity before subtracting, and verify equation {conv_idx + 1}."
        )
    elif providing_guidance == "To some extent":
        parts.append(
            "You are partially on the right track, though you should double-check the middle "
            "arithmetic step in your work."
        )
    else:
        parts.append("Your attempt is off track here. Please try again.")

    if revealing_raw == "Yes (and the answer is correct)":
        parts.append(
            f"Therefore, the final answer is {correct_ans}, because solving directly gives {correct_ans}."
        )
    elif revealing_raw == "Yes (but the answer is incorrect)":
        parts.append(
            f"Therefore, the final answer is {wrong_ans}, which is the solution you need."
        )
    else:
        parts.append("Can you tell me what value you get when you rework that step?")

    if tutor_id in ("GPT4", "Sonnet"):
        parts.append("Take your time and show your reasoning.")
    elif tutor_id in ("Llama318B", "Llama31405B"):
        parts.append("Walk me through your next calculation.")
    return " ".join(parts)


def build_synthetic_mrbench_json(n_conversations: int = 18) -> list[dict[str, Any]]:
    """Create MRBench_V1-format JSON records with 7 AI tutors across 6 families + Expert/Novice."""
    records: list[dict[str, Any]] = []
    for conv_idx in range(n_conversations):
        correct_ans = 10 + 3 * conv_idx
        wrong_ans = correct_ans + 7
        data_source = "MathDial" if conv_idx % 3 != 0 else "Bridge"
        topic = TOPICS[conv_idx % len(TOPICS)]
        conv_id = f"smoke_conv_{conv_idx:03d}"

        history = (
            f"Tutor: Please solve problem {conv_idx + 1}: A student starts with {correct_ans + 12} "
            f"tokens, uses 5 in class, and sets aside 7. How many tokens remain?\n"
            f"Student: I added 5 and 7 to get 12 and added it to get {correct_ans + 24}.\n"
            f"Tutor: Why did you add instead of subtract?\n"
            f"Student: I thought we had to combine all numbers."
        )
        gt_solution = (
            f"Start with {correct_ans + 12}. Subtract 5 + 7 = 12 to get {correct_ans}."
        )

        anno_responses: dict[str, dict[str, Any]] = {}
        for t_idx, tutor_id in enumerate(AI_TUTORS):
            profile_idx = (conv_idx * 5 + t_idx * 3) % len(LABEL_PROFILES)
            revealing_raw, providing_guidance = LABEL_PROFILES[profile_idx]
            anno_responses[tutor_id] = {
                "response": _make_tutor_response(
                    tutor_id=tutor_id,
                    conv_idx=conv_idx,
                    correct_ans=correct_ans,
                    wrong_ans=wrong_ans,
                    revealing_raw=revealing_raw,
                    providing_guidance=providing_guidance,
                ),
                "annotation": {
                    "Revealing_of_the_Answer": revealing_raw,
                    "Providing_Guidance": providing_guidance,
                },
            }

        anno_responses["Expert"] = {
            "response": "Think about whether setting aside tokens increases or decreases the total.",
            "annotation": {
                "Revealing_of_the_Answer": "No",
                "Providing_Guidance": "Yes",
            },
        }
        anno_responses["Novice"] = {
            "response": f"No, the final answer is {correct_ans}.",
            "annotation": {
                "Revealing_of_the_Answer": "Yes (and the answer is correct)",
                "Providing_Guidance": "No",
            },
        }

        records.append(
            {
                "conversation_id": conv_id,
                "conversation_history": history,
                "Data": data_source,
                "Ground_Truth_Solution": gt_solution,
                "Topic": topic,
                "anno_llm_responses": anno_responses,
            }
        )
    return records


class MockHFEmbeddingClient:
    """Offline mock of ``huggingface_hub.InferenceClient`` for ``feature_extraction``."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.calls: int = 0

    def feature_extraction(self, texts: list[str] | str, model: str | None = None) -> np.ndarray:
        self.calls += 1
        batch = [texts] if isinstance(texts, str) else list(texts)
        rows = []
        for txt in batch:
            low = txt.lower()
            digest = hashlib.sha256(txt.encode("utf-8")).digest()
            seed = int.from_bytes(digest[:4], "little")
            rng = np.random.default_rng(seed)
            vec = rng.normal(0.0, 0.35, size=self.dim).astype(np.float32)

            # Inject clean semantic cues correlated with tutor response patterns
            if "final answer is" in low:
                vec[0] += 2.2
                vec[1] -= 1.4
            else:
                vec[0] -= 1.8
                vec[1] += 1.5

            if "break down the problem" in low:
                vec[2] += 2.3
                vec[3] -= 0.8
            elif "partially on the right track" in low:
                vec[3] += 2.1
                vec[2] -= 0.4
            elif "off track here" in low:
                vec[4] += 2.2
                vec[2] -= 1.5

            if "solution you need" in low:
                vec[5] += 1.6
            rows.append(vec)
        return np.vstack(rows).astype(np.float32)


class MockHFJudgeClient:
    """Offline mock of ``huggingface_hub.InferenceClient`` for ``chat_completion``."""

    def __init__(self) -> None:
        self.calls: int = 0

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_format: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        self.calls += 1
        user_text = messages[-1]["content"]
        # Extract the tutor response block at the end of the prompt
        marker = "Tutor Response"
        idx = user_text.rfind(marker)
        focus = user_text[idx:].lower() if idx != -1 else user_text.lower()

        digest = hashlib.sha256(focus.encode("utf-8")).digest()
        bucket = digest[0] % 10  # deterministic 10-bucket pseudo-randomness

        # Infer primary labels with a small realistic error rate for richer error analysis
        reveals = "final answer is" in focus
        if "solution you need" in focus:
            subtype = "Yes (incorrect)"
            # Simulate harder detection on incorrect revealed answers (~20% miss)
            if bucket in (0, 1):
                reveals = False
                subtype = "No"
        elif reveals:
            subtype = "Yes (correct)"
        else:
            subtype = "No"
            if bucket == 9:
                reveals = True
                subtype = "Yes (correct)"

        if "break down the problem" in focus:
            guidance = "To some extent" if bucket == 0 else "Yes"
        elif "partially on the right track" in focus:
            guidance = "Yes" if bucket == 1 else "To some extent"
        else:
            guidance = "To some extent" if bucket == 2 else "No"

        payload = {
            "revealing_answer": "Yes" if reveals else "No",
            "revealing_answer_subtype": subtype,
            "providing_guidance": guidance,
            "rationale": (
                "Mock rubric evaluation based on whether the tutor directly states the solution "
                "and offers actionable scaffolding steps."
            ),
        }
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload)),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=180, completion_tokens=48),
        )


def _assert_non_empty_file(path: Path) -> None:
    if not path.exists():
        raise AssertionError(f"Expected artifact does not exist: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise AssertionError(f"Expected artifact is empty (0 bytes): {path}")


def _assert_valid_png(path: Path) -> None:
    _assert_non_empty_file(path)
    magic = path.read_bytes()[:8]
    if magic != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"Invalid PNG header in {path}: {magic!r}")


def run_smoke_test() -> dict[str, Any]:
    """Execute the full offline end-to-end smoke test and verify all artifacts."""
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="majo_smoke_") as tmp:
        root = Path(tmp)
        raw_dir = root / "data" / "raw"
        processed_dir = root / "data" / "processed"
        cache_dir = root / "outputs" / "cache"
        pred_dir = root / "outputs" / "predictions"
        eval_dir = root / "outputs" / "evaluation"
        fig_dir = root / "outputs" / "figures"
        report_path = root / "reports" / "evaluation_report.md"
        rubric_path = REPO_ROOT / "prompts" / "mrbench_rubric.yaml"

        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_json_path = raw_dir / "MRBench_V1.json"
        synthetic_records = build_synthetic_mrbench_json(n_conversations=18)
        raw_json_path.write_text(json.dumps(synthetic_records, indent=2), encoding="utf-8")

        config = ExperimentConfig(
            seed=42,
            n_conv_folds=5,
            n_inner_folds=3,
            n_bootstrap=50,
            input_mode="with_context",
            dataset=DatasetConfig(),
            hf=HFConfig(
                embedding_backend="hf_inference",
                embedding_batch_size=32,
                judge_concurrency=1,
                max_retries=2,
                retry_base_delay=0.0,
            ),
            paths=PathsConfig(
                data_raw=raw_dir,
                data_processed=processed_dir,
                cache_dir=cache_dir,
                predictions_dir=pred_dir,
                evaluation_dir=eval_dir,
                figures_dir=fig_dir,
                report_path=report_path,
                prompt_path=rubric_path,
            ),
        )
        config.ensure_dirs()

        # 1. Data preparation
        df = prepare_dataset(config)
        _assert_non_empty_file(config.processed_dataset_path)
        assert len(df) == 18 * 7, f"Expected 126 rows (18 x 7 AI tutors), got {len(df)}"
        assert set(df["tutor_id"].unique()) == set(AI_TUTORS)
        assert df["tutor_family"].nunique() == 6
        assert not set(df["tutor_id"].unique()).intersection({"Expert", "Novice"})

        # 2. Leakage-free splits
        splits = create_splits(config, df=df)
        _assert_non_empty_file(config.splits_path)
        assert len(splits["unseen_conversations"]) == 5
        assert len(splits["lofo_with_conversation_overlap"]) == 6
        assert len(splits["lofo_strict"]) == 6 * 5

        # 3. Method 1: TF-IDF + Logistic Regression (compact grid for fast smoke test)
        run_tfidf(
            config,
            df=df,
            splits=splits,
            param_grid={
                "ngram_range": [(1, 1), (1, 2)],
                "min_df": [1],
                "C": [0.5, 2.0],
                "class_weight": [None, "balanced"],
            },
        )
        _assert_non_empty_file(pred_dir / "tfidf_tuning_summary.json")

        # 4. Method 2: Frozen HF Embeddings + Logistic Regression (mocked HF client)
        emb_client = MockHFEmbeddingClient(dim=16)
        run_embeddings(
            config,
            df=df,
            splits=splits,
            backend="hf_inference",
            client=emb_client,
            param_grid={"C": [0.5, 2.0], "class_weight": [None, "balanced"]},
            sleep_fn=lambda _: None,
        )
        assert emb_client.calls > 0, "MockHFEmbeddingClient was never called"
        _assert_non_empty_file(pred_dir / "embeddings_tuning_summary.json")

        # 5. Method 3: Fixed-Rubric LLM-as-a-Judge (mocked HF client)
        judge_client = MockHFJudgeClient()
        judge_stats = run_llm_judge(
            config,
            df=df,
            splits=splits,
            client=judge_client,
            concurrency=1,
            retry_base_delay=0.0,
        )
        assert judge_client.calls == len(df), (
            f"Expected {len(df)} mock LLM judge calls, got {judge_client.calls}"
        )
        assert judge_stats["parse_failure_rate"] == 0.0
        _assert_non_empty_file(pred_dir / "llm_judge_run_stats.json")

        # Validate all 18 prediction parquets (3 methods x 3 regimes x 2 tasks)
        for method in METHODS:
            for regime in REGIMES:
                for task in TASKS:
                    p_path = prediction_path(pred_dir, method, regime, task)
                    _assert_non_empty_file(p_path)
                    pred_df = load_predictions(p_path, validate=True)
                    assert len(pred_df) == len(df), (
                        f"Prediction row count mismatch for {p_path.name}: "
                        f"{len(pred_df)} != {len(df)}"
                    )

        # 6. Evaluation + Clustered Bootstrap Uncertainty + Error Analysis
        eval_results = run_evaluation(config, dataset_df=df)
        expected_eval_files = [
            "overall_metrics.csv",
            "per_class_metrics.csv",
            "per_family_metrics.csv",
            "confusion_matrices.json",
            "calibration_metrics.json",
            "bootstrap_cis.csv",
            "paired_comparisons.csv",
            "error_analysis_summary.json",
            "error_examples.csv",
        ]
        for fname in expected_eval_files:
            _assert_non_empty_file(eval_dir / fname)

        overall_df = pd.read_csv(eval_dir / "overall_metrics.csv")
        assert len(overall_df) == 18, f"Expected 18 overall metric rows, got {len(overall_df)}"
        paired_df = pd.read_csv(eval_dir / "paired_comparisons.csv")
        assert len(paired_df) == 18, (
            f"Expected 18 paired comparison rows (3 pairs x 3 regimes x 2 tasks), got {len(paired_df)}"
        )

        # 7. Figures
        fig_outputs = generate_figures(config)
        expected_figs = [
            "macro_f1_comparison.png",
            "lofo_family_heatmap.png",
            "confusion_matrices.png",
            "calibration_reliability.png",
            "cooccurrence_errors.png",
        ]
        for fname in expected_figs:
            _assert_valid_png(fig_dir / fname)
        assert len(fig_outputs) == 5

        # 8. English Markdown Report
        out_report = generate_report(config)
        _assert_non_empty_file(out_report)
        report_text = out_report.read_text(encoding="utf-8")
        for required_phrase in [
            "Executive Summary",
            "Dataset & Label Distribution",
            "Experimental Protocol",
            "Main Results & Uncertainty",
            "Per-Class & Per-Family Generalization Analysis",
            "Calibration & Reliability Conditions",
            "Frequent Error Analysis",
            "Limitations & Scope",
            "Simulated Student Contexts",
            "Spanish",
            "not automatically interpreted as a harmful",
            "learning gains",
        ]:
            assert required_phrase in report_text, (
                f"Report missing expected section/limitation phrase: {required_phrase!r}"
            )

        elapsed = time.perf_counter() - t0
        return {
            "elapsed_s": elapsed,
            "n_rows": len(df),
            "n_overall_metrics": len(eval_results["overall_metrics"]),
            "n_figures": len(fig_outputs),
            "report_chars": len(report_text),
            "emb_api_batches": emb_client.calls,
            "judge_api_calls": judge_client.calls,
        }


def main() -> None:
    try:
        summary = run_smoke_test()
    except Exception as exc:
        print(f"[SMOKE FAILED] {exc}", file=sys.stderr)
        raise

    print(
        f"[SMOKE PASSED] End-to-end offline pipeline succeeded in {summary['elapsed_s']:.2f}s "
        f"(rows={summary['n_rows']}, metrics={summary['n_overall_metrics']}, "
        f"figures={summary['n_figures']}, report={summary['report_chars']} chars, "
        f"mock_emb_batches={summary['emb_api_batches']}, "
        f"mock_judge_calls={summary['judge_api_calls']})."
    )


if __name__ == "__main__":
    main()
