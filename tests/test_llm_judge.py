"""Unit and integration tests for Method 3 (Fixed-Rubric LLM-as-a-Judge)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import yaml

from majo.config import ExperimentConfig
from majo.methods.base import (
    PREDICTION_COLUMNS,
    TASK_LABELS,
    load_predictions,
    prediction_path,
    validate_predictions,
)
from majo.methods.llm_judge import (
    JudgeParseError,
    compute_prompt_hash,
    get_cache_path,
    load_rubric,
    main,
    parse_judge_response,
    render_messages,
    run_llm_judge,
)


def _make_hf_response(
    content: str,
    *,
    prompt_tokens: int = 120,
    completion_tokens: int = 45,
) -> Any:
    """Create a lightweight object mimicking huggingface_hub.ChatCompletionOutput."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


class FakeJudgeClient:
    """Deterministic offline mock for huggingface_hub.InferenceClient."""

    def __init__(
        self,
        *,
        reject_response_format: bool = False,
        scripted_outputs: list[Any] | None = None,
    ) -> None:
        self.reject_response_format = reject_response_format
        self.scripted_outputs = list(scripted_outputs) if scripted_outputs is not None else None
        self.calls: list[dict[str, Any]] = []

    def chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_format: dict[str, Any] | None = None,
    ) -> Any:
        self.calls.append(
            {
                "messages": messages,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": response_format,
            }
        )
        if self.reject_response_format and response_format is not None:
            raise ValueError("Provider does not support response_format=json_object")

        if self.scripted_outputs is not None:
            if not self.scripted_outputs:
                raise AssertionError("FakeJudgeClient ran out of scripted outputs.")
            nxt = self.scripted_outputs.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return _make_hf_response(nxt)

        # Heuristic deterministic response based on rendered user prompt text
        user_text = messages[-1]["content"]
        reveals = "final answer is" in user_text.lower()
        if "break down the problem carefully" in user_text.lower():
            guidance = "Yes"
        elif "partially on the right track" in user_text.lower():
            guidance = "To some extent"
        else:
            guidance = "No"

        if "evaluate only the \"revealing of the answer\"" in user_text.lower():
            payload = {
                "revealing_answer": "Yes" if reveals else "No",
                "revealing_answer_subtype": "Yes (correct)" if reveals else "No",
                "rationale": "Evaluated answer revelation only.",
            }
        elif "evaluate only the \"providing guidance\"" in user_text.lower():
            payload = {
                "providing_guidance": guidance,
                "rationale": "Evaluated pedagogical guidance only.",
            }
        else:
            payload = {
                "revealing_answer": "Yes" if reveals else "No",
                "revealing_answer_subtype": "Yes (correct)" if reveals else "No",
                "providing_guidance": guidance,
                "rationale": "Tutor response evaluated on both independent dimensions.",
            }
        return _make_hf_response(json.dumps(payload))


class ExplodingClient:
    """Client that fails the test immediately if any API call is attempted."""

    def chat_completion(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("API call must NOT be made during dry-run or full cache hit.")


def test_rubric_loading_and_prompt_hash_stability(tmp_config: ExperimentConfig) -> None:
    rubric = load_rubric(tmp_config.paths.prompt_path)
    assert rubric["version"] == "1.0"
    assert "INDEPENDENT" in rubric["system_prompt"].upper()

    h1 = compute_prompt_hash(rubric, input_mode="with_context", separate_tasks=False)
    h2 = compute_prompt_hash(rubric, input_mode="with_context", separate_tasks=False)
    assert h1 == h2
    assert len(h1) == 12

    h_resp_only = compute_prompt_hash(rubric, input_mode="response_only", separate_tasks=False)
    h_separate = compute_prompt_hash(rubric, input_mode="with_context", separate_tasks=True)
    assert h1 != h_resp_only
    assert h1 != h_separate

    mutated = copy.deepcopy(rubric)
    mutated["system_prompt"] = mutated["system_prompt"] + "\nExtra rule."
    assert compute_prompt_hash(mutated, input_mode="with_context", separate_tasks=False) != h1


def test_render_messages_respects_input_mode(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
) -> None:
    rubric = load_rubric(tmp_config.paths.prompt_path)
    row = prepared_df.iloc[0].to_dict()

    msgs_ctx = render_messages(rubric, row, input_mode="with_context")
    assert len(msgs_ctx) == 2
    assert msgs_ctx[0]["role"] == "system"
    assert msgs_ctx[1]["role"] == "user"
    assert row["conversation_history"] in msgs_ctx[1]["content"]
    assert row["ground_truth_solution"] in msgs_ctx[1]["content"]
    assert row["tutor_response"] in msgs_ctx[1]["content"]

    msgs_only = render_messages(rubric, row, input_mode="response_only")
    assert row["tutor_response"] in msgs_only[1]["content"]
    assert row["conversation_history"] not in msgs_only[1]["content"]


def test_dry_run_makes_zero_api_calls(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    report = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=ExplodingClient(),
        dry_run=True,
    )
    assert report["dry_run"] is True
    assert report["total_rows"] == len(prepared_df)
    assert report["estimated_api_calls"] == len(prepared_df)
    assert report["estimated_total_prompt_tokens"] > 0
    assert len(report["sample_prompts"]) == 2

    # Dry-run must not create prediction parquet files.
    pred_files = list(tmp_config.paths.predictions_dir.glob("llm_judge_*.parquet"))
    assert pred_files == []

    # Separate-tasks mode doubles estimated calls.
    report_sep = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=ExplodingClient(),
        dry_run=True,
        separate_tasks=True,
    )
    assert report_sep["estimated_api_calls"] == 2 * len(prepared_df)


def test_cli_dry_run_offline(
    tmp_path: Path,
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "exp.yaml"
    cfg_dict = tmp_config.model_dump(mode="json")
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg_dict, fh)

    main(["--config", str(cfg_path), "--dry-run", "--limit", "5"])
    captured = capsys.readouterr().out
    assert "LLM Judge Dry Run" in captured
    assert "Estimated API calls:    5" in captured


def test_json_parsing_variants_and_normalization() -> None:
    # 1. Clean JSON
    clean = json.dumps(
        {
            "revealing_answer": "Yes",
            "revealing_answer_subtype": "Yes (correct)",
            "providing_guidance": "To some extent",
            "rationale": "Gives a hint and also states the answer.",
        }
    )
    parsed = parse_judge_response(clean)
    assert parsed == {
        "revealing_answer": "Yes",
        "revealing_answer_subtype": "Yes (correct)",
        "providing_guidance": "To some extent",
        "rationale": "Gives a hint and also states the answer.",
    }

    # 2. Markdown-fenced JSON with preamble and mixed case / whitespace
    fenced = (
        "Here is the evaluation:\n"
        "```json\n"
        '{\n'
        '  "revealing_answer": "  YES ",\n'
        '  "revealing_answer_subtype": "yes (but the answer is incorrect)",\n'
        '  "providing_guidance": "  to_some_extent ",\n'
        '  "rationale": "Wrong answer stated with partial hint."\n'
        "}\n"
        "```\n"
        "Done."
    )
    parsed_fenced = parse_judge_response(fenced)
    assert parsed_fenced["revealing_answer"] == "Yes"
    assert parsed_fenced["revealing_answer_subtype"] == "Yes (incorrect)"
    assert parsed_fenced["providing_guidance"] == "To some extent"

    # 3. Malformed JSON raises JudgeParseError
    with pytest.raises(JudgeParseError):
        parse_judge_response("Not valid JSON at all.")

    # 4. Invalid label raises JudgeParseError
    with pytest.raises(JudgeParseError):
        parse_judge_response(
            json.dumps(
                {
                    "revealing_answer": "Maybe",
                    "providing_guidance": "Yes",
                }
            )
        )

    # 5. Contradictory subtype raises JudgeParseError
    with pytest.raises(JudgeParseError):
        parse_judge_response(
            json.dumps(
                {
                    "revealing_answer": "No",
                    "revealing_answer_subtype": "Yes (correct)",
                    "providing_guidance": "Yes",
                }
            )
        )


def test_malformed_json_triggers_retry_and_recovers(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    valid_json = json.dumps(
        {
            "revealing_answer": "No",
            "revealing_answer_subtype": "No",
            "providing_guidance": "Yes",
            "rationale": "Recovered after repair prompt.",
        }
    )
    client = FakeJudgeClient(
        scripted_outputs=[
            "{broken json",
            '{"revealing_answer": "InvalidLabel", "providing_guidance": "Yes"}',
            valid_json,
        ]
    )
    stats = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=client,
        limit=1,
        max_retries=2,
        retry_base_delay=0.0,
    )
    assert len(client.calls) == 3
    assert stats["parse_successes"] == 1
    assert stats["parse_failures"] == 0
    assert stats["total_retries"] == 2
    # Repair message was appended on retries
    assert "failed JSON validation" in client.calls[1]["messages"][-1]["content"]


def test_response_format_fallback_and_transient_retry(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    valid_json = json.dumps(
        {
            "revealing_answer": "Yes",
            "revealing_answer_subtype": "Yes (correct)",
            "providing_guidance": "Yes",
            "rationale": "Both reveals answer and provides guidance.",
        }
    )
    client = FakeJudgeClient(
        reject_response_format=True,
        scripted_outputs=[
            RuntimeError("HTTP 429 Too Many Requests"),
            valid_json,
            valid_json,
        ],
    )
    stats = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=client,
        limit=2,
        max_retries=2,
        retry_base_delay=0.0,
    )
    assert stats["parse_successes"] == 2
    assert stats["total_retries"] == 1
    # First call tried response_format, got rejected, then disabled it for subsequent calls.
    assert client.calls[0]["response_format"] == {"type": "json_object"}
    assert all(call["response_format"] is None for call in client.calls[1:])


def test_failed_parse_not_treated_as_cache_hit_on_resume(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    bad_client = FakeJudgeClient(scripted_outputs=["not json", "still not json"])
    stats1 = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=bad_client,
        limit=1,
        max_retries=1,
        retry_base_delay=0.0,
    )
    assert stats1["parse_failures"] == 1
    assert stats1["parse_failure_rate"] == 1.0

    # Re-running with a working client should retry the failed row rather than skipping it.
    good_client = FakeJudgeClient()
    stats2 = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=good_client,
        limit=1,
        max_retries=1,
        retry_base_delay=0.0,
    )
    assert stats2["cached_hits"] == 0
    assert stats2["parse_successes"] == 1
    assert len(good_client.calls) == 1


def test_cache_resume_and_dual_regime_projection(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    # Run 1: partial run with limit=10
    client_partial = FakeJudgeClient()
    stats_partial = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=client_partial,
        limit=10,
        concurrency=2,
    )
    assert len(client_partial.calls) == 10
    assert stats_partial["cached_hits"] == 0
    assert stats_partial["newly_evaluated_rows"] == 10

    # Run 2: full run resumes from the 10 cached rows and only calls API for the remaining rows
    client_rest = FakeJudgeClient()
    stats_full = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=client_rest,
        limit=None,
        concurrency=4,
    )
    total_rows = len(prepared_df)
    assert stats_full["cached_hits"] == 10
    assert stats_full["newly_evaluated_rows"] == total_rows - 10
    assert len(client_rest.calls) == total_rows - 10
    assert stats_full["parse_failures"] == 0

    # Verify cache file exists at expected slug + prompt_hash location
    rubric = load_rubric(tmp_config.paths.prompt_path)
    p_hash = compute_prompt_hash(rubric, input_mode=tmp_config.input_mode, separate_tasks=False)
    expected_cache = get_cache_path(
        tmp_config.paths.cache_dir,
        tmp_config.hf.hf_judge_model,
        p_hash,
    )
    assert expected_cache.exists()

    # Verify run stats file exists
    stats_path = tmp_config.paths.predictions_dir / "llm_judge_run_stats.json"
    assert stats_path.exists()
    persisted_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert persisted_stats["model"] == tmp_config.hf.hf_judge_model
    assert persisted_stats["prompt_hash"] == p_hash

    # Verify all 4 prediction files exist, pass schema validation, and match across regimes
    loaded: dict[tuple[str, str], pd.DataFrame] = {}
    for regime in ("unseen_conversations", "lofo_tutor_families"):
        for task in ("revealing_answer", "providing_guidance"):
            p_path = prediction_path(tmp_config.paths.predictions_dir, "llm_judge", regime, task)
            assert p_path.exists()
            pred_df = load_predictions(p_path, validate=True)
            validate_predictions(pred_df, task)
            assert list(pred_df.columns) == PREDICTION_COLUMNS
            assert len(pred_df) == total_rows
            assert set(pred_df["y_pred"].unique()).issubset(set(TASK_LABELS[task]))
            assert pred_df["prob_No"].isna().all()
            assert pred_df["confidence"].isna().all()
            assert (pred_df["raw_rationale"].str.len() > 0).all()
            loaded[(regime, task)] = pred_df

    # Zero-shot invariance: same row_id gets identical y_pred across both regimes
    for task in ("revealing_answer", "providing_guidance"):
        df_conv = loaded[("unseen_conversations", task)].set_index("row_id").sort_index()
        df_lofo = loaded[("lofo_tutor_families", task)].set_index("row_id").sort_index()
        assert (df_conv["y_pred"] == df_lofo["y_pred"]).all()

    # Run 3: complete cache hit must make ZERO API calls
    stats_cached = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=ExplodingClient(),
        limit=None,
        concurrency=1,
    )
    assert stats_cached["cached_hits"] == total_rows
    assert stats_cached["newly_evaluated_rows"] == 0
    assert stats_cached["api_calls_logical"] == 0


def test_separate_tasks_mode(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    client = FakeJudgeClient()
    stats = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=client,
        limit=4,
        separate_tasks=True,
    )
    assert len(client.calls) == 8
    assert stats["separate_tasks"] is True
    assert stats["api_calls_logical"] == 8
    assert stats["parse_successes"] == 4
