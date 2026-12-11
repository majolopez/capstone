"""Unit and integration tests for Method 3 (Fixed-Rubric LLM-as-a-Judge)."""

from __future__ import annotations

import copy
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from majo.config import ExperimentConfig
from majo.methods.base import (
    PREDICTION_COLUMNS,
    REGIMES,
    TASK_LABELS,
    TASKS,
    load_predictions,
    prediction_path,
    validate_predictions,
)
from majo.methods.llm_judge import (
    JudgeParseError,
    LocalTransformersJudgeClient,
    LocalVLLMJudgeClient,
    compute_prompt_hash,
    get_cache_path,
    load_rubric,
    main,
    parse_judge_response,
    render_messages,
    run_llm_judge,
    strip_thinking_blocks,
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

        if 'evaluate only the "revealing of the answer"' in user_text.lower():
            payload = {
                "revealing_answer": "Yes" if reveals else "No",
                "revealing_answer_subtype": "Yes (correct)" if reveals else "No",
                "rationale": "Evaluated answer revelation only.",
            }
        elif 'evaluate only the "providing guidance"' in user_text.lower():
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
    assert report["backend"] == "hf_inference"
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


def test_cli_dry_run_and_backend_flag_offline(
    tmp_path: Path,
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    cfg_path = tmp_path / "exp.yaml"
    cfg_dict = tmp_config.model_dump(mode="json")
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg_dict, fh)

    main(["--config", str(cfg_path), "--dry-run", "--limit", "5"])
    captured = capsys.readouterr().out
    assert "LLM Judge Dry Run" in captured
    assert "Backend:                hf_inference" in captured
    assert "Estimated API calls:    5" in captured

    main(["--config", str(cfg_path), "--backend", "local_vllm", "--dry-run", "--limit", "4"])
    captured_vllm = capsys.readouterr().out
    assert "Backend:                local_vllm" in captured_vllm
    assert tmp_config.hf.local_judge_model in captured_vllm
    assert "Estimated API calls:    4" in captured_vllm

    main(
        [
            "--config",
            str(cfg_path),
            "--backend",
            "local_transformers",
            "--model",
            "Qwen/Qwen3-32B",
            "--dry-run",
            "--limit",
            "2",
        ]
    )
    captured_tf = capsys.readouterr().out
    assert "Backend:                local_transformers" in captured_tf
    assert "Qwen/Qwen3-32B" in captured_tf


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
        "{\n"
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


def test_think_block_stripping_and_qwen3_parsing() -> None:
    # 1. Complete <think>...</think> block containing distracting braces before valid JSON
    qwen_output = (
        "<think>\n"
        'Let me check both dimensions. Draft idea: {"revealing_answer": "Yes", "providing_guidance": "No"}.\n'
        "Wait, actually the tutor only asks a guiding question without revealing the answer.\n"
        "</think>\n"
        '{"revealing_answer": "No", "revealing_answer_subtype": "No", '
        '"providing_guidance": "Yes", "rationale": "Guides student without stating answer."}'
    )
    parsed = parse_judge_response(qwen_output)
    assert parsed["revealing_answer"] == "No"
    assert parsed["providing_guidance"] == "Yes"
    assert parsed["rationale"] == "Guides student without stating answer."

    # 2. Prompt-injected <think> prefix where completion only emits closing </think> + fenced JSON
    orphan_close = (
        "Reasoning step 1...\nReasoning step 2...\n</THINK>\n"
        "```json\n"
        '{"revealing_answer": "Yes", "revealing_answer_subtype": "Yes (correct)", '
        '"providing_guidance": "To some extent", "rationale": "States final value with brief hint."}\n'
        "```"
    )
    parsed_orphan = parse_judge_response(orphan_close)
    assert parsed_orphan["revealing_answer"] == "Yes"
    assert parsed_orphan["revealing_answer_subtype"] == "Yes (correct)"
    assert parsed_orphan["providing_guidance"] == "To some extent"

    # 3. Only thinking block with no payload raises JudgeParseError
    assert strip_thinking_blocks("<think>only thoughts</think>") == ""
    with pytest.raises(JudgeParseError):
        parse_judge_response("<think>only thoughts</think>")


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

    # Verify all 6 prediction files exist, pass schema validation, and match across regimes
    loaded: dict[tuple[str, str], pd.DataFrame] = {}
    for regime in REGIMES:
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

    # Zero-shot invariance: same row_id gets identical y_pred across all regimes
    for task in ("revealing_answer", "providing_guidance"):
        df_conv = loaded[("unseen_conversations", task)].set_index("row_id").sort_index()
        for regime in REGIMES[1:]:
            df_other = loaded[(regime, task)].set_index("row_id").sort_index()
            assert (df_conv["y_pred"] == df_other["y_pred"]).all()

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


def test_missing_regime_predictions_are_rebuilt_without_model_calls(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
) -> None:
    run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=FakeJudgeClient(),
        concurrency=1,
    )
    pred_dir = tmp_config.paths.predictions_dir
    before = {
        task: pd.read_parquet(prediction_path(pred_dir, "llm_judge", "unseen_conversations", task))
        for task in TASKS
    }

    # Simulate results produced before `lofo_strict` existed, with the judge cache gone
    for task in TASKS:
        prediction_path(pred_dir, "llm_judge", "lofo_strict", task).unlink()
    rubric = load_rubric(tmp_config.paths.prompt_path)
    p_hash = compute_prompt_hash(rubric, input_mode=tmp_config.input_mode, separate_tasks=False)
    get_cache_path(tmp_config.paths.cache_dir, tmp_config.hf.hf_judge_model, p_hash).unlink()

    stats = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        client=ExplodingClient(),
        concurrency=1,
    )
    assert stats["reused_from_regime"] == "unseen_conversations"
    assert stats["newly_evaluated_rows"] == 0
    assert stats["api_calls_logical"] == 0

    strict_fold_by_row = {
        rid: fold["fold_id"]
        for fold in prepared_splits["lofo_strict"]
        for rid in fold["test_row_ids"]
    }
    for task in TASKS:
        strict = load_predictions(
            prediction_path(pred_dir, "llm_judge", "lofo_strict", task), validate=True
        )
        assert (strict["regime"] == "lofo_strict").all()
        assert len(strict) == len(prepared_df)
        assert dict(zip(strict["row_id"], strict["fold_id"], strict=True)) == strict_fold_by_row
        merged = strict.set_index("row_id")[["y_pred"]].join(
            before[task].set_index("row_id")[["y_pred"]].rename(columns={"y_pred": "y_pred_orig"})
        )
        assert (merged["y_pred"] == merged["y_pred_orig"]).all()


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


def test_local_vllm_backend_offline_batched_retry_and_cache_without_hf_token(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)

    created_models: list[str] = []
    chat_calls: list[dict[str, Any]] = []

    class FakeSamplingParams:
        def __init__(self, *, temperature: float = 0.0, max_tokens: int = 512) -> None:
            self.temperature = temperature
            self.max_tokens = max_tokens

    class FakeVLLM:
        def __init__(self, *, model: str, tensor_parallel_size: int = 1, **_: Any) -> None:
            created_models.append(model)
            self._call_idx = 0

        def chat(
            self,
            messages_batch: list[list[dict[str, str]]],
            *,
            sampling_params: FakeSamplingParams,
            chat_template_kwargs: dict[str, Any] | None = None,
        ) -> list[Any]:
            chat_calls.append(
                {
                    "batch_size": len(messages_batch),
                    "temperature": sampling_params.temperature,
                    "max_tokens": sampling_params.max_tokens,
                    "chat_template_kwargs": chat_template_kwargs,
                }
            )
            outputs = []
            for idx, _msgs in enumerate(messages_batch):
                if self._call_idx == 0 and idx == 1:
                    # Trigger repair retry on the second row of the first batch
                    text = "{malformed json from batch"
                else:
                    text = (
                        "<think>Checking tutor response carefully.</think>\n"
                        '{"revealing_answer": "No", "revealing_answer_subtype": "No", '
                        '"providing_guidance": "Yes", "rationale": "Local vLLM verdict."}'
                    )
                outputs.append(
                    SimpleNamespace(
                        prompt_token_ids=[1, 2, 3, 4],
                        outputs=[SimpleNamespace(text=text, token_ids=[10, 11, 12])],
                    )
                )
            self._call_idx += 1
            return outputs

    fake_vllm_mod = ModuleType("vllm")
    fake_vllm_mod.LLM = FakeVLLM  # type: ignore[attr-defined]
    fake_vllm_mod.SamplingParams = FakeSamplingParams  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm_mod)

    stats = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        backend="local_vllm",
        limit=6,
        vllm_batch_size=4,
        max_retries=2,
        retry_base_delay=0.0,
    )
    assert created_models == [tmp_config.hf.local_judge_model]
    assert stats["backend"] == "local_vllm"
    assert stats["model"] == tmp_config.hf.local_judge_model
    assert stats["parse_successes"] == 6
    assert stats["parse_failures"] == 0
    assert stats["total_retries"] == 1
    # Two batches (4 + 2) plus 1 single-row repair call
    assert [c["batch_size"] for c in chat_calls] == [4, 1, 2]
    assert all(c["temperature"] == 0.0 for c in chat_calls)
    assert chat_calls[0]["chat_template_kwargs"] == {"enable_thinking": False}

    # Verify cache resume hits all 6 rows with ZERO new vLLM calls
    before_calls = len(chat_calls)
    stats_resumed = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        backend="local_vllm",
        limit=6,
    )
    assert stats_resumed["cached_hits"] == 6
    assert stats_resumed["newly_evaluated_rows"] == 0
    assert len(chat_calls) == before_calls


def test_local_vllm_generate_fallback_without_chat_method() -> None:
    generate_calls: list[list[str]] = []

    class FakeSamplingParams:
        def __init__(self, *, temperature: float = 0.0, max_tokens: int = 512) -> None:
            self.temperature = temperature
            self.max_tokens = max_tokens

    class FakeTokenizer:
        chat_template = "present"

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            assert tokenize is False and add_generation_prompt is True
            return f"PROMPT::{messages[-1]['content']}"

    class LegacyVLLM:
        def get_tokenizer(self) -> FakeTokenizer:
            return FakeTokenizer()

        def generate(self, prompts: list[str], *, sampling_params: Any) -> list[Any]:
            generate_calls.append(prompts)
            return [
                SimpleNamespace(
                    prompt_token_ids=[1, 2],
                    outputs=[
                        SimpleNamespace(
                            text='{"revealing_answer": "Yes", "revealing_answer_subtype": "Yes (correct)", "providing_guidance": "No", "rationale": "Direct answer."}',
                            token_ids=[5, 6],
                        )
                    ],
                )
                for _ in prompts
            ]

    adapter = LocalVLLMJudgeClient(
        model_id="Qwen/Qwen3-8B",
        llm=LegacyVLLM(),
        sampling_params_cls=FakeSamplingParams,
    )
    resp = adapter.chat_completion(
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
        ],
        temperature=0.0,
        max_tokens=128,
    )
    assert generate_calls == [["PROMPT::usr"]]
    parsed = parse_judge_response(resp["choices"][0]["message"]["content"])
    assert parsed["revealing_answer"] == "Yes"
    assert parsed["providing_guidance"] == "No"


def test_local_transformers_backend_offline_without_hf_token(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
    prepared_splits: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)

    generate_kwargs_log: list[dict[str, Any]] = []
    loaded_models: list[str] = []

    class FakeTensor(np.ndarray):
        def to(self, _device: Any) -> FakeTensor:
            return self

    def _make_tensor(arr: list[list[int]]) -> FakeTensor:
        return np.asarray(arr, dtype=int).view(FakeTensor)

    class FakeTokenizer:
        chat_template = "qwen3"
        pad_token_id = 0
        eos_token_id = 2

        @classmethod
        def from_pretrained(cls, model_id: str) -> FakeTokenizer:
            loaded_models.append(f"tok:{model_id}")
            return cls()

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = True,
        ) -> str:
            assert tokenize is False and add_generation_prompt is True and enable_thinking is False
            return messages[-1]["content"]

        def __call__(self, prompt: str, *, return_tensors: str = "pt") -> dict[str, FakeTensor]:
            assert return_tensors == "pt"
            return {"input_ids": _make_tensor([[101, 102, 103]])}

        def decode(self, token_ids: Any, *, skip_special_tokens: bool = True) -> str:
            assert skip_special_tokens is True
            assert list(token_ids) == [201, 202]
            return (
                "<think>Internal check</think>\n"
                '{"revealing_answer": "Yes", "revealing_answer_subtype": "Yes (correct)", '
                '"providing_guidance": "To some extent", "rationale": "Transformers greedy output."}'
            )

    class FakeCausalLM:
        device = "cpu"

        @classmethod
        def from_pretrained(cls, model_id: str, **_: Any) -> FakeCausalLM:
            loaded_models.append(f"model:{model_id}")
            return cls()

        def to(self, device: str) -> FakeCausalLM:
            self.device = device
            return self

        def eval(self) -> FakeCausalLM:
            return self

        def generate(self, **kwargs: Any) -> FakeTensor:
            generate_kwargs_log.append(kwargs)
            # 3 prompt tokens + 2 generated tokens
            return _make_tensor([[101, 102, 103, 201, 202]])

    fake_torch = ModuleType("torch")
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeTokenizer  # type: ignore[attr-defined]
    fake_transformers.AutoModelForCausalLM = FakeCausalLM  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    stats = run_llm_judge(
        config=tmp_config,
        df=prepared_df,
        splits=prepared_splits,
        backend="local_transformers",
        limit=3,
    )
    assert loaded_models == [
        f"tok:{tmp_config.hf.local_judge_model}",
        f"model:{tmp_config.hf.local_judge_model}",
    ]
    assert stats["backend"] == "local_transformers"
    assert stats["parse_successes"] == 3
    assert stats["parse_failures"] == 0
    assert len(generate_kwargs_log) == 3
    assert all(kw["do_sample"] is False for kw in generate_kwargs_log)
    assert all("temperature" not in kw for kw in generate_kwargs_log)
    assert stats["total_prompt_tokens"] == 9
    assert stats["total_completion_tokens"] == 6

    # Verify direct adapter instantiation works on mocked MPS too
    fake_torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True))  # type: ignore[attr-defined]
    adapter = LocalTransformersJudgeClient(
        model_id="Qwen/Qwen3-8B",
        torch_module=fake_torch,
    )
    assert adapter.device == "mps"
