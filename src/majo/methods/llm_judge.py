"""Method 3: Fixed-rubric LLM-as-a-Judge via HF Inference API or Local GPU Backends.

Evaluates AI tutor responses on MRBench across two independent pedagogical
dimensions (`revealing_answer` and `providing_guidance`) using a versioned
YAML rubric, robust JSON extraction/validation (including `<think>...</think>`
stripping and repair retries), a resumable JSONL disk cache, and zero-shot
projection onto every evaluation regime (`unseen_conversations`,
`lofo_with_conversation_overlap`, and `lofo_strict`). The judge has no training, so its
predictions are identical across regimes; only `fold_id` differs.

Supported backends:
- `hf_inference`: Hugging Face Inference Providers via `huggingface_hub.InferenceClient`.
- `local_vllm`: Local GPU inference via `vllm` (no `HF_TOKEN` needed for public models).
- `local_transformers`: Local CUDA/MPS/CPU inference via `transformers` + `torch`
  (no `HF_TOKEN` needed for public models).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import os
import re
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

from majo.config import ExperimentConfig, load_config
from majo.data.splits import load_splits
from majo.methods.base import (
    PREDICTION_COLUMNS,
    TASK_LABELS,
    prediction_path,
    save_predictions,
    validate_predictions,
)

logger = logging.getLogger(__name__)

METHOD_NAME = "llm_judge"
DEFAULT_RUBRIC_PATH = Path("prompts/mrbench_rubric.yaml")
VALID_INPUT_MODES = ("with_context", "response_only")
VALID_BACKENDS = ("hf_inference", "local_vllm", "local_transformers")
CANONICAL_REVEALING_SUBTYPES = ("No", "Yes (correct)", "Yes (incorrect)")
TRANSIENT_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
DEFAULT_VLLM_BATCH_SIZE = 32
# Rubric prompt + conversation + 512 output tokens fit well within this. Capping it (instead of the
# model's 40k default) leaves enough GPU memory for the KV cache on 24 GB cards like the L4.
DEFAULT_VLLM_MAX_MODEL_LEN = 16384


class JudgeParseError(ValueError):
    """Raised when an LLM judge response cannot be parsed or validated."""


def load_rubric(rubric_path: Path | str = DEFAULT_RUBRIC_PATH) -> dict[str, Any]:
    """Load and validate the versioned MRBench fixed-rubric YAML specification."""
    path = Path(rubric_path)
    if not path.exists():
        raise FileNotFoundError(f"Rubric YAML not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        rubric = yaml.safe_load(fh)

    if not isinstance(rubric, dict):
        raise ValueError(f"Rubric YAML must parse to a mapping: {path}")

    required_top_keys = [
        "version",
        "system_prompt",
        "user_template_combined_with_context",
        "user_template_combined_response_only",
        "task_templates",
    ]
    missing = [key for key in required_top_keys if key not in rubric or not rubric[key]]
    if missing:
        raise ValueError(f"Rubric YAML missing required keys {missing}: {path}")

    task_templates = rubric["task_templates"]
    for task in ("revealing_answer", "providing_guidance"):
        if task not in task_templates:
            raise ValueError(f"Rubric task_templates missing task '{task}': {path}")
        for mode in VALID_INPUT_MODES:
            if mode not in task_templates[task] or not task_templates[task][mode]:
                raise ValueError(
                    f"Rubric task_templates['{task}'] missing mode '{mode}': {path}"
                )

    return rubric


def compute_prompt_hash(
    rubric: Mapping[str, Any],
    *,
    input_mode: str = "with_context",
    separate_tasks: bool = False,
) -> str:
    """Compute a stable 12-char SHA-256 hash of the active prompt specification."""
    if input_mode not in VALID_INPUT_MODES:
        raise ValueError(
            f"Unsupported input_mode '{input_mode}'. Expected one of {VALID_INPUT_MODES}."
        )

    if separate_tasks:
        active_templates: Any = {
            "revealing_answer": rubric["task_templates"]["revealing_answer"][input_mode],
            "providing_guidance": rubric["task_templates"]["providing_guidance"][input_mode],
        }
    else:
        template_key = f"user_template_combined_{input_mode}"
        active_templates = rubric[template_key]

    payload = {
        "version": str(rubric["version"]),
        "input_mode": input_mode,
        "separate_tasks": bool(separate_tasks),
        "system_prompt": rubric["system_prompt"],
        "active_templates": active_templates,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _clean_text(value: Any, *, default: str = "Not provided") -> str:
    """Safely convert dataset field values (including NaN/None) to clean strings."""
    if value is None:
        return default
    if isinstance(value, float) and np.isnan(value):
        return default
    text = str(value).strip()
    return text if text else default


def render_messages(
    rubric: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    input_mode: str = "with_context",
    task: str | None = None,
) -> list[dict[str, str]]:
    """Render system and user chat messages for a single MRBench row."""
    if input_mode not in VALID_INPUT_MODES:
        raise ValueError(
            f"Unsupported input_mode '{input_mode}'. Expected one of {VALID_INPUT_MODES}."
        )

    if task is None:
        user_template = rubric[f"user_template_combined_{input_mode}"]
    else:
        if task not in ("revealing_answer", "providing_guidance"):
            raise ValueError(f"Unsupported task '{task}'.")
        user_template = rubric["task_templates"][task][input_mode]

    context = {
        "conversation_history": _clean_text(row.get("conversation_history")),
        "ground_truth_solution": _clean_text(row.get("ground_truth_solution")),
        "tutor_response": _clean_text(row.get("tutor_response"), default=""),
    }
    user_prompt = user_template.format(**context)
    return [
        {"role": "system", "content": str(rubric["system_prompt"]).strip()},
        {"role": "user", "content": user_prompt.strip()},
    ]


def strip_thinking_blocks(raw_text: str) -> str:
    """Strip `<think>...</think>` reasoning blocks (e.g. from Qwen3 thinking models).

    Also handles chat templates that inject an opening `<think>` into the prompt,
    where the completion begins inside thinking and only emits a closing `</think>`
    tag before the JSON payload.
    """
    if not isinstance(raw_text, str):
        return ""
    cleaned = re.sub(
        r"<think>.*?</think>",
        "",
        raw_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1]
    return cleaned.strip()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from raw LLM output, stripping thinking blocks and fences."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise JudgeParseError("Empty response text from LLM judge.")

    text = strip_thinking_blocks(raw_text)
    if not text:
        raise JudgeParseError("Response contained no content outside <think> blocks.")

    # 1. Strip markdown code fences if present.
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = [text]
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # 2. Fallback: find the first balanced {...} JSON object in the text.
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        start_idx = match.start()
        try:
            parsed, _ = decoder.raw_decode(text[start_idx:])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    raise JudgeParseError(f"Could not extract a valid JSON object from response: {text[:240]!r}")


def _normalize_revealing_answer(value: Any) -> str:
    if not isinstance(value, str):
        raise JudgeParseError(f"Invalid revealing_answer value (expected string): {value!r}")
    norm = re.sub(r"\s+", " ", value.strip()).lower()
    if norm == "no":
        return "No"
    if norm == "yes" or norm.startswith("yes ") or norm.startswith("yes("):
        return "Yes"
    raise JudgeParseError(f"Unrecognized revealing_answer label: {value!r}")


def _normalize_revealing_subtype(value: Any, canonical_ra: str) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return "No" if canonical_ra == "No" else "Yes (correct)"
    if not isinstance(value, str):
        raise JudgeParseError(
            f"Invalid revealing_answer_subtype value (expected string): {value!r}"
        )

    norm = re.sub(r"\s+", " ", value.strip()).lower()
    if norm == "no":
        subtype = "No"
    elif "incorrect" in norm and norm.startswith("yes"):
        subtype = "Yes (incorrect)"
    elif "correct" in norm and norm.startswith("yes"):
        subtype = "Yes (correct)"
    elif norm == "yes":
        subtype = "Yes (correct)"
    else:
        raise JudgeParseError(f"Unrecognized revealing_answer_subtype label: {value!r}")

    if canonical_ra == "No" and subtype != "No":
        raise JudgeParseError(
            f"Inconsistent revealing_answer='{canonical_ra}' with subtype='{subtype}'."
        )
    if canonical_ra == "Yes" and subtype == "No":
        raise JudgeParseError(
            f"Inconsistent revealing_answer='{canonical_ra}' with subtype='{subtype}'."
        )
    return subtype


def _normalize_providing_guidance(value: Any) -> str:
    if not isinstance(value, str):
        raise JudgeParseError(f"Invalid providing_guidance value (expected string): {value!r}")
    norm = re.sub(r"[\s_-]+", " ", value.strip()).lower()
    if norm == "no":
        return "No"
    if norm == "to some extent":
        return "To some extent"
    if norm == "yes":
        return "Yes"
    raise JudgeParseError(f"Unrecognized providing_guidance label: {value!r}")


def parse_judge_response(raw_text: str, *, task: str | None = None) -> dict[str, Any]:
    """Parse and validate canonical judge predictions from raw model output."""
    payload = extract_json_object(raw_text)
    result: dict[str, Any] = {}

    if task in (None, "revealing_answer"):
        if "revealing_answer" not in payload:
            raise JudgeParseError("Missing required key 'revealing_answer' in judge JSON.")
        ra = _normalize_revealing_answer(payload["revealing_answer"])
        subtype = _normalize_revealing_subtype(payload.get("revealing_answer_subtype"), ra)
        result["revealing_answer"] = ra
        result["revealing_answer_subtype"] = subtype

    if task in (None, "providing_guidance"):
        if "providing_guidance" not in payload:
            raise JudgeParseError("Missing required key 'providing_guidance' in judge JSON.")
        result["providing_guidance"] = _normalize_providing_guidance(payload["providing_guidance"])

    rationale = payload.get("rationale", "")
    result["rationale"] = "" if rationale is None else str(rationale).strip()
    return result


def make_model_slug(model_id: str) -> str:
    """Convert a Hugging Face model ID into a filesystem-safe slug."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_")


def get_cache_path(cache_dir: Path | str, model_id: str, prompt_hash: str) -> Path:
    """Return the JSONL cache path for a `(model, prompt_hash)` pair."""
    return Path(cache_dir) / "llm_judge" / f"{make_model_slug(model_id)}_{prompt_hash}.jsonl"


def load_cache(
    cache_path: Path,
    *,
    model_id: str,
    prompt_hash: str,
) -> dict[str, dict[str, Any]]:
    """Load successful cached judge records keyed by `row_id` for `(model_id, prompt_hash)`."""
    cached: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cached

    with cache_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                logger.warning("Skipping corrupt cache line %d in %s", line_no, cache_path)
                continue

            if (
                record.get("model") == model_id
                and record.get("prompt_hash") == prompt_hash
                and record.get("parse_status") == "ok"
                and record.get("row_id")
            ):
                cached[str(record["row_id"])] = record
    return cached


def _append_cache_record(cache_path: Path, record: Mapping[str, Any], lock: threading.Lock) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(dict(record), ensure_ascii=False)
    with lock, cache_path.open("a", encoding="utf-8") as fh:
        fh.write(serialized + "\n")
        fh.flush()


def _format_messages_with_tokenizer(
    tokenizer: Any | None,
    messages: Sequence[Mapping[str, str]],
) -> str:
    """Format chat messages with a tokenizer's chat template (disabling Qwen3 thinking if supported)."""
    msg_list = [dict(m) for m in messages]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        has_template = getattr(tokenizer, "chat_template", "present") is not None
        if has_template:
            try:
                return str(
                    tokenizer.apply_chat_template(
                        msg_list,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            except TypeError:
                return str(
                    tokenizer.apply_chat_template(
                        msg_list,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
    return "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in msg_list) + "\n\nASSISTANT:\n"


class LocalVLLMJudgeClient:
    """Local GPU judge adapter backed by `vllm` (no `HF_TOKEN` needed for public models)."""

    def __init__(
        self,
        model_id: str,
        *,
        llm: Any | None = None,
        sampling_params_cls: Any | None = None,
        tensor_parallel_size: int = 1,
        max_model_len: int | None = DEFAULT_VLLM_MAX_MODEL_LEN,
    ) -> None:
        self.model_id = model_id
        self._supports_chat_template_kwargs = True

        if llm is None or sampling_params_cls is None:
            try:
                from vllm import LLM, SamplingParams
            except ImportError as exc:
                raise ImportError(
                    "The 'local_vllm' backend requires `vllm`. "
                    'Install GPU dependencies with `pip install -e ".[gpu]"`.'
                ) from exc

            if sampling_params_cls is None:
                sampling_params_cls = SamplingParams
            if llm is None:
                llm_kwargs: dict[str, Any] = {
                    "model": model_id,
                    "tensor_parallel_size": tensor_parallel_size,
                    "enforce_eager": True,
                }
                if max_model_len is not None:
                    llm_kwargs["max_model_len"] = max_model_len
                llm = LLM(**llm_kwargs)

        self.llm = llm
        self._sampling_params_cls = sampling_params_cls

    @staticmethod
    def _vllm_output_to_dict(output: Any) -> dict[str, Any]:
        generations = getattr(output, "outputs", None) or []
        first = generations[0] if generations else None
        content = getattr(first, "text", "") if first is not None else ""
        prompt_token_ids = getattr(output, "prompt_token_ids", None)
        comp_token_ids = getattr(first, "token_ids", None) if first is not None else None
        usage: dict[str, int | None] = {
            "prompt_tokens": len(prompt_token_ids) if prompt_token_ids is not None else None,
            "completion_tokens": len(comp_token_ids) if comp_token_ids is not None else None,
        }
        return {
            "choices": [{"message": {"content": str(content)}}],
            "usage": usage,
        }

    def chat_completion_batch(
        self,
        messages_batch: Sequence[list[dict[str, str]]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        **_: Any,
    ) -> list[dict[str, Any]]:
        """Run batched chat completions locally on the GPU via vLLM."""
        del model
        if not messages_batch:
            return []

        sampling_params = self._sampling_params_cls(
            temperature=float(temperature),
            max_tokens=int(max_tokens),
        )

        if hasattr(self.llm, "chat"):
            batch_list = [list(msgs) for msgs in messages_batch]
            outputs = None
            if self._supports_chat_template_kwargs:
                try:
                    outputs = self.llm.chat(
                        batch_list,
                        sampling_params=sampling_params,
                        chat_template_kwargs={"enable_thinking": False},
                    )
                except TypeError:
                    self._supports_chat_template_kwargs = False
            if outputs is None:
                outputs = self.llm.chat(batch_list, sampling_params=sampling_params)
        else:
            tokenizer = (
                self.llm.get_tokenizer() if hasattr(self.llm, "get_tokenizer") else None
            )
            prompts = [
                _format_messages_with_tokenizer(tokenizer, msgs) for msgs in messages_batch
            ]
            outputs = self.llm.generate(prompts, sampling_params=sampling_params)

        return [self._vllm_output_to_dict(out) for out in outputs]

    def chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run a single chat completion locally on the GPU via vLLM."""
        results = self.chat_completion_batch(
            [messages],
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        return results[0]


class LocalTransformersJudgeClient:
    """Local CUDA/MPS/CPU judge adapter backed by `transformers` + `torch` (no `HF_TOKEN` needed)."""

    def __init__(
        self,
        model_id: str,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        torch_module: Any | None = None,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id

        if torch_module is None:
            try:
                import torch as torch_mod
            except ImportError as exc:
                raise ImportError(
                    "The 'local_transformers' backend requires `torch` and `transformers`. "
                    'Install GPU dependencies with `pip install -e ".[gpu]"`.'
                ) from exc
            torch_module = torch_mod
        self._torch = torch_module

        if device is None:
            if self._torch.cuda.is_available():
                device = "cuda"
            elif (
                hasattr(self._torch.backends, "mps")
                and self._torch.backends.mps.is_available()
            ):
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        if tokenizer is None or model is None:
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "The 'local_transformers' backend requires `transformers`. "
                    'Install GPU dependencies with `pip install -e ".[gpu]"`.'
                ) from exc

            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(model_id)
            if model is None:
                if self.device == "cuda":
                    is_bf16 = (
                        hasattr(self._torch.cuda, "is_bf16_supported")
                        and self._torch.cuda.is_bf16_supported()
                    )
                    dtype = self._torch.bfloat16 if is_bf16 else self._torch.float16
                    model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        torch_dtype=dtype,
                        device_map="auto",
                    )
                elif self.device == "mps":
                    model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        torch_dtype=self._torch.float16,
                    )
                    model.to(self.device)
                else:
                    model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        torch_dtype=self._torch.float32,
                    )
                    model.to(self.device)
                model.eval()

        self.tokenizer = tokenizer
        self.model = model

    def chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        **_: Any,
    ) -> dict[str, Any]:
        """Run deterministic greedy generation (`do_sample=False`) via transformers."""
        del model
        prompt = _format_messages_with_tokenizer(self.tokenizer, messages)
        encoded = self.tokenizer(prompt, return_tensors="pt")
        target_device = getattr(self.model, "device", self.device)
        if hasattr(encoded, "to"):
            encoded = encoded.to(target_device)
        else:
            encoded = {
                k: v.to(target_device) if hasattr(v, "to") else v for k, v in encoded.items()
            }

        input_ids = encoded["input_ids"]
        prompt_len = int(input_ids.shape[-1])
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(self.tokenizer, "eos_token_id", None)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_tokens),
            "do_sample": False,
        }
        if temperature and float(temperature) > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
        if pad_token_id is not None:
            gen_kwargs["pad_token_id"] = pad_token_id

        with self._torch.inference_mode():
            generated = self.model.generate(**encoded, **gen_kwargs)

        new_tokens = generated[0][prompt_len:]
        content = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        completion_len = int(len(new_tokens))
        return {
            "choices": [{"message": {"content": str(content)}}],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": completion_len,
            },
        }


def _create_hf_client(
    *,
    model_id: str,
    provider: str | None = "auto",
    timeout_seconds: float | None = 120.0,
) -> Any:
    """Create a Hugging Face InferenceClient using HF_TOKEN from environment/.env."""
    load_dotenv()
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN environment variable is required for Hugging Face Inference API calls. "
            "Set HF_TOKEN in your environment or .env file, use --backend local_vllm / "
            "local_transformers for public models, or use --dry-run."
        )

    from huggingface_hub import InferenceClient

    sig = inspect.signature(InferenceClient.__init__)
    kwargs: dict[str, Any] = {"model": model_id, "token": token}
    if provider and provider != "none" and "provider" in sig.parameters:
        kwargs["provider"] = provider
    if timeout_seconds is not None and "timeout" in sig.parameters:
        kwargs["timeout"] = timeout_seconds

    return InferenceClient(**kwargs)


def _create_client_for_backend(
    *,
    backend: str,
    model_id: str,
    provider: str | None = "auto",
    timeout_seconds: float | None = 120.0,
) -> Any:
    """Instantiate the appropriate judge client for `backend`."""
    if backend == "hf_inference":
        return _create_hf_client(
            model_id=model_id,
            provider=provider,
            timeout_seconds=timeout_seconds,
        )
    if backend == "local_vllm":
        return LocalVLLMJudgeClient(model_id=model_id)
    if backend == "local_transformers":
        return LocalTransformersJudgeClient(model_id=model_id)
    raise ValueError(
        f"Unsupported judge backend '{backend}'. Expected one of {VALID_BACKENDS}."
    )


def _extract_completion_content_and_usage(
    response: Any,
) -> tuple[str, int | None, int | None]:
    """Extract assistant content and token counts from HF ChatCompletionOutput or dict."""
    if isinstance(response, str):
        return response, None, None

    if isinstance(response, Mapping):
        choices = response.get("choices") or []
        if not choices:
            raise JudgeParseError("LLM response contained no choices.")
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        usage = response.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        return str(content), prompt_tokens, completion_tokens

    choices = getattr(response, "choices", None) or []
    if not choices:
        raise JudgeParseError("LLM response contained no choices.")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", "") if message is not None else ""
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage is not None else None
    return str(content), prompt_tokens, completion_tokens


def _is_response_format_error(exc: Exception) -> bool:
    if isinstance(exc, TypeError) and "response_format" in str(exc):
        return True
    msg = str(exc).lower()
    return "response_format" in msg or "json_object" in msg


def _is_transient_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code in TRANSIENT_STATUS_CODES:
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    transient_markers = (
        "429",
        "rate limit",
        "too many requests",
        "500",
        "502",
        "503",
        "504",
        "temporarily unavailable",
        "service unavailable",
        "bad gateway",
        "gateway timeout",
        "timed out",
        "timeout",
        "connection reset",
    )
    return any(marker in msg for marker in transient_markers)


class _ResponseFormatState:
    """Thread-safe flag tracking whether the active client/provider supports response_format."""

    def __init__(self, supported: bool = True) -> None:
        self._lock = threading.Lock()
        self._supported = supported

    @property
    def supported(self) -> bool:
        with self._lock:
            return self._supported

    def disable(self) -> None:
        with self._lock:
            self._supported = False


def _call_chat_completion(
    client: Any,
    messages: list[dict[str, str]],
    *,
    model_id: str,
    temperature: float,
    max_tokens: int,
    rf_state: _ResponseFormatState,
) -> Any:
    """Invoke `client.chat_completion` with JSON response_format and graceful fallback."""
    base_kwargs: dict[str, Any] = {
        "messages": messages,
        "model": model_id,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if rf_state.supported:
        try:
            return client.chat_completion(
                **base_kwargs,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            if _is_response_format_error(exc):
                logger.info(
                    "Provider/client rejected response_format=json_object (%s); "
                    "falling back to prompt-enforced JSON.",
                    exc,
                )
                rf_state.disable()
            else:
                raise
    return client.chat_completion(**base_kwargs)


def _build_repair_messages(
    base_messages: list[dict[str, str]],
    bad_raw_text: str,
    error: Exception,
) -> list[dict[str, str]]:
    return list(base_messages) + [
        {"role": "assistant", "content": bad_raw_text or "<empty>"},
        {
            "role": "user",
            "content": (
                f"Your previous output failed JSON validation ({error}). "
                "Reply ONLY with a single valid JSON object matching the exact "
                "required keys and canonical label strings, with no extra text."
            ),
        },
    ]


def _judge_single_call(
    client: Any,
    messages: list[dict[str, str]],
    *,
    model_id: str,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    retry_base_delay: float,
    rf_state: _ResponseFormatState,
    task: str | None = None,
    initial_conversation: list[dict[str, str]] | None = None,
    initial_retries: int = 0,
    initial_prompt_tokens: int = 0,
    initial_completion_tokens: int = 0,
    initial_has_usage: bool = False,
) -> dict[str, Any]:
    """Execute one logical judge call with JSON repair retries and transient backoff."""
    conversation = list(initial_conversation) if initial_conversation is not None else list(messages)
    total_prompt_tokens = initial_prompt_tokens
    total_completion_tokens = initial_completion_tokens
    has_usage = initial_has_usage
    raw_text = ""
    retries_used = initial_retries
    last_error: Exception | None = None
    start_time = time.perf_counter()

    remaining_attempts = max(0, max_retries - initial_retries) + 1
    for attempt in range(remaining_attempts):
        try:
            response = _call_chat_completion(
                client,
                conversation,
                model_id=model_id,
                temperature=temperature,
                max_tokens=max_tokens,
                rf_state=rf_state,
            )
            raw_text, p_tok, c_tok = _extract_completion_content_and_usage(response)
            if p_tok is not None or c_tok is not None:
                has_usage = True
                total_prompt_tokens += int(p_tok or 0)
                total_completion_tokens += int(c_tok or 0)

            parsed = parse_judge_response(raw_text, task=task)
            latency_s = time.perf_counter() - start_time
            return {
                "parsed": parsed,
                "raw_response": raw_text,
                "parse_status": "ok",
                "retries": retries_used,
                "latency_s": round(latency_s, 4),
                "prompt_tokens": total_prompt_tokens if has_usage else None,
                "completion_tokens": total_completion_tokens if has_usage else None,
                "error": None,
            }
        except JudgeParseError as exc:
            last_error = exc
            if attempt >= remaining_attempts - 1:
                break
            retries_used += 1
            logger.debug(
                "Parse error on attempt %d/%d (%s); retrying with repair prompt.",
                attempt + 1,
                remaining_attempts,
                exc,
            )
            conversation = _build_repair_messages(messages, raw_text, exc)
        except Exception as exc:
            last_error = exc
            if not _is_transient_error(exc) or attempt >= remaining_attempts - 1:
                raise
            retries_used += 1
            delay = retry_base_delay * (2**attempt)
            logger.warning(
                "Transient inference error on attempt %d/%d (%s); sleeping %.2fs.",
                attempt + 1,
                remaining_attempts,
                exc,
                delay,
            )
            if delay > 0:
                time.sleep(delay)

    latency_s = time.perf_counter() - start_time
    return {
        "parsed": None,
        "raw_response": raw_text,
        "parse_status": "failed",
        "retries": retries_used,
        "latency_s": round(latency_s, 4),
        "prompt_tokens": total_prompt_tokens if has_usage else None,
        "completion_tokens": total_completion_tokens if has_usage else None,
        "error": str(last_error) if last_error else "Unknown parse failure",
    }


def _make_combined_record(
    *,
    row_id: str,
    model_id: str,
    backend: str,
    prompt_hash: str,
    input_mode: str,
    outcome: Mapping[str, Any],
    timestamp: str,
) -> dict[str, Any]:
    parsed = outcome["parsed"] or {}
    return {
        "row_id": row_id,
        "model": model_id,
        "backend": backend,
        "prompt_hash": prompt_hash,
        "input_mode": input_mode,
        "separate_tasks": False,
        "revealing_answer": parsed.get("revealing_answer"),
        "revealing_answer_subtype": parsed.get("revealing_answer_subtype"),
        "providing_guidance": parsed.get("providing_guidance"),
        "rationale": parsed.get("rationale", ""),
        "raw_response": outcome["raw_response"],
        "parse_status": outcome["parse_status"],
        "retries": outcome["retries"],
        "latency_s": outcome["latency_s"],
        "prompt_tokens": outcome["prompt_tokens"],
        "completion_tokens": outcome["completion_tokens"],
        "error": outcome["error"],
        "timestamp_utc": timestamp,
    }


def _evaluate_row(
    row: Mapping[str, Any],
    *,
    rubric: Mapping[str, Any],
    client: Any,
    model_id: str,
    backend: str,
    prompt_hash: str,
    input_mode: str,
    separate_tasks: bool,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    retry_base_delay: float,
    rf_state: _ResponseFormatState,
) -> dict[str, Any]:
    """Evaluate a single MRBench row in combined or separate-task mode."""
    row_id = str(row["row_id"])
    timestamp = datetime.now(timezone.utc).isoformat()

    if not separate_tasks:
        messages = render_messages(rubric, row, input_mode=input_mode, task=None)
        outcome = _judge_single_call(
            client,
            messages,
            model_id=model_id,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            rf_state=rf_state,
            task=None,
        )
        return _make_combined_record(
            row_id=row_id,
            model_id=model_id,
            backend=backend,
            prompt_hash=prompt_hash,
            input_mode=input_mode,
            outcome=outcome,
            timestamp=timestamp,
        )

    # Separate-tasks mode: two independent calls (one per pedagogical dimension).
    ra_messages = render_messages(rubric, row, input_mode=input_mode, task="revealing_answer")
    pg_messages = render_messages(rubric, row, input_mode=input_mode, task="providing_guidance")
    ra_outcome = _judge_single_call(
        client,
        ra_messages,
        model_id=model_id,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=max_retries,
        retry_base_delay=retry_base_delay,
        rf_state=rf_state,
        task="revealing_answer",
    )
    pg_outcome = _judge_single_call(
        client,
        pg_messages,
        model_id=model_id,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=max_retries,
        retry_base_delay=retry_base_delay,
        rf_state=rf_state,
        task="providing_guidance",
    )
    ra_parsed = ra_outcome["parsed"] or {}
    pg_parsed = pg_outcome["parsed"] or {}
    both_ok = ra_outcome["parse_status"] == "ok" and pg_outcome["parse_status"] == "ok"
    p_toks = [t for t in (ra_outcome["prompt_tokens"], pg_outcome["prompt_tokens"]) if t is not None]
    c_toks = [
        t for t in (ra_outcome["completion_tokens"], pg_outcome["completion_tokens"]) if t is not None
    ]
    errors = [e for e in (ra_outcome["error"], pg_outcome["error"]) if e]

    return {
        "row_id": row_id,
        "model": model_id,
        "backend": backend,
        "prompt_hash": prompt_hash,
        "input_mode": input_mode,
        "separate_tasks": True,
        "revealing_answer": ra_parsed.get("revealing_answer"),
        "revealing_answer_subtype": ra_parsed.get("revealing_answer_subtype"),
        "providing_guidance": pg_parsed.get("providing_guidance"),
        "rationale": (
            f"RA: {ra_parsed.get('rationale', '')} | PG: {pg_parsed.get('rationale', '')}"
        ).strip(" |"),
        "rationale_revealing_answer": ra_parsed.get("rationale", ""),
        "rationale_providing_guidance": pg_parsed.get("rationale", ""),
        "raw_response": json.dumps(
            {
                "revealing_answer": ra_outcome["raw_response"],
                "providing_guidance": pg_outcome["raw_response"],
            },
            ensure_ascii=False,
        ),
        "parse_status": "ok" if both_ok else "failed",
        "retries": int(ra_outcome["retries"]) + int(pg_outcome["retries"]),
        "latency_s": round(float(ra_outcome["latency_s"]) + float(pg_outcome["latency_s"]), 4),
        "prompt_tokens": sum(p_toks) if p_toks else None,
        "completion_tokens": sum(c_toks) if c_toks else None,
        "error": "; ".join(errors) if errors else None,
        "timestamp_utc": timestamp,
    }


def _evaluate_rows_batched(
    rows: list[dict[str, Any]],
    *,
    rubric: Mapping[str, Any],
    client: Any,
    model_id: str,
    backend: str,
    prompt_hash: str,
    input_mode: str,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    retry_base_delay: float,
    rf_state: _ResponseFormatState,
    batch_size: int,
    cache_path: Path,
    cache_lock: threading.Lock,
) -> list[dict[str, Any]]:
    """Run batched initial inference (e.g. local_vllm) with per-row repair retries on parse errors."""
    records: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        batch_messages = [
            render_messages(rubric, row, input_mode=input_mode, task=None) for row in batch
        ]
        batch_start = time.perf_counter()
        batch_responses = client.chat_completion_batch(
            batch_messages,
            model=model_id,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        per_row_latency = (time.perf_counter() - batch_start) / max(1, len(batch))

        for row, messages, response in zip(batch, batch_messages, batch_responses, strict=True):
            row_id = str(row["row_id"])
            timestamp = datetime.now(timezone.utc).isoformat()
            raw_text, p_tok, c_tok = _extract_completion_content_and_usage(response)
            has_usage = p_tok is not None or c_tok is not None
            try:
                parsed = parse_judge_response(raw_text, task=None)
                outcome: dict[str, Any] = {
                    "parsed": parsed,
                    "raw_response": raw_text,
                    "parse_status": "ok",
                    "retries": 0,
                    "latency_s": round(per_row_latency, 4),
                    "prompt_tokens": int(p_tok) if p_tok is not None else None,
                    "completion_tokens": int(c_tok) if c_tok is not None else None,
                    "error": None,
                }
            except JudgeParseError as exc:
                if max_retries > 0:
                    repair_conv = _build_repair_messages(messages, raw_text, exc)
                    outcome = _judge_single_call(
                        client,
                        messages,
                        model_id=model_id,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        max_retries=max_retries,
                        retry_base_delay=retry_base_delay,
                        rf_state=rf_state,
                        task=None,
                        initial_conversation=repair_conv,
                        initial_retries=1,
                        initial_prompt_tokens=int(p_tok or 0),
                        initial_completion_tokens=int(c_tok or 0),
                        initial_has_usage=has_usage,
                    )
                    outcome["latency_s"] = round(per_row_latency + float(outcome["latency_s"]), 4)
                else:
                    outcome = {
                        "parsed": None,
                        "raw_response": raw_text,
                        "parse_status": "failed",
                        "retries": 0,
                        "latency_s": round(per_row_latency, 4),
                        "prompt_tokens": int(p_tok) if p_tok is not None else None,
                        "completion_tokens": int(c_tok) if c_tok is not None else None,
                        "error": str(exc),
                    }

            rec = _make_combined_record(
                row_id=row_id,
                model_id=model_id,
                backend=backend,
                prompt_hash=prompt_hash,
                input_mode=input_mode,
                outcome=outcome,
                timestamp=timestamp,
            )
            _append_cache_record(cache_path, rec, cache_lock)
            records.append(rec)

    return records


def _estimate_tokens(text: str) -> int:
    """Rough 4-chars-per-token heuristic for dry-run cost estimation."""
    return max(1, (len(text) + 3) // 4)


def _build_dry_run_report(
    df: pd.DataFrame,
    rubric: Mapping[str, Any],
    *,
    model_id: str,
    backend: str,
    provider: str,
    rubric_path: Path,
    prompt_hash: str,
    input_mode: str,
    separate_tasks: bool,
    cache_path: Path,
    cached_records: Mapping[str, Any],
) -> dict[str, Any]:
    """Render sample prompts and compute call/token estimates without API calls."""
    calls_per_row = 2 if separate_tasks else 1
    total_rows = len(df)
    cached_hits = sum(1 for rid in df["row_id"].astype(str) if rid in cached_records)
    uncached_rows = total_rows - cached_hits
    estimated_calls = uncached_rows * calls_per_row

    sample_rows = df.head(min(2, total_rows)).to_dict(orient="records")
    sample_prompts: list[dict[str, Any]] = []
    prompt_token_estimates: list[int] = []

    for row in df.to_dict(orient="records"):
        if separate_tasks:
            for task in ("revealing_answer", "providing_guidance"):
                msgs = render_messages(rubric, row, input_mode=input_mode, task=task)
                prompt_token_estimates.append(
                    sum(_estimate_tokens(m["content"]) for m in msgs)
                )
        else:
            msgs = render_messages(rubric, row, input_mode=input_mode, task=None)
            prompt_token_estimates.append(sum(_estimate_tokens(m["content"]) for m in msgs))

    for row in sample_rows:
        if separate_tasks:
            rendered = {
                task: render_messages(rubric, row, input_mode=input_mode, task=task)
                for task in ("revealing_answer", "providing_guidance")
            }
        else:
            rendered = {
                "combined": render_messages(rubric, row, input_mode=input_mode, task=None)
            }
        sample_prompts.append({"row_id": str(row["row_id"]), "messages": rendered})

    avg_prompt_tokens = (
        float(np.mean(prompt_token_estimates)) if prompt_token_estimates else 0.0
    )
    est_total_prompt_tokens = int(round(avg_prompt_tokens * estimated_calls))
    est_completion_tokens_per_call = 90 if not separate_tasks else 60
    est_total_completion_tokens = estimated_calls * est_completion_tokens_per_call

    return {
        "dry_run": True,
        "method": METHOD_NAME,
        "backend": backend,
        "model": model_id,
        "provider": provider,
        "rubric_path": str(rubric_path),
        "rubric_version": str(rubric["version"]),
        "prompt_hash": prompt_hash,
        "input_mode": input_mode,
        "separate_tasks": separate_tasks,
        "cache_path": str(cache_path),
        "total_rows": total_rows,
        "cached_hits": cached_hits,
        "uncached_rows": uncached_rows,
        "calls_per_row": calls_per_row,
        "estimated_api_calls": estimated_calls,
        "estimated_avg_prompt_tokens_per_call": round(avg_prompt_tokens, 1),
        "estimated_total_prompt_tokens": est_total_prompt_tokens,
        "estimated_total_completion_tokens": est_total_completion_tokens,
        "sample_prompts": sample_prompts,
    }


def _project_predictions_to_regime(
    df: pd.DataFrame,
    regime_folds: list[dict[str, Any]],
    records_by_row_id: Mapping[str, Mapping[str, Any]],
    *,
    regime: str,
    task: str,
    input_mode: str,
) -> pd.DataFrame:
    """Project zero-shot per-row judge predictions onto a regime's fold test splits."""
    row_lookup = df.set_index("row_id", drop=False)
    valid_labels = set(TASK_LABELS[task])
    output_rows: list[dict[str, Any]] = []

    for fold in regime_folds:
        fold_id = str(fold["fold_id"])
        held_out_family = fold.get("held_out_family")
        for row_id in fold["test_row_ids"]:
            rid = str(row_id)
            if rid not in records_by_row_id or rid not in row_lookup.index:
                continue
            data_row = row_lookup.loc[rid]
            rec = records_by_row_id[rid]

            raw_pred = rec.get(task)
            if raw_pred in valid_labels:
                y_pred = str(raw_pred)
                rationale = str(
                    rec.get(f"rationale_{task}") or rec.get("rationale") or ""
                ).strip()
            else:
                # Conservative fallback for failed parses; tracked in llm_judge_run_stats.json.
                y_pred = TASK_LABELS[task][0]
                err = rec.get("error") or "parse_failed"
                rationale = f"[PARSE_FAILED] {err}"

            output_rows.append(
                {
                    "method": METHOD_NAME,
                    "regime": regime,
                    "task": task,
                    "fold_id": fold_id,
                    "held_out_family": held_out_family,
                    "row_id": rid,
                    "conversation_id": str(data_row["conversation_id"]),
                    "tutor_id": str(data_row["tutor_id"]),
                    "tutor_family": str(data_row["tutor_family"]),
                    "y_true": str(data_row[task]),
                    "y_pred": y_pred,
                    "prob_No": np.nan,
                    "prob_To some extent": np.nan,
                    "prob_Yes": np.nan,
                    "confidence": np.nan,
                    "input_mode": input_mode,
                    "raw_rationale": rationale,
                }
            )

    return pd.DataFrame(output_rows, columns=PREDICTION_COLUMNS)


def _reuse_existing_predictions(
    config: ExperimentConfig,
    splits: Mapping[str, Any],
    eval_df: pd.DataFrame,
    *,
    model_id: str,
    prompt_hash: str,
    input_mode: str,
) -> dict[str, Any] | None:
    """Project already-saved judge predictions onto regimes whose parquet files are missing.

    Returns the updated run stats when every missing `(regime, task)` file could be rebuilt from
    an existing regime without any model call, otherwise None (caller falls back to the cache).
    """
    predictions_dir = Path(config.paths.predictions_dir)
    stats_path = predictions_dir / "llm_judge_run_stats.json"
    if not stats_path.exists():
        return None
    with stats_path.open("r", encoding="utf-8") as fh:
        stats = json.load(fh)
    if (
        stats.get("model") != model_id
        or stats.get("prompt_hash") != prompt_hash
        or stats.get("input_mode") != input_mode
    ):
        return None

    def _path(regime: str, task: str) -> Path:
        return prediction_path(predictions_dir, METHOD_NAME, regime, task)

    missing = [
        (regime, task)
        for regime in config.regimes
        for task in config.tasks
        if not _path(regime, task).exists()
    ]
    if not missing:
        return None

    expected_rows = set(eval_df["row_id"].astype(str))
    source_regime: str | None = None
    for regime in config.regimes:
        paths = [_path(regime, task) for task in config.tasks]
        if not all(p.exists() for p in paths):
            continue
        if all(set(pd.read_parquet(p)["row_id"].astype(str)) == expected_rows for p in paths):
            source_regime = regime
            break
    if source_regime is None:
        return None

    reused: list[str] = []
    for regime, task in missing:
        if regime not in splits:
            raise KeyError(f"Regime '{regime}' not found in splits.")
        fold_by_row = {
            str(rid): str(fold["fold_id"])
            for fold in splits[regime]
            for rid in fold["test_row_ids"]
        }
        family_by_row = {
            str(rid): fold.get("held_out_family")
            for fold in splits[regime]
            for rid in fold["test_row_ids"]
        }
        pred_df = pd.read_parquet(_path(source_regime, task)).copy()
        pred_df["row_id"] = pred_df["row_id"].astype(str)
        pred_df = pred_df[pred_df["row_id"].isin(fold_by_row)].copy()
        if set(pred_df["row_id"]) != expected_rows:
            raise ValueError(f"Splits for regime '{regime}' do not cover all judged rows.")
        pred_df["regime"] = regime
        pred_df["fold_id"] = pred_df["row_id"].map(fold_by_row)
        pred_df["held_out_family"] = pred_df["row_id"].map(family_by_row)
        pred_df = pred_df.sort_values("row_id", kind="mergesort").reset_index(drop=True)
        validate_predictions(pred_df, task)
        out_path = _path(regime, task)
        save_predictions(pred_df, out_path)
        reused.append(str(out_path))

    logger.info(
        "Reused zero-shot judge predictions from regime '%s' for %d missing files (no model calls).",
        source_regime,
        len(reused),
    )
    stats["reused_from_regime"] = source_regime
    stats["reused_files"] = reused
    stats["saved_files"] = sorted(set(stats.get("saved_files", [])) | set(reused))
    stats["newly_evaluated_rows"] = 0
    stats["api_calls_logical"] = 0
    with stats_path.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    stats["stats_path"] = str(stats_path)
    return stats


def _resolve_backend_and_model(
    config: ExperimentConfig,
    *,
    backend: str | None,
    model: str | None,
) -> tuple[str, str]:
    """Resolve judge backend and default model ID cleanly."""
    resolved_backend = backend or getattr(config.hf, "judge_backend", None) or "hf_inference"
    if resolved_backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported judge backend '{resolved_backend}'. Expected one of {VALID_BACKENDS}."
        )

    if model:
        resolved_model = model
    elif resolved_backend in ("local_vllm", "local_transformers"):
        resolved_model = getattr(config.hf, "local_judge_model", None) or config.hf.hf_judge_model
    else:
        resolved_model = config.hf.hf_judge_model
    return resolved_backend, resolved_model


def run_llm_judge(
    config: ExperimentConfig,
    df: pd.DataFrame | None = None,
    splits: dict[str, Any] | None = None,
    client: Any | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    concurrency: int = 1,
    *,
    backend: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    input_mode: str | None = None,
    rubric_path: Path | str | None = None,
    separate_tasks: bool = False,
    max_retries: int | None = None,
    retry_base_delay: float | None = None,
    vllm_batch_size: int = DEFAULT_VLLM_BATCH_SIZE,
) -> dict[str, Any]:
    """Run Method 3 (LLM-as-a-Judge with Fixed Rubric) end-to-end.

    Parameters
    ----------
    config:
        Loaded `ExperimentConfig`.
    df:
        Optional pre-loaded processed MRBench DataFrame. If None, loaded from
        `{config.paths.data_processed}/mrbench_v1.parquet`.
    splits:
        Optional pre-loaded splits dict. If None, loaded from
        `{config.paths.data_processed}/splits.json`.
    client:
        Optional injectable `InferenceClient`-compatible (or local adapter) object for
        offline testing.
    limit:
        If set, evaluate only the first `limit` unique rows of `df`.
    dry_run:
        If True, validate rubric, render sample prompts, and print call/token estimates
        without making any API calls or writing prediction files.
    concurrency:
        Number of worker threads for `hf_inference` API calls (`>= 1`). Local GPU
        backends execute sequentially (with native batching for `local_vllm`).
    backend:
        One of `"hf_inference"`, `"local_vllm"`, or `"local_transformers"`. Defaults
        to `config.hf.judge_backend` (or `"hf_inference"`).
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}.")
    if vllm_batch_size < 1:
        raise ValueError(f"vllm_batch_size must be >= 1, got {vllm_batch_size}.")

    resolved_backend, resolved_model = _resolve_backend_and_model(
        config,
        backend=backend,
        model=model,
    )
    resolved_provider = (
        (provider if provider is not None else config.hf.hf_provider)
        if resolved_backend == "hf_inference"
        else resolved_backend
    )
    resolved_input_mode = input_mode or config.input_mode
    resolved_rubric_path = Path(rubric_path or config.paths.prompt_path)
    resolved_max_retries = (
        max_retries if max_retries is not None else int(config.hf.max_retries)
    )
    resolved_retry_delay = (
        retry_base_delay
        if retry_base_delay is not None
        else float(config.hf.retry_base_delay)
    )
    temperature = float(config.hf.judge_temperature)
    max_tokens = int(config.hf.judge_max_tokens)
    timeout_seconds = float(config.hf.timeout_seconds)

    rubric = load_rubric(resolved_rubric_path)
    prompt_hash = compute_prompt_hash(
        rubric,
        input_mode=resolved_input_mode,
        separate_tasks=separate_tasks,
    )

    if df is None:
        dataset_path = Path(config.paths.data_processed) / "mrbench_v1.parquet"
        df = pd.read_parquet(dataset_path)

    eval_df = df.copy()
    eval_df["row_id"] = eval_df["row_id"].astype(str)
    eval_df = eval_df.drop_duplicates(subset=["row_id"], keep="first").reset_index(drop=True)
    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}.")
        eval_df = eval_df.head(limit).reset_index(drop=True)

    cache_path = get_cache_path(config.paths.cache_dir, resolved_model, prompt_hash)
    cached_records = load_cache(cache_path, model_id=resolved_model, prompt_hash=prompt_hash)

    if dry_run:
        return _build_dry_run_report(
            eval_df,
            rubric,
            model_id=resolved_model,
            backend=resolved_backend,
            provider=resolved_provider,
            rubric_path=resolved_rubric_path,
            prompt_hash=prompt_hash,
            input_mode=resolved_input_mode,
            separate_tasks=separate_tasks,
            cache_path=cache_path,
            cached_records=cached_records,
        )

    if splits is None:
        splits_path = Path(config.paths.data_processed) / "splits.json"
        splits = load_splits(splits_path)

    if limit is None:
        reused_stats = _reuse_existing_predictions(
            config,
            splits,
            eval_df,
            model_id=resolved_model,
            prompt_hash=prompt_hash,
            input_mode=resolved_input_mode,
        )
        if reused_stats is not None:
            return reused_stats

    records_by_row_id: dict[str, dict[str, Any]] = {}
    rows_to_evaluate: list[dict[str, Any]] = []
    for row in eval_df.to_dict(orient="records"):
        rid = str(row["row_id"])
        if rid in cached_records:
            records_by_row_id[rid] = cached_records[rid]
        else:
            rows_to_evaluate.append(row)

    cached_hits = len(records_by_row_id)
    new_records: list[dict[str, Any]] = []
    cache_lock = threading.Lock()
    rf_state = _ResponseFormatState(supported=(resolved_backend == "hf_inference"))

    if rows_to_evaluate:
        active_client = client
        if active_client is None:
            active_client = _create_client_for_backend(
                backend=resolved_backend,
                model_id=resolved_model,
                provider=resolved_provider,
                timeout_seconds=timeout_seconds,
            )

        is_local_backend = resolved_backend in ("local_vllm", "local_transformers")
        use_batched = (
            hasattr(active_client, "chat_completion_batch")
            and not separate_tasks
            and len(rows_to_evaluate) > 1
        )

        if use_batched:
            batch_records = _evaluate_rows_batched(
                rows_to_evaluate,
                rubric=rubric,
                client=active_client,
                model_id=resolved_model,
                backend=resolved_backend,
                prompt_hash=prompt_hash,
                input_mode=resolved_input_mode,
                temperature=temperature,
                max_tokens=max_tokens,
                max_retries=resolved_max_retries,
                retry_base_delay=resolved_retry_delay,
                rf_state=rf_state,
                batch_size=vllm_batch_size,
                cache_path=cache_path,
                cache_lock=cache_lock,
            )
            for rec in batch_records:
                records_by_row_id[str(rec["row_id"])] = rec
                new_records.append(rec)
        else:
            def _process_one(row_dict: dict[str, Any]) -> dict[str, Any]:
                rec = _evaluate_row(
                    row_dict,
                    rubric=rubric,
                    client=active_client,
                    model_id=resolved_model,
                    backend=resolved_backend,
                    prompt_hash=prompt_hash,
                    input_mode=resolved_input_mode,
                    separate_tasks=separate_tasks,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    max_retries=resolved_max_retries,
                    retry_base_delay=resolved_retry_delay,
                    rf_state=rf_state,
                )
                _append_cache_record(cache_path, rec, cache_lock)
                return rec

            if is_local_backend or concurrency == 1 or len(rows_to_evaluate) == 1:
                for row_dict in rows_to_evaluate:
                    rec = _process_one(row_dict)
                    records_by_row_id[str(rec["row_id"])] = rec
                    new_records.append(rec)
            else:
                with ThreadPoolExecutor(max_workers=concurrency) as executor:
                    futures = [executor.submit(_process_one, r) for r in rows_to_evaluate]
                    for future in as_completed(futures):
                        rec = future.result()
                        records_by_row_id[str(rec["row_id"])] = rec
                        new_records.append(rec)

    # Project zero-shot predictions onto both evaluation regimes and save parquets.
    predictions_dir = Path(config.paths.predictions_dir)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []

    for regime in config.regimes:
        if regime not in splits:
            raise KeyError(f"Regime '{regime}' not found in splits.")
        regime_folds = splits[regime]
        for task in config.tasks:
            pred_df = _project_predictions_to_regime(
                eval_df,
                regime_folds,
                records_by_row_id,
                regime=regime,
                task=task,
                input_mode=resolved_input_mode,
            )
            if pred_df.empty:
                logger.warning(
                    "No rows matched for regime=%s task=%s (limit=%s); skipping save.",
                    regime,
                    task,
                    limit,
                )
                continue
            validate_predictions(pred_df, task)
            out_path = prediction_path(predictions_dir, METHOD_NAME, regime, task)
            save_predictions(pred_df, out_path)
            saved_files.append(str(out_path))

    # Compute run diagnostics across all evaluated rows for this run.
    all_records = [records_by_row_id[str(rid)] for rid in eval_df["row_id"].astype(str)]
    parse_successes = sum(1 for r in all_records if r.get("parse_status") == "ok")
    parse_failures = sum(1 for r in all_records if r.get("parse_status") != "ok")
    total_rows = len(all_records)
    parse_failure_rate = (parse_failures / total_rows) if total_rows > 0 else 0.0
    total_retries = sum(int(r.get("retries") or 0) for r in all_records)
    latencies = [float(r["latency_s"]) for r in all_records if r.get("latency_s") is not None]
    prompt_tokens_list = [
        int(r["prompt_tokens"]) for r in all_records if r.get("prompt_tokens") is not None
    ]
    completion_tokens_list = [
        int(r["completion_tokens"]) for r in all_records if r.get("completion_tokens") is not None
    ]
    calls_per_row = 2 if separate_tasks else 1

    run_stats: dict[str, Any] = {
        "dry_run": False,
        "method": METHOD_NAME,
        "backend": resolved_backend,
        "model": resolved_model,
        "provider": resolved_provider,
        "rubric_path": str(resolved_rubric_path),
        "rubric_version": str(rubric["version"]),
        "prompt_hash": prompt_hash,
        "input_mode": resolved_input_mode,
        "separate_tasks": separate_tasks,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "concurrency": concurrency,
        "limit": limit,
        "total_rows": total_rows,
        "cached_hits": cached_hits,
        "newly_evaluated_rows": len(new_records),
        "api_calls_logical": len(new_records) * calls_per_row,
        "parse_successes": parse_successes,
        "parse_failures": parse_failures,
        "parse_failure_rate": round(parse_failure_rate, 6),
        "total_retries": total_retries,
        "mean_latency_s": round(float(np.mean(latencies)), 4) if latencies else 0.0,
        "p50_latency_s": round(float(np.percentile(latencies, 50)), 4) if latencies else 0.0,
        "p95_latency_s": round(float(np.percentile(latencies, 95)), 4) if latencies else 0.0,
        "total_prompt_tokens": sum(prompt_tokens_list),
        "total_completion_tokens": sum(completion_tokens_list),
        "cache_path": str(cache_path),
        "saved_files": saved_files,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    stats_path = predictions_dir / "llm_judge_run_stats.json"
    with stats_path.open("w", encoding="utf-8") as fh:
        json.dump(run_stats, fh, indent=2, ensure_ascii=False)
    run_stats["stats_path"] = str(stats_path)
    return run_stats


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Method 3: Fixed-rubric LLM-as-a-Judge (HF Inference API or Local GPU)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment.yaml",
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=VALID_BACKENDS,
        default=None,
        help=(
            "Inference backend: 'hf_inference', 'local_vllm', or 'local_transformers' "
            "(defaults to config.hf.judge_backend)."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N unique rows (useful for cheap live sanity checks).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Render sample prompts and estimate API calls/tokens with zero API calls.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Number of concurrent inference workers (defaults to config.hf.judge_concurrency).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override judge model ID (defaults to config.hf.hf_judge_model or local_judge_model).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="Override HF Inference provider (defaults to config.hf.hf_provider).",
    )
    parser.add_argument(
        "--input-mode",
        type=str,
        choices=VALID_INPUT_MODES,
        default=None,
        help="Override input mode ('with_context' or 'response_only').",
    )
    parser.add_argument(
        "--rubric",
        type=str,
        default=None,
        help="Override path to rubric YAML (defaults to config.paths.prompt_path).",
    )
    parser.add_argument(
        "--separate-tasks",
        action="store_true",
        help="Evaluate revealing_answer and providing_guidance in separate API calls.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)
    concurrency = args.concurrency if args.concurrency is not None else int(config.hf.judge_concurrency)

    result = run_llm_judge(
        config=config,
        limit=args.limit,
        dry_run=args.dry_run,
        concurrency=concurrency,
        backend=args.backend,
        model=args.model,
        provider=args.provider,
        input_mode=args.input_mode,
        rubric_path=args.rubric,
        separate_tasks=args.separate_tasks,
    )

    if args.dry_run:
        print("=== LLM Judge Dry Run ===")
        print(f"Backend:                {result['backend']}")
        print(f"Model:                  {result['model']} (provider={result['provider']})")
        print(f"Rubric:                 {result['rubric_path']} (v{result['rubric_version']})")
        print(f"Prompt hash:            {result['prompt_hash']}")
        print(f"Input mode:             {result['input_mode']} (separate_tasks={result['separate_tasks']})")
        print(f"Rows total / cached:    {result['total_rows']} / {result['cached_hits']}")
        print(f"Estimated API calls:    {result['estimated_api_calls']}")
        print(f"Est. prompt tokens:     {result['estimated_total_prompt_tokens']}")
        print(f"Est. completion tokens: {result['estimated_total_completion_tokens']}")
        if result["sample_prompts"]:
            first = result["sample_prompts"][0]
            print(f"\n--- Sample Prompt (row_id={first['row_id']}) ---")
            for key, msgs in first["messages"].items():
                print(f"[{key}]")
                for msg in msgs:
                    print(f"  <{msg['role']}>\n{msg['content']}\n")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
