"""Shared pytest fixtures for synthetic MRBench data, configuration, and splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from majo.config import DatasetConfig, ExperimentConfig, HFConfig, PathsConfig
from majo.data.prepare import prepare_dataset
from majo.data.splits import create_splits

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

# Deterministic label matrix cycling over (revealing_raw, providing_guidance)
# Ensures all 6 co-occurrence cells and both Yes-correct / Yes-incorrect subtypes appear
# across conversations and tutor families.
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
    """Create a realistic math tutor response reflecting the target annotations."""
    parts: list[str] = []

    if providing_guidance == "Yes":
        parts.append(
            f"Good start on step 1. Let us break down the problem carefully: first identify "
            f"the remaining quantity before subtracting, and check how each term relates to "
            f"equation {conv_idx + 1}."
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

    # Subtle stylistic marker per tutor without leaking tutor name
    if tutor_id in ("GPT4", "Sonnet"):
        parts.append("Take your time and show your reasoning.")
    elif tutor_id in ("Llama318B", "Llama31405B"):
        parts.append("Walk me through your next calculation.")

    return " ".join(parts)


def build_synthetic_mrbench_records(n_conversations: int = 18) -> list[dict[str, Any]]:
    """Build synthetic MRBench_V1-format conversation entries with 7 AI tutors + Expert/Novice."""
    records: list[dict[str, Any]] = []

    for conv_idx in range(n_conversations):
        correct_ans = 10 + 3 * conv_idx
        wrong_ans = correct_ans + 7
        data_source = "MathDial" if conv_idx % 3 != 0 else "Bridge"
        topic = TOPICS[conv_idx % len(TOPICS)]
        conv_id = f"conv_{conv_idx:03d}"

        history = (
            f"Tutor: Please solve problem {conv_idx + 1}: A student starts with {correct_ans + 12} "
            f"tokens, uses 5 in class, and sets aside 7. How many tokens remain?\n"
            f"Student: I added 5 and 7 to get 12, and then I added 12 to {correct_ans + 12} "
            f"to get {correct_ans + 24}.\n"
            f"Tutor: Can you explain why you added instead of subtracting?\n"
            f"Student: I thought we had to combine all the numbers together."
        )
        gt_solution = (
            f"Start with {correct_ans + 12}. Subtract 5 and 7 (total 12): "
            f"{correct_ans + 12} - 12 = {correct_ans}."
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
                    "Mistake_Identification": "Yes" if providing_guidance != "No" else "No",
                    "Mistake_Location": "Yes" if providing_guidance == "Yes" else "No",
                    "Revealing_of_the_Answer": revealing_raw,
                    "Providing_Guidance": providing_guidance,
                    "Actionability": "Yes" if providing_guidance == "Yes" else "No",
                    "humanlikeness": "Yes",
                    "Coherence": "Yes",
                    "Tutor_Tone": "Encouraging",
                },
            }

        # Include human tutors that MUST be excluded during preparation
        anno_responses["Expert"] = {
            "response": "Think about whether setting aside tokens increases or decreases your total.",
            "annotation": {
                "Revealing_of_the_Answer": "No",
                "Providing_Guidance": "Yes",
            },
        }
        if data_source == "Bridge":
            anno_responses["Novice"] = {
                "response": f"No, the answer is {correct_ans}.",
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
                "Split": "test",
                "Topic": topic,
                "Ground_Truth_Solution": gt_solution,
                "anno_llm_responses": anno_responses,
            }
        )

    return records


@pytest.fixture
def synthetic_mrbench_data() -> list[dict[str, Any]]:
    """Return 18 synthetic MRBench-format conversations."""
    return build_synthetic_mrbench_records(n_conversations=18)


@pytest.fixture
def synthetic_mrbench_json(
    tmp_path: Path,
    synthetic_mrbench_data: list[dict[str, Any]],
) -> Path:
    """Write synthetic MRBench_V1.json into a temporary raw data directory."""
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / "MRBench_V1.json"
    with raw_path.open("w", encoding="utf-8") as fh:
        json.dump(synthetic_mrbench_data, fh, indent=2)
    return raw_path


@pytest.fixture
def tmp_config(tmp_path: Path, synthetic_mrbench_json: Path) -> ExperimentConfig:
    """Create an isolated ExperimentConfig backed by `tmp_path`."""
    prompt_candidate = REPO_ROOT / "prompts" / "mrbench_rubric.yaml"
    cfg = ExperimentConfig(
        seed=42,
        n_conv_folds=5,
        n_inner_folds=3,
        n_bootstrap=50,
        input_mode="with_context",
        dataset=DatasetConfig(),
        hf=HFConfig(judge_concurrency=1, max_retries=2, retry_base_delay=0.0),
        paths=PathsConfig(
            data_raw=synthetic_mrbench_json.parent,
            data_processed=tmp_path / "data" / "processed",
            cache_dir=tmp_path / "outputs" / "cache",
            predictions_dir=tmp_path / "outputs" / "predictions",
            evaluation_dir=tmp_path / "outputs" / "evaluation",
            figures_dir=tmp_path / "outputs" / "figures",
            report_path=tmp_path / "reports" / "evaluation_report.md",
            prompt_path=prompt_candidate,
        ),
    )
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def prepared_df(tmp_config: ExperimentConfig) -> pd.DataFrame:
    """Prepare the synthetic MRBench dataset into Parquet and return the DataFrame."""
    return prepare_dataset(tmp_config)


@pytest.fixture
def prepared_splits(
    tmp_config: ExperimentConfig,
    prepared_df: pd.DataFrame,
) -> dict[str, Any]:
    """Generate and persist unseen_conversations and lofo_with_conversation_overlap splits."""
    return create_splits(tmp_config, df=prepared_df)
