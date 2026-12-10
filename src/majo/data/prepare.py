"""Transform raw MRBench_V1.json into a clean, canonical Parquet dataset."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from majo.config import ExperimentConfig, load_config
from majo.methods.base import TASK_LABELS

logger = logging.getLogger(__name__)

PROCESSED_COLUMNS: list[str] = [
    "row_id",
    "conversation_id",
    "data_source",
    "topic",
    "tutor_id",
    "tutor_family",
    "conversation_history",
    "ground_truth_solution",
    "tutor_response",
    "text_response_only",
    "text_with_context",
    "revealing_answer_raw",
    "revealing_answer",
    "providing_guidance",
]


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def _normalize_revealing_answer(raw_label: str) -> str:
    cleaned = _clean_text(raw_label)
    if cleaned.startswith("Yes"):
        return "Yes"
    if cleaned == "No":
        return "No"
    raise ValueError(
        f"Unexpected Revealing_of_the_Answer label: {raw_label!r}. "
        "Expected 'No' or a string starting with 'Yes'."
    )


def _normalize_providing_guidance(raw_label: str) -> str:
    cleaned = _clean_text(raw_label)
    allowed = set(TASK_LABELS["providing_guidance"])
    if cleaned not in allowed:
        raise ValueError(
            f"Unexpected Providing_Guidance label: {raw_label!r}. Allowed: {sorted(allowed)}."
        )
    return cleaned


def _format_text_with_context(conversation_history: str, tutor_response: str) -> str:
    return (
        f"Conversation History:\n{conversation_history}\n\n"
        f"Tutor Response:\n{tutor_response}"
    )


def prepare_dataset(
    config: ExperimentConfig,
    raw_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Parse MRBench_V1.json, filter to the 7 AI tutors across 6 families, and save Parquet."""
    in_path = Path(raw_path) if raw_path is not None else config.raw_dataset_path
    out_path = Path(output_path) if output_path is not None else config.processed_dataset_path

    if not in_path.exists():
        raise FileNotFoundError(
            f"Raw MRBench JSON not found at {in_path}. Run `python -m majo.data.download` first."
        )

    with in_path.open("r", encoding="utf-8") as fh:
        conversations = json.load(fh)

    if not isinstance(conversations, list) or not conversations:
        raise ValueError(f"Expected non-empty JSON list in {in_path}.")

    tutor_family_map = config.dataset.tutor_family_map
    excluded_tutors = set(config.dataset.excluded_tutors)
    records: list[dict[str, str]] = []
    skipped_tutors: dict[str, int] = {}
    seen_conversations: dict[str, int] = {}

    for conv in conversations:
        conversation_id = _clean_text(conv.get("conversation_id"))
        if not conversation_id:
            raise ValueError("Encountered conversation entry with empty conversation_id.")

        # Raw MRBench repeats a few conversation_ids with distinct responses/annotations.
        occurrence = seen_conversations.get(conversation_id, 0)
        seen_conversations[conversation_id] = occurrence + 1
        row_prefix = conversation_id if occurrence == 0 else f"{conversation_id}#{occurrence}"

        data_source = _clean_text(conv.get("Data"))
        topic = _clean_text(conv.get("Topic"))
        conversation_history = _clean_text(conv.get("conversation_history"))
        ground_truth_solution = _clean_text(conv.get("Ground_Truth_Solution"))
        responses = conv.get("anno_llm_responses") or {}

        for tutor_id, payload in responses.items():
            if tutor_id in excluded_tutors or tutor_id not in tutor_family_map:
                skipped_tutors[tutor_id] = skipped_tutors.get(tutor_id, 0) + 1
                continue

            tutor_response = _clean_text(payload.get("response"))
            annotation = payload.get("annotation") or {}
            revealing_raw = _clean_text(annotation.get("Revealing_of_the_Answer"))
            guidance_raw = _clean_text(annotation.get("Providing_Guidance"))

            revealing_binary = _normalize_revealing_answer(revealing_raw)
            providing_guidance = _normalize_providing_guidance(guidance_raw)

            records.append(
                {
                    "row_id": f"{row_prefix}__{tutor_id}",
                    "conversation_id": conversation_id,
                    "data_source": data_source,
                    "topic": topic,
                    "tutor_id": tutor_id,
                    "tutor_family": tutor_family_map[tutor_id],
                    "conversation_history": conversation_history,
                    "ground_truth_solution": ground_truth_solution,
                    "tutor_response": tutor_response,
                    "text_response_only": tutor_response,
                    "text_with_context": _format_text_with_context(
                        conversation_history=conversation_history,
                        tutor_response=tutor_response,
                    ),
                    "revealing_answer_raw": revealing_raw,
                    "revealing_answer": revealing_binary,
                    "providing_guidance": providing_guidance,
                }
            )

    if not records:
        raise ValueError("No valid AI tutor records were extracted from raw MRBench JSON.")

    df = pd.DataFrame.from_records(records, columns=PROCESSED_COLUMNS)
    df = df.sort_values(["conversation_id", "row_id"], kind="mergesort").reset_index(drop=True)

    if df["row_id"].duplicated().any():
        dup_count = int(df["row_id"].duplicated().sum())
        raise ValueError(f"Duplicate row_id values detected during preparation: {dup_count}")

    present_excluded = set(df["tutor_id"].unique()) & excluded_tutors
    if present_excluded:
        raise AssertionError(f"Excluded tutors leaked into prepared dataset: {present_excluded}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    logger.info(
        "Prepared %d rows across %d conversations, %d tutors, %d families (skipped=%s) -> %s",
        len(df),
        df["conversation_id"].nunique(),
        df["tutor_id"].nunique(),
        df["tutor_family"].nunique(),
        skipped_tutors,
        out_path,
    )
    return df


def load_prepared_dataset(path: str | Path) -> pd.DataFrame:
    """Load and lightly verify the prepared MRBench Parquet dataset."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Prepared dataset not found: {in_path}")
    df = pd.read_parquet(in_path)
    missing = [col for col in PROCESSED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Prepared dataset is missing expected columns: {missing}")
    return df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare MRBench_V1.json into data/processed/mrbench_v1.parquet."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment.yaml",
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--raw-path",
        type=str,
        default=None,
        help="Optional override path for raw MRBench_V1.json.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Optional override path for output Parquet file.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    config = load_config(args.config)
    df = prepare_dataset(config, raw_path=args.raw_path, output_path=args.output_path)
    print(
        f"Prepared {len(df)} rows ({df['conversation_id'].nunique()} conversations, "
        f"{df['tutor_id'].nunique()} AI tutors, {df['tutor_family'].nunique()} families)."
    )


if __name__ == "__main__":
    main()
